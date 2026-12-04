import csv
import json
import math
import sys

import numpy as np
import pytest
import torch
from scipy.special import expit

import probe


def test_zero_shot_is_the_softmax_over_the_two_prompts_and_siglips_bias_cancels():
    generator = np.random.default_rng(0)
    image, text = generator.normal(size=(8, 16)), generator.normal(size=(2, 16))
    scale, bias = 100.0, -16.0
    logits = scale * probe.normalise(image) @ probe.normalise(text).T + bias
    softmax = np.exp(logits[:, 1]) / np.exp(logits).sum(axis=1)
    assert np.allclose(probe.zero_shot_probability(image, text, ["cat", "dog"], scale), softmax)
    # the order of the prompts in the file does not matter
    assert np.allclose(probe.zero_shot_probability(image, text[::-1], ["dog", "cat"], scale), softmax)


def test_the_loss_is_clipped_like_kaggle_does():
    assert probe.losses([1.0], [0])[0] == pytest.approx(-math.log(1 - (1 - 1e-15)))  # 1 - 1e-15 rounded to a double, as the clip does
    assert probe.losses([0.0], [1])[0] == pytest.approx(-math.log(1e-15))
    assert probe.losses([0.75], [1])[0] == pytest.approx(-math.log(0.75))


def test_the_summary_counts_the_mistakes():
    labels = np.array([0, 1, 1, 0])
    result = probe.summary(np.array([0.1, 0.9, 0.2, 0.6]), labels)
    assert result["mistakes"] == 2 and result["accuracy"] == 0.5


def test_the_fitted_temperature_is_the_one_the_labels_were_drawn_with():
    generator = np.random.default_rng(1)
    logits = generator.normal(scale=6.0, size=200_000)
    labels = generator.random(logits.size) < expit(logits / 2.5)
    assert abs(probe.fit_temperature(logits, labels) - 2.5) < 0.05


def test_the_loss_shares_add_up_to_one():
    loss = np.array([4.0, 3.0, 2.0, 1.0])
    shares = probe.loss_shares(loss, ["a", "b", "c", "d"], {"a": "mislabelled", "b": ""})
    assert shares["mislabelled"] == {"images": 1, "share": 0.4} and shares["untagged"]["images"] == 1
    assert shares["correct"] == {"images": 2, "share": pytest.approx(0.3)}


def test_the_audit_keeps_its_tags_and_refuses_an_unknown_one(tmp_path):
    path = tmp_path / "audit.csv"
    probe.write_audit(path, [{"name": "train/cat.1.jpg", "label": "cat", "probability_of_dog": "0.9", "tag": "mislabelled"}])
    assert probe.read_audit(path) == {"train/cat.1.jpg": "mislabelled"}
    probe.write_audit(path, [{"name": "train/cat.1.jpg", "label": "cat", "probability_of_dog": "0.9", "tag": "rabbit"}])
    with pytest.raises(SystemExit):
        probe.read_audit(path)


def test_the_submission_has_one_row_per_id_in_order_and_keeps_every_digit(tmp_path):
    path = tmp_path / "submission.csv"
    probe.write_submission(path, [10, 2, 1], np.array([0.9, 1e-12, 1 - 4e-10]))
    assert path.read_text() == "id,label\n1,0.9999999996\n2,1e-12\n10,0.9\n"


def synthetic_cache(path, backbone, dimensions, seed):
    """An embed.py file for 100 cats, 100 dogs and 20 test photos whose embeddings sit near one of two directions."""
    generator = np.random.default_rng(seed)
    names = [f"train/{kind}.{number}.jpg" for kind in ("cat", "dog") for number in range(100)] + [f"test/{number}.jpg" for number in range(1, 21)]
    directions = generator.normal(size=(2, dimensions))
    labels = [0] * 100 + [1] * 100 + list(generator.integers(0, 2, 20))
    image = directions[labels] + generator.normal(scale=2.0, size=(len(names), dimensions))
    torch.save({"backbone": backbone, "hub": f"synthetic/{backbone}", "names": names, "image": torch.tensor(image, dtype=torch.float32),
                "text": torch.tensor(directions, dtype=torch.float32), "classes": ["cat", "dog"], "prompts": ["a photo of a cat.", "a photo of a dog."],
                "logit_scale": 10.0}, path / f"{backbone}.pt")


def test_probe_scores_out_of_fold_audits_and_writes_a_submission(tmp_path, monkeypatch):
    synthetic_cache(tmp_path, "one", 32, seed=4)
    synthetic_cache(tmp_path, "two", 24, seed=5)
    monkeypatch.setattr(probe, "EMBEDDINGS", tmp_path)
    out, submission, audit = tmp_path / "probe.json", tmp_path / "submission.csv", tmp_path / "audit.csv"
    monkeypatch.setattr(sys, "argv", ["probe.py", "one", "two", "one+two", "--out", str(out), "--submission", str(submission), "--audit", str(audit)])
    probe.main()

    report = json.loads(out.read_text())
    assert report["images"] == {"labelled": 200, "test": 20}
    assert set(report["zero_shot"]) == {"one", "two"} and set(report["probe"]) == {"one", "two", "one+two"}
    assert report["probe"]["one+two"]["dimensions"] == 56 and len(report["probe"]["one"]["folds"]) == 5
    assert report["probe"]["one"]["calibrated"]["accuracy"] > 0.8 and report["submission"]["configuration"] == report["best"]
    rows = submission.read_text().splitlines()
    assert rows[0] == "id,label" and [int(row.split(",")[0]) for row in rows[1:]] == list(range(1, 21))
    assert all(0 <= float(row.split(",")[1]) <= 1 for row in rows[1:])

    # tagging every mistake shows up in the loss shares on the next run
    with open(audit, newline="") as handle:
        mistakes = list(csv.DictReader(handle))
    assert len(mistakes) == report["probe"][report["best"]]["calibrated"]["mistakes"] > 0
    for row in mistakes:
        row["tag"] = "mislabelled"
    probe.write_audit(audit, mistakes)
    probe.main()
    assert json.loads(out.read_text())["audit"]["loss_shares"]["mislabelled"]["images"] == len(mistakes)

    # --clean drops the first mistake, tagged no-animal, and relabels the others; it refuses to overwrite the audit it reads
    mistakes[0]["tag"] = "no-animal"
    probe.write_audit(audit, mistakes)
    clean_out = tmp_path / "probe-clean.json"
    arguments = ["probe.py", "one", "--clean", str(audit), "--out", str(clean_out), "--submission", str(tmp_path / "submission-clean.csv")]
    monkeypatch.setattr(sys, "argv", [*arguments, "--audit", str(audit)])
    with pytest.raises(SystemExit):
        probe.main()
    monkeypatch.setattr(sys, "argv", [*arguments, "--audit", str(tmp_path / "audit-clean.csv")])
    probe.main()
    cleaned = json.loads(clean_out.read_text())
    assert cleaned["images"]["labelled"] == 199 and cleaned["cleaned"]["left_out"] == [mistakes[0]["name"]]
    assert cleaned["cleaned"]["relabelled"] == sorted(row["name"] for row in mistakes[1:])
    assert probe.read_audit(audit)[mistakes[0]["name"]] == "no-animal"
