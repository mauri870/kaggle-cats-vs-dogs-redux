"""Train a logistic regression on the saved embeddings, score it out of fold and write the submission.

The 25,000 training photos are split into five folds, and each fold is predicted by a model trained on the other four,
so every photo gets a prediction from a model that never saw it. A configuration is one model, or several joined with
"+", whose embeddings are put side by side.

The photos the best configuration gets wrong go to results/audit.csv, where they are tagged by hand (TAGS). Tags only
change the report, never the predictions. --clean AUDIT relabels the photos tagged mislabelled and drops the ones tagged
no-animal, both or ambiguous before training.

    uv run --group rocm python probe.py siglip2-so400m pe-core siglip2-so400m+pe-core
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import CLASSES, EMBEDDINGS, RESULTS, SEED, label_of, provenance, test_id_of, write_json

# Values of C tried by the cross-validation.
C_GRID = np.logspace(-2, 4, 13)
FOLDS = 5
# Kaggle clips predictions to [1e-15, 1 - 1e-15] when scoring.
CLIP = 1e-15
# Audit tags: wrong label, no animal, a cat and a dog, can't tell, model wrong.
TAGS = ("mislabelled", "no-animal", "both", "ambiguous", "model-error")
# Photos with these tags are dropped by --clean.
LEFT_OUT_WHEN_CLEAN = ("no-animal", "both", "ambiguous")
AUDIT = RESULTS / "audit.csv"


def load(backbone):
    return torch.load(EMBEDDINGS / f"{backbone}.pt")


def normalise(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def zero_shot_probability(image, text, classes, scale):
    """P(dog) from comparing the image with the "cat" and "dog" prompts, without any training."""
    similarity = scale * normalise(image) @ normalise(text).T
    classes = list(classes)
    return expit(similarity[:, classes.index("dog")] - similarity[:, classes.index("cat")])


def losses(probability, labels):
    """Log loss of each image, clipped like Kaggle does."""
    probability = np.clip(np.asarray(probability, dtype=np.float64), CLIP, 1 - CLIP)
    labels = np.asarray(labels)
    return -(labels * np.log(probability) + (1 - labels) * np.log(1 - probability))


def summary(probability, labels):
    """Log loss, accuracy and number of mistakes."""
    correct = (np.asarray(probability) > 0.5) == np.asarray(labels)
    return {"log_loss": float(losses(probability, labels).mean()), "accuracy": float(correct.mean()), "mistakes": int((~correct).sum())}


def folds(labels, seed, count=FOLDS):
    """Stratified folds, fewer than `count` if a class has fewer images."""
    return StratifiedKFold(min(count, int(np.bincount(labels).min())), shuffle=True, random_state=seed)


def fit_temperature(logits, labels):
    """Temperature T that minimises the log loss of expit(logits / T)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)

    def loss(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return np.mean(np.logaddexp(0, scaled) - labels * scaled)

    return float(np.exp(minimize_scalar(loss, bounds=(-5, 5), method="bounded").x))


def fit_head(features, labels, seed):
    """Logistic regression with C picked by cross-validated log loss."""
    return LogisticRegressionCV(Cs=C_GRID, l1_ratios=(0.0,), cv=folds(labels, seed), scoring="neg_log_loss", max_iter=5000, n_jobs=-1,
                                use_legacy_attributes=False).fit(features, labels)


def fit_calibrated(features, labels, seed):
    """fit_head plus a temperature fitted on its out-of-fold logits."""
    head = fit_head(features, labels, seed)
    regularisation = float(head.C_)
    out_of_fold = cross_val_predict(LogisticRegression(C=regularisation, max_iter=5000), features, labels, cv=folds(labels, seed),
                                    method="decision_function", n_jobs=-1)
    return head, regularisation, fit_temperature(out_of_fold, labels)


def out_of_fold(features, labels, seed):
    """Calibrated and raw logits for every image, each from a model trained without it, and each fold's C and temperature."""
    calibrated, uncalibrated, fitted = np.empty(len(labels)), np.empty(len(labels)), []
    for train, test in folds(labels, seed).split(features, labels):
        head, regularisation, temperature = fit_calibrated(features[train], labels[train], seed)
        logits = head.decision_function(features[test])
        calibrated[test], uncalibrated[test] = logits / temperature, logits
        fitted.append({"C": regularisation, "temperature": temperature})
    return calibrated, uncalibrated, fitted


def read_audit(path):
    """Tags of an audit file by image name, "" when not tagged yet."""
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["tag"] not in ("", *TAGS):
            raise SystemExit(f"{path}: {row['name']} has the tag {row['tag']!r}; the tags are {', '.join(TAGS)}")
    return {row["name"]: row["tag"] for row in rows}


def write_audit(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "label", "probability_of_dog", "tag"])
        writer.writeheader()
        writer.writerows(rows)


def loss_shares(loss, names, tags):
    """Number of images and share of the total log loss for each tag."""
    groups = {}
    for name, value in zip(names, loss, strict=True):
        group = groups.setdefault(tags.get(name) or ("untagged" if name in tags else "correct"), [0, 0.0])
        group[0] += 1
        group[1] += value
    return {group: {"images": count, "share": total / loss.sum()} for group, (count, total) in groups.items()}


def write_submission(path, ids, probability):
    with open(path, "w") as handle:
        handle.write("id,label\n")
        for identifier, value in sorted(zip(ids, probability, strict=True)):
            # repr keeps every digit: a wrong 0.9999999996 costs 21.6, rounded to 1 it would cost 34.5
            handle.write(f"{identifier},{float(value)!r}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("configurations", nargs="+", help="names of files in embeddings/, made by embed.py, or several joined with +")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--audit", default=str(AUDIT), help="the audit file to write, keeping the tags it already has")
    parser.add_argument("--clean", default=None, help="an audit file whose tags fix the training data first; write --audit elsewhere")
    parser.add_argument("--submission", default="submission.csv")
    parser.add_argument("--out", default=str(RESULTS / "probe.json"))
    options = parser.parse_args()
    seed = options.seed
    if options.clean and Path(options.clean).resolve() == Path(options.audit).resolve():
        raise SystemExit("--clean reads the tags of the audit it names; give --audit another file to write")

    configurations = {name: name.split("+") for name in options.configurations}
    backbones = list(dict.fromkeys(member for members in configurations.values() for member in members))
    caches = {backbone: load(backbone) for backbone in backbones}
    names = caches[backbones[0]]["names"]
    for backbone, cache in caches.items():
        if cache["names"] != names:
            raise SystemExit(f"{backbone}: its images are not those of {backbones[0]}, in the same order; run embed.py again")
    labelled = np.array([index for index, name in enumerate(names) if name.startswith("train/")])
    test = np.array([index for index, name in enumerate(names) if name.startswith("test/")])
    labelled_names = [names[index] for index in labelled]
    labels = np.array([label_of(name) for name in labelled_names])
    cleaned = None
    if options.clean:
        # relabel the mislabelled photos, drop the ones with no single right answer
        fixes = read_audit(Path(options.clean))
        keep = [index for index, name in enumerate(labelled_names) if fixes.get(name) not in LEFT_OUT_WHEN_CLEAN]
        cleaned = {"from": options.clean, "relabelled": sorted(name for name in labelled_names if fixes.get(name) == "mislabelled"),
                   "left_out": sorted(name for name in labelled_names if fixes.get(name) in LEFT_OUT_WHEN_CLEAN)}
        labelled, labelled_names = labelled[keep], [labelled_names[index] for index in keep]
        labels = np.array([1 - label_of(name) if fixes.get(name) == "mislabelled" else label_of(name) for name in labelled_names])
    features = {backbone: normalise(cache["image"].numpy()) for backbone, cache in caches.items()}

    report = provenance(seed=seed, folds=FOLDS, images={"labelled": len(labelled), "test": len(test)}, cleaned=cleaned,
                        configurations={name: [caches[member]["hub"] for member in members] for name, members in configurations.items()},
                        zero_shot={}, probe={})

    for backbone, cache in caches.items():
        probability = zero_shot_probability(cache["image"].numpy()[labelled], cache["text"].numpy(), cache["classes"], cache["logit_scale"])
        report["zero_shot"][backbone] = summary(probability, labels)
        print(f"zero-shot {backbone}: log loss {report['zero_shot'][backbone]['log_loss']:.5f}, {report['zero_shot'][backbone]['mistakes']} mistakes", flush=True)

    predictions = {}
    for name, members in configurations.items():
        x = np.concatenate([features[member][labelled] for member in members], axis=1)
        calibrated, uncalibrated, fitted = out_of_fold(x, labels, seed)
        predictions[name] = expit(calibrated)
        report["probe"][name] = {"dimensions": x.shape[1], "folds": fitted, "uncalibrated": summary(expit(uncalibrated), labels),
                                 "calibrated": summary(predictions[name], labels)}
        print(f"probe {name}: log loss {report['probe'][name]['calibrated']['log_loss']:.5f}, {report['probe'][name]['calibrated']['mistakes']} mistakes", flush=True)

    best = min(configurations, key=lambda name: report["probe"][name]["calibrated"]["log_loss"])
    report["best"] = best

    # the best configuration's mistakes, worst first, keeping the tags already given
    audit_path = Path(options.audit)
    tags = read_audit(audit_path)
    loss = losses(predictions[best], labels)
    wrong = sorted(np.flatnonzero((predictions[best] > 0.5) != labels), key=lambda index: -loss[index])
    rows = [{"name": labelled_names[index], "label": CLASSES[labels[index]], "probability_of_dog": f"{predictions[best][index]:.6f}",
             "tag": tags.get(labelled_names[index], "")} for index in wrong]
    write_audit(audit_path, rows)
    tags = {row["name"]: row["tag"] for row in rows}
    report["audit"] = {"file": str(audit_path), "mistakes": len(rows), "tagged": sum(bool(tag) for tag in tags.values()),
                       "loss_shares": loss_shares(loss, labelled_names, tags)}
    print(f"audit: {report['audit']['tagged']} of {len(rows)} mistakes tagged in {audit_path}", flush=True)

    # the submission: the best configuration trained on all labelled photos
    x = np.concatenate([features[member] for member in configurations[best]], axis=1)
    head, regularisation, temperature = fit_calibrated(x[labelled], labels, seed)
    write_submission(options.submission, [test_id_of(names[index]) for index in test], expit(head.decision_function(x[test]) / temperature))
    report["submission"] = {"configuration": best, "trained_on": len(labelled), "C": regularisation, "temperature": temperature, "file": options.submission}
    write_json(options.out, report)
    print(f"best: {best}; {options.submission} written from {len(labelled)} labelled images (C {regularisation:g}, temperature {temperature:.3f})")


if __name__ == "__main__":
    main()
