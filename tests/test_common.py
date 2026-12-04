import pytest

import common


def test_the_label_is_read_from_the_file_name():
    assert common.label_of("train/cat.0.jpg") == 0
    assert common.label_of("train/dog.12499.jpg") == 1
    with pytest.raises(ValueError):
        common.label_of("test/1.jpg")


def test_the_test_id_is_the_number_of_the_file():
    assert common.test_id_of("test/12500.jpg") == 12500


def test_the_test_images_are_listed_in_the_order_of_their_ids_and_the_labelled_ones_by_name(tmp_path):
    for folder, names in {"train": ["dog.0.jpg", "cat.1.jpg", "cat.0.jpg"], "test": ["10.jpg", "2.jpg", "1.jpg"]}.items():
        (tmp_path / folder).mkdir()
        for name in names:
            (tmp_path / folder / name).touch()
    assert common.test_names(tmp_path) == ["test/1.jpg", "test/2.jpg", "test/10.jpg"]
    assert common.labelled_names(tmp_path) == ["train/cat.0.jpg", "train/cat.1.jpg", "train/dog.0.jpg"]


def test_the_provenance_names_the_versions_and_the_extra_fields():
    record = common.provenance(seed=7)
    assert record["seed"] == 7 and "torch" in record["versions"] and "python" in record["versions"]
