import pytest
from swa.splits import assert_no_leakage, parse_mrl_name, split_subjects


def test_parse_mrl_name():
    meta = parse_mrl_name("data/s0001/s0001_00123_0_1_1_0_1_02.png")
    assert meta == {"subject": "s0001", "gender": 0, "glasses": 1, "eye_state": 1,
                    "reflections": 0, "lighting": 1}


@pytest.mark.parametrize("bad", ["photo.png", "s0001_1_2.png", "x0001_1_0_0_0_0_0_01.png",
                                 "s0001_1_0_0_7_0_0_01.png"])
def test_parse_rejects_bad_names(bad):
    assert parse_mrl_name(bad) is None


def test_split_is_disjoint_complete_and_deterministic():
    subjects = [f"s{i:04d}" for i in range(1, 38)]
    a, b = split_subjects(subjects, seed=1), split_subjects(subjects, seed=1)
    assert a == b
    assert set().union(*a.values()) == set(subjects)
    assert_no_leakage(a)
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (25, 6, 6)


def test_leakage_detector_catches_overlap():
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": {"s1", "s2"}, "test": {"s2"}})
