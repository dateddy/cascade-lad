import numpy as np
import pytest

from cascadelad.evaluation.rolling import folds, known_windows


@pytest.mark.parametrize("n, parts, history", [(33235, 10, 3), (100, 10, 3), (13, 4, 1), (5, 5, 4)])
def test_folds_cover_the_scored_parts_once(n, parts, history):
    got = folds(n, parts, history)
    assert len(got) == parts - history
    scored = [w for span in got for w in range(*span)]
    assert scored == list(range((n // parts) * history, n))


def test_bgl_folds_are_those_of_the_exploration():
    assert folds(33235, 10, 3)[0] == (9969, 13292)
    assert folds(33235, 10, 3)[-1] == (29907, 33235)


@pytest.mark.parametrize("n, parts, history", [(100, 10, 0), (100, 10, 10), (9, 10, 3)])
def test_bad_folds_raise(n, parts, history):
    with pytest.raises(ValueError):
        folds(n, parts, history)


def test_known_windows_are_normal_and_earlier():
    labels = np.array([0, 1, 0, 0, 1, 0])
    assert known_windows(labels, 4).tolist() == [0, 2, 3]
    changed = labels.copy()
    changed[4:] = 1 - changed[4:]  # labels from the start on must not matter
    assert known_windows(changed, 4).tolist() == [0, 2, 3]


def test_known_windows_keep_anomalous_ones_when_not_dropped():
    labels = np.array([0, 1, 0, 0, 1, 0])
    assert known_windows(labels, 4, drop_anomalies=False).tolist() == [0, 1, 2, 3]
    assert known_windows(1 - labels, 4, drop_anomalies=False).tolist() == [0, 1, 2, 3]
