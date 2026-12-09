"""Dedup mask (D-8293): test windows whose template count vector is absent from train."""

from cascadelad.evaluation.dedup import unseen_count_vector_mask

UNK = 0


def test_mask_order_insensitive():
    mask = unseen_count_vector_mask([[1, 2, 3]], [[3, 1, 2], [1, 2, 4]])
    assert mask.tolist() == [False, True]


def test_mask_counts_matter():
    mask = unseen_count_vector_mask([[1, 2]], [[1, 1, 2], [1, 2]])
    assert mask.tolist() == [True, False]


def test_mask_all_seen_is_empty():
    train = [[1, 2], [3], [1, 1, 3]]
    mask = unseen_count_vector_mask(train, [[2, 1], [3], [3, 1, 1]])
    assert mask.dtype == bool
    assert not mask.any()


def test_mask_unk_window_unseen():
    mask = unseen_count_vector_mask([[1, 2], [3]], [[1, UNK], [UNK]])
    assert mask.tolist() == [True, True]


def test_mask_empty_test_returns_empty_array():
    mask = unseen_count_vector_mask([[1]], [])
    assert mask.shape == (0,)
    assert mask.dtype == bool
