import pandas as pd
import pytest

from cascadelad.data.loaders import base
from cascadelad.data.loaders.base import (
    LOADER_STATS,
    STANDARD_COLUMNS,
    LogLoader,
    get_loader,
    register_loader,
)


@pytest.fixture(autouse=True)
def clean_registry():
    saved = dict(base._REGISTRY)
    yield
    base._REGISTRY.clear()
    base._REGISTRY.update(saved)


def _frame(**overrides) -> pd.DataFrame:
    data = {
        "timestamp": pd.to_datetime(["2008-11-09 20:35:18", "2008-11-09 20:35:19"]),
        "content": ["a", "b"],
        "group_id": ["blk_1", "blk_2"],
        "label": pd.array([0, 1], dtype="int8"),
    }
    data.update(overrides)
    return pd.DataFrame(data)


def _register_dummy(name: str, df: pd.DataFrame, stats: dict | None = None) -> None:
    @register_loader(name)
    class Dummy(LogLoader):
        label_granularity = "group"

        def _load(self) -> pd.DataFrame:
            self.stats.update({k: 0 for k in LOADER_STATS} if stats is None else stats)
            return df


def test_registered_loader_round_trips():
    df = _frame()
    _register_dummy("dummy", df)
    out = get_loader("dummy", {"k": 1}).load()
    assert tuple(out.columns) == STANDARD_COLUMNS
    pd.testing.assert_frame_equal(out, df)


def test_duplicate_name_raises():
    _register_dummy("dup", _frame())
    with pytest.raises(ValueError, match="already registered"):
        _register_dummy("dup", _frame())


def test_unknown_name_raises_keyerror_listing_known():
    _register_dummy("known", _frame())
    with pytest.raises(KeyError, match="known"):
        get_loader("nope", {})


def test_wrong_or_extra_columns_raise():
    _register_dummy("extra", _frame().assign(extra=1))
    _register_dummy("missing", _frame().drop(columns="content"))
    _register_dummy("order", _frame()[["content", "timestamp", "group_id", "label"]])
    for name in ("extra", "missing", "order"):
        with pytest.raises(ValueError, match="expected columns"):
            get_loader(name, {}).load()


def test_label_outside_zero_one_raises():
    _register_dummy("badlabel", _frame(label=pd.array([0, 2], dtype="int8")))
    with pytest.raises(ValueError, match="label"):
        get_loader("badlabel", {}).load()


def test_load_resets_stats_each_call():
    @register_loader("counting")
    class Counting(LogLoader):
        label_granularity = "group"
        calls = 0

        def _load(self) -> pd.DataFrame:
            Counting.calls += 1
            self.stats.update({k: Counting.calls for k in LOADER_STATS})
            self.stats["extra"] = 1 if Counting.calls == 1 else 0
            return _frame()

    loader = get_loader("counting", {})
    loader.load()
    assert loader.stats["decode errors"] == 1 and loader.stats["extra"] == 1
    loader.load()
    assert loader.stats["decode errors"] == 2 and loader.stats["extra"] == 0


def test_missing_loader_stat_raises():
    _register_dummy("nostats", _frame(), stats={"decode errors": 0})
    with pytest.raises(ValueError, match=r"dropped lines \(no group id\)"):
        get_loader("nostats", {}).load()


def test_missing_label_granularity_raises():
    with pytest.raises(ValueError, match="label_granularity"):

        @register_loader("nogran")
        class NoGran(LogLoader):
            def _load(self) -> pd.DataFrame:
                return _frame()


def test_invalid_label_granularity_raises():
    with pytest.raises(ValueError, match="label_granularity"):

        @register_loader("badgran")
        class BadGran(LogLoader):
            label_granularity = "session"

            def _load(self) -> pd.DataFrame:
                return _frame()


def test_wrong_label_dtype_raises():
    _register_dummy("int64label", _frame(label=[0, 1]))
    with pytest.raises(ValueError, match="label.*int8"):
        get_loader("int64label", {}).load()


def test_wrong_timestamp_dtype_raises():
    _register_dummy("strtime", _frame(timestamp=["2008-11-09 20:35:18", "2008-11-09 20:35:19"]))
    with pytest.raises(ValueError, match="timestamp"):
        get_loader("strtime", {}).load()
