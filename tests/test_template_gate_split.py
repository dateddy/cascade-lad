"""The 70/10/20 configs of Thunderbird run the frozen gate 2 (D-222a) on another period only."""

import pytest
from hydra import compose, initialize
from omegaconf import OmegaConf

PERIOD = {"name", "start", "limit", "known_until", "folds"}


def _load(monkeypatch, name: str) -> dict:
    monkeypatch.setenv("CASCADELAD_MODELS", "models")
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose("config", [f"experiment={name}"])
    keys = ("template_gate", "gate_baselines", "dataset", "parser", "vocab", "llm", "evaluation")
    return {k: OmegaConf.to_container(cfg[k], resolve=True) for k in keys}


@pytest.mark.parametrize("slice_", ["thunderbird", "thunderbird_160m"])
def test_split_config_differs_from_the_folds_only_in_the_period(monkeypatch, slice_):
    split = _load(monkeypatch, f"template_gate_{slice_}_split")
    folds = _load(monkeypatch, f"template_gate_{slice_}_folds")
    period = split["template_gate"]
    assert (period["known_until"], period["start"], period["limit"]) == (70000, 80000, None)
    assert period["folds"] is None
    for cfg in (split, folds):
        cfg["template_gate"] = {k: v for k, v in cfg["template_gate"].items() if k not in PERIOD}
    assert split == folds
