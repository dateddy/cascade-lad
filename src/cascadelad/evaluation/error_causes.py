"""Wrong decisions of the LLM per cause (spec 9.2, item 3), from stored runs of the template gate.

Descriptive only: nothing here feeds back into the method.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from cascadelad.methods.template_gate import flagged_templates
from cascadelad.verifiers.template_judge import Judgement

RULE = "none"  # the first answer of the main model, no second source
KEY = ["fold", "template_id", "text"]


def wrong_decisions(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(templates the LLM alone judges wrongly, the windows of each that are wrong the same way).

    Both follow from the stored lines, and must agree with the counts in the run's metrics.json.
    """
    lines = pd.read_parquet(run_dir / "evidence.parquet")
    answers = pd.read_parquet(run_dir / "answers.parquet")
    pred = pd.read_parquet(run_dir / "predictions.parquet").set_index("window")[RULE]
    counts = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["templates"][RULE]
    for frame in (lines, answers):
        frame["text"] = frame["text"].fillna("")  # a template that was never widened has no text
    new = lines[lines["template_id"].notna()]

    first = answers[(answers["model"] == "main") & (answers["nth_line"] == 0)]
    judged = {r.Index: [Judgement(r.a, r.b, r.c, r.format_error)] for r in first.itertuples()}
    flagged = flagged_templates(RULE, list(judged), main=judged)
    table = first.assign(flagged=first.index.isin(flagged))
    fault = new.groupby(KEY)["anomalous"].any().rename("fault").reset_index()
    table = table.merge(fault, on=KEY, validate="one_to_one")
    table["severe"] = table["line_pos"].map(lines.set_index("line_pos")["severe"]).astype(bool)
    wrong = table[table["flagged"] != table["fault"]]
    found = (int(wrong["flagged"].sum()), int(wrong["fault"].sum()), len(table))
    if found != (counts["fp"], counts["fn"], sum(counts.values())):
        raise ValueError(f"{run_dir}: false alarms, misses, templates {found}, metrics {counts}")

    windows = new[[*KEY, "window"]].drop_duplicates().merge(wrong[[*KEY, "flagged"]], on=KEY)
    truth = windows["window"].isin(lines.loc[lines["anomalous"], "window"])
    said = windows["window"].map(pred).astype(bool)
    return wrong, windows[(said == windows["flagged"]) & (truth != said)]


def cause_of(templates: Mapping, causes: Mapping, seen: set[str]) -> dict[str, str]:
    """Template id -> cause; every wrong template needs exactly one, no other id may be listed."""
    if templates.keys() != causes.keys():
        raise ValueError(f"causes {list(causes)}, but templates are listed under {list(templates)}")
    pairs = [(template, cause) for cause, ids in templates.items() for template in ids]
    out = dict(pairs)
    twice = sorted(t for t, n in Counter(t for t, _ in pairs).items() if n > 1)
    missing, extra = sorted(seen - out.keys()), sorted(out.keys() - seen)
    if twice or missing or extra:
        raise ValueError(f"listed twice {twice}, without a cause {missing}, not wrong {extra}")
    return out


def build(cfg: Mapping) -> str:
    """The table of `cfg["output"]`, also written there."""
    runs = {name: wrong_decisions(Path(cfg["runs_dir"]) / d) for name, d in cfg["periods"].items()}
    seen = {t for wrong, _ in runs.values() for t in wrong["template_id"]}
    cause = cause_of(cfg["templates"], cfg["causes"], seen)

    def cell(wrong: pd.DataFrame, windows: pd.DataFrame, key: str | None) -> str:
        if key is not None:
            wrong = wrong[wrong["template_id"].map(cause) == key]
            windows = windows[windows["template_id"].map(cause) == key]
        alarms = wrong[wrong["flagged"]]
        cleared = int((~alarms["severe"]).sum())
        misses = len(wrong) - len(alarms)
        return f"{len(alarms)} / {misses} | {cleared} | {windows['window'].nunique()}"

    head = [f"{p}: false alarms / misses | cleared by severity | windows" for p in runs]
    rows = [(c["label"], key) for key, c in cfg["causes"].items()] + [("**All**", None)]
    text = "\n".join([
        "# Wrong decisions of the LLM on new BGL templates, by cause", "",
        "Written by `scripts/error_causes.py`. Rule: Qwen's first answer alone. "
        f"Runs: {', '.join(f'`{d}`' for d in cfg['periods'].values())}.", "",
        f"| Cause | {' | '.join(head)} |",
        "|---|" + "---|" * (3 * len(runs)),
        *(f"| {label} | {' | '.join(cell(*run, key) for run in runs.values())} |"
          for label, key in rows), "",
        "False alarms, misses: templates, counted once per fold. Cleared by severity: false alarms "
        "that v0.4 removes because the line is not FATAL or FAILURE. Windows: windows that are "
        "wrong in the same way and hold such a template; one window can count for several causes.",
        "", *(f"- **{c['label']}:** {c['definition']}" for c in cfg["causes"].values()), "",
    ])  # fmt: skip
    Path(cfg["output"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["output"]).write_text(text, encoding="utf-8")
    return text
