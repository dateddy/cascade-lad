"""Label-free report on the <UNK> events of a processed split (BGL test, RQ4 / D-424f).

Answers: how much of the test <UNK> rate is Drain splitting one message type into near-duplicate
template ids (a parser problem) and how much is a genuinely new message type. Only the columns in
READ_COLUMNS are ever read from the window files: never `label` or `line_labels`.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

WILDCARD = "<*>"
READ_COLUMNS = ["event_ids", "line_pos", "timestamp"]
SPLITS = ("train", "val", "test")


def drain_similarity(unk_tokens: Sequence[str], train_tokens: Sequence[str]) -> float:
    """Drain's token similarity of a new template against a train template.

    Same length only (else 0). A wildcard on the train side matches anything, as Drain matches a
    raw line against a cluster; a wildcard on the unk side never matches, because its lines vary.
    """
    if len(unk_tokens) != len(train_tokens) or not unk_tokens:
        return 0.0
    hits = sum(1 for u, t in zip(unk_tokens, train_tokens, strict=True) if t == WILDCARD or u == t)
    return hits / len(unk_tokens)


def literal_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    """Share of positions where both templates hold the same literal token (strict lower bound)."""
    if len(a) != len(b) or not a:
        return 0.0
    return sum(1 for x, y in zip(a, b, strict=True) if x == y and x != WILDCARD) / len(a)


def skeleton(tokens: Iterable[str], param_pattern: str) -> str:
    """Template with every parameter-like token turned into a wildcard, wildcard runs collapsed."""
    pattern = re.compile(param_pattern)
    out: list[str] = []
    for tok in tokens:
        tok = WILDCARD if pattern.fullmatch(tok) else tok
        if tok == WILDCARD and out and out[-1] == WILDCARD:
            continue
        out.append(tok)
    return " ".join(out)


def nearest_train_template(
    tokens: Sequence[str],
    train_tokens: Mapping[str, Sequence[str]],
    similarity: Callable[[Sequence[str], Sequence[str]], float],
) -> tuple[float, str | None]:
    """(best similarity, id of the train template that gives it); (0.0, None) if none is similar."""
    best, best_id = 0.0, None
    for key, ref in train_tokens.items():
        score = similarity(tokens, ref)
        if score > best:
            best, best_id = score, key
    return best, best_id


def first_seen(ids: Sequence) -> dict:
    """First position of every distinct id."""
    out: dict = {}
    for pos, key in enumerate(ids):
        out.setdefault(key, pos)
    return out


def unk_scale(event_ids: Sequence[Sequence[int]], unk_id: int) -> dict:
    """<UNK> share of events and share of windows with at least one <UNK>."""
    n_events = sum(len(w) for w in event_ids)
    n_unk = sum(sum(1 for e in w if e == unk_id) for w in event_ids)
    n_win = sum(1 for w in event_ids if any(e == unk_id for e in w))
    return {
        "windows": len(event_ids),
        "events": n_events,
        "unk_events": n_unk,
        "unk_event_rate": n_unk / n_events if n_events else 0.0,
        "windows_with_unk": n_win / len(event_ids) if event_ids else 0.0,
    }


def unk_concentration(counts: Mapping, top_ks: Iterable[int]) -> dict:
    """Share of the <UNK> events held by the k most frequent template ids."""
    ordered = sorted(counts.values(), reverse=True)
    total = sum(ordered)
    return {f"top{k}": sum(ordered[:k]) / total if total else 0.0 for k in top_ks}


def load_windows(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Windows of every split with READ_COLUMNS only (no label columns)."""
    return {
        name: pd.read_parquet(Path(processed_dir) / f"{name}.parquet", columns=READ_COLUMNS)
        for name in SPLITS
    }


def _flat(frame: pd.DataFrame, col: str) -> np.ndarray:
    return np.concatenate([np.asarray(x) for x in frame[col]])


def _window_ts(windows: Mapping[str, pd.DataFrame]):
    starts = np.concatenate([[x[0] for x in w["line_pos"]] for w in windows.values()])
    stamps = np.concatenate([w["timestamp"].to_numpy() for w in windows.values()])
    order = np.argsort(starts)
    starts, stamps = starts[order], stamps[order]

    def ts_of(pos: int):
        return stamps[max(int(np.searchsorted(starts, pos, side="right")) - 1, 0)]

    return ts_of


def build_report(processed_dir: Path, parsed_dir: Path, params: Mapping) -> dict:
    """All label-free measurements of the <UNK> events of the test split as one dict."""
    vocab = json.loads((Path(processed_dir) / "vocab.json").read_text(encoding="utf-8"))
    unk_id = vocab["token_to_id"][vocab["unk_token"]]
    special = {vocab["pad_token"], vocab["unk_token"]}
    train_ids = [t for t in vocab["token_to_id"] if t not in special]
    windows = load_windows(processed_dir)
    lines = pd.read_parquet(Path(parsed_dir) / "lines.parquet")
    final = json.loads((Path(parsed_dir) / "templates.json").read_text(encoding="utf-8"))
    tid, ttxt = lines["template_id"].to_numpy(), lines["template"].to_numpy()

    report: dict = {"vocab_size": len(vocab["token_to_id"]), "scale": {}}
    for name in ("val", "test"):
        report["scale"][name] = unk_scale(windows[name]["event_ids"].tolist(), unk_id)

    # template text of a train id as train last saw it
    train_pos = np.sort(_flat(windows["train"], "line_pos"))
    last = pd.Series(ttxt[train_pos], index=tid[train_pos])
    last = last[~last.index.duplicated(keep="last")]
    train_tokens = {i: last[i].split() for i in train_ids if i in last.index}
    by_len: dict[int, dict] = defaultdict(dict)
    for key, toks in train_tokens.items():
        by_len[len(toks)][key] = toks
    train_skeletons = {skeleton(t, params["param_pattern"]) for t in train_tokens.values()}

    test = windows["test"]
    test_pos, test_ev = _flat(test, "line_pos"), _flat(test, "event_ids")
    counts = Counter(tid[test_pos[test_ev == unk_id]])
    total = sum(counts.values())
    report["distinct_test_ids"] = int(len(set(tid[test_pos])))
    report["unk_ids"] = len(counts)
    report["concentration"] = unk_concentration(counts, params["top_ks"])
    report["top"] = [
        {"id": i, "events": n, "share": n / total, "template": final[i]}
        for i, n in counts.most_common(params["n_examples"])
    ]

    rows = []
    for i, n in counts.items():
        toks = final[i].split()
        pool = by_len.get(len(toks), {})
        drain, _ = nearest_train_template(toks, pool, drain_similarity)
        literal, _ = nearest_train_template(toks, pool, literal_similarity)
        sk = skeleton(toks, params["param_pattern"])
        rows.append((i, n, drain, literal, sk, sk in train_skeletons))
    df = pd.DataFrame(rows, columns=["id", "n", "drain", "literal", "skel", "skel_in_train"])
    sim = {}
    for th in params["similarity_thresholds"]:
        for col in ("drain", "literal"):
            m = df[col] >= th
            sim[f"{col}>={th}"] = {"ids": int(m.sum()), "event_share": float(df.n[m].sum() / total)}
    sim["skeleton_in_train"] = {
        "ids": int(df.skel_in_train.sum()),
        "event_share": float(df.n[df.skel_in_train].sum() / total),
    }
    sim["new_skeletons"] = int(df.skel[~df.skel_in_train].nunique())
    report["similarity"] = sim
    drain_th = params["split_threshold"]
    split_ids = set(df.id[(df.drain >= drain_th) | df.skel_in_train])
    n_win = sum(
        1
        for pos, ev in zip(test["line_pos"], test["event_ids"], strict=True)
        if any(tid[p] not in split_ids for p in np.asarray(pos)[np.asarray(ev) == unk_id])
    )
    report["if_split_candidates_merged"] = {
        "unk_event_rate": sum(n for i, n in counts.items() if i not in split_ids) / len(test_ev),
        "windows_with_unk": n_win / len(test),
    }

    # first appearance of every template id over the whole log, by week
    ts_of = _window_ts(windows)
    first = first_seen(tid)
    end_train, start_test = int(train_pos[-1]), int(test_pos.min())
    table = pd.DataFrame({"id": list(first), "pos": list(first.values())})
    table["ts"] = [ts_of(p) for p in table.pos]
    table["week"] = pd.to_datetime(table.ts).dt.to_period("W").astype(str)
    table["region"] = np.where(
        table.pos <= end_train, "train", np.where(table.pos < start_test, "val", "test")
    )
    table["unk"] = table.id.isin(counts)
    weekly = table.groupby("week").agg(new=("id", "size"), new_unk=("unk", "sum"))
    report["new_templates_per_week"] = {
        w: {"new": int(r.new), "new_unk": int(r.new_unk)} for w, r in weekly.iterrows()
    }
    report["new_templates_by_region"] = table.region.value_counts().to_dict()
    top_days = []
    for i, _ in counts.most_common(params["n_timeline"]):
        mask = tid[test_pos] == i
        days = pd.Series(
            np.repeat(test["timestamp"].to_numpy(), [len(x) for x in test["line_pos"]])[mask]
        )
        by_day = days.dt.date.value_counts()
        top_days.append(
            {
                "id": i,
                "first_seen": str(table.ts[table.id == i].iloc[0]),
                "active_days": len(by_day),
            }
            | {"max_day_share": float(by_day.max() / by_day.sum())}
        )
    report["top_timeline"] = top_days
    after = table[table.region != "train"]
    born = []
    for _, row in after.iterrows():
        toks = ttxt[row.pos].split()
        score, _ = nearest_train_template(toks, by_len.get(len(toks), {}), literal_similarity)
        born.append((score, skeleton(toks, params["param_pattern"]) in train_skeletons))
    report["born_after_train"] = {
        "n": len(born),
        **{
            f"literal>={th}": sum(1 for s, _ in born if s >= th)
            for th in params["similarity_thresholds"]
        },
        "skeleton_in_train": sum(1 for _, k in born if k),
    }
    return report
