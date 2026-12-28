"""Severity that a log records on each line (spec v0.4, 3.5.1). Nothing here reads a label.

The loaders drop the severity, and changing them would change every processed cache key, so it is
read from the raw file a second time and joined on the row number, as `new_templates` does. The
contents must match those of the loader row by row, which proves the join.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd


def read_severity(dataset_cfg: Mapping, severity_cfg: Mapping, content: pd.Series) -> np.ndarray:
    """Severity per row of ``loader.load()``, in its order.

    `content` is the loader's content column for the same dataset config.
    """
    if dataset_cfg["name"] not in severity_cfg["datasets"]:
        raise ValueError(f"no severity is defined for dataset {dataset_cfg['name']!r}")
    line_re = re.compile(dataset_cfg["line_regex"])
    severity_re = re.compile(severity_cfg["regex"])

    stamps: list[str] = []
    contents: list[str] = []
    levels: list[str] = []
    path = Path(dataset_cfg["raw_dir"]) / dataset_cfg["log_file"]
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(islice(f, dataset_cfg["max_lines"]), start=1):
            m = line_re.match(line.rstrip("\r\n"))
            level = severity_re.search(line)
            if m is None or level is None:
                raise ValueError(f"line {i}: no severity found: {line[:100]!r}")
            stamps.append(m["time"])
            contents.append(m["content"] or "")
            levels.append(level["level"])

    # The loader's order: by timestamp, equal timestamps in file order.
    times = pd.to_datetime(stamps, format=dataset_cfg["timestamp_format"])
    order = np.argsort(times.to_numpy(), kind="stable")
    if len(order) != len(content):
        raise ValueError(f"{len(order)} severities for {len(content)} content rows")
    if not np.array_equal(np.asarray(contents, dtype=object)[order], content.to_numpy(object)):
        raise ValueError("severity rows do not line up with the loader's content")
    return np.asarray(levels, dtype=object)[order]


def severe_lines(severity: np.ndarray, severity_cfg: Mapping) -> np.ndarray:
    """True where the severity is one of ``severe``. A level outside ``levels`` raises."""
    severe, levels = set(severity_cfg["severe"]), set(severity_cfg["levels"])
    if not severe <= levels:
        raise ValueError(f"severe levels {sorted(severe - levels)} are not in levels")
    unknown = set(pd.unique(np.asarray(severity, dtype=object))) - levels
    if unknown:
        raise ValueError(f"unknown severity levels: {sorted(map(str, unknown))}")
    return np.isin(np.asarray(severity, dtype=str), sorted(severe))
