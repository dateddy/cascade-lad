"""BGL loader (Loghub): one row per log line, per-line labels."""

import logging
import re
from itertools import islice
from pathlib import Path

import pandas as pd

from cascadelad.data.loaders.base import (
    REPLACEMENT_CHAR,
    STANDARD_COLUMNS,
    LogLoader,
    register_loader,
)

logger = logging.getLogger(__name__)


@register_loader("bgl")
class BGLLoader(LogLoader):
    label_granularity = "line"

    def _load(self) -> pd.DataFrame:
        cfg = self.cfg
        line_re = re.compile(cfg["line_regex"])
        normal_label = cfg["normal_label"]

        stamps: list[str] = []
        contents: list[str] = []
        nodes: list[str] = []
        labels: list[int] = []
        decode_errors = 0  # lines with a byte replaced by errors="replace" (D-eac4)
        n_read = 0
        with open(Path(cfg["raw_dir"]) / cfg["log_file"], encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(islice(f, cfg["max_lines"]), start=1):
                n_read = i
                decode_errors += REPLACEMENT_CHAR in line
                m = line_re.match(line.rstrip("\r\n"))
                if m is None:
                    raise ValueError(f"line {i}: does not match line_regex: {line[:100]!r}")
                stamps.append(m["time"])
                contents.append(m["content"] or "")
                nodes.append(m["node"])
                labels.append(0 if m["label"] == normal_label else 1)
        self.stats["decode errors"] = decode_errors
        self.stats["dropped lines (no group id)"] = 0  # every line has a Node field

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(stamps, format=cfg["timestamp_format"]),
                "content": contents,
                "group_id": nodes,
                "label": pd.array(labels, dtype="int8"),
            }
        )
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        logger.info("read %d raw lines, %d rows", n_read, len(df))
        return df[list(STANDARD_COLUMNS)]
