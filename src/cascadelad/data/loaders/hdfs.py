"""HDFS_v1 loader: one row per (log line, block id) pair."""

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


@register_loader("hdfs")
class HDFSLoader(LogLoader):
    label_granularity = "group"

    def _load(self) -> pd.DataFrame:
        cfg = self.cfg
        raw_dir = Path(cfg["raw_dir"])
        line_re = re.compile(cfg["line_regex"])
        block_re = re.compile(cfg["block_regex"])

        stamps: list[str] = []
        contents: list[str] = []
        blocks: list[str] = []
        no_block = 0
        decode_errors = 0  # lines with a byte replaced by errors="replace" (D-eac4)
        n_read = 0
        with open(raw_dir / cfg["log_file"], encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(islice(f, cfg["max_lines"]), start=1):
                n_read = i
                decode_errors += REPLACEMENT_CHAR in line
                m = line_re.match(line.rstrip("\r\n"))
                if m is None:
                    raise ValueError(f"line {i}: does not match line_regex: {line[:100]!r}")
                ids = list(dict.fromkeys(block_re.findall(m["content"])))
                if not ids:
                    no_block += 1
                    continue
                for blk in ids:
                    stamps.append(f"{m['date']} {m['time']}")
                    contents.append(m["content"])
                    blocks.append(blk)
        self.stats["decode errors"] = decode_errors
        self.stats["dropped lines (no group id)"] = no_block

        labels = pd.read_csv(raw_dir / cfg["label_file"])
        block_ids = labels[cfg["block_column"]]
        dup = block_ids[block_ids.duplicated()]
        if len(dup):
            raise ValueError(
                f"{len(dup)} duplicate block ids in label file, e.g. {sorted(set(dup))[:3]}"
            )
        raw_labels = labels[cfg["label_column"]]
        bad = raw_labels[~raw_labels.isin(list(cfg["label_map"]))]
        if len(bad):
            raise ValueError(
                f"labels outside label_map {sorted(cfg['label_map'])}: "
                f"{sorted({str(v) for v in bad})}"
            )
        label_of = raw_labels.map(cfg["label_map"]).set_axis(block_ids).to_dict()
        missing = sorted(set(blocks) - label_of.keys())
        if missing:
            raise ValueError(f"{len(missing)} blocks have no label, e.g. {missing[:3]}")

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(stamps, format=cfg["timestamp_format"]),
                "content": contents,
                "group_id": blocks,
                "label": pd.array([label_of[b] for b in blocks], dtype="int8"),
            }
        )
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        extra = len(df) - (n_read - no_block)
        logger.info(
            "read %d raw lines, %d rows (%d extra from multi-block lines)", n_read, len(df), extra
        )
        return df[list(STANDARD_COLUMNS)]
