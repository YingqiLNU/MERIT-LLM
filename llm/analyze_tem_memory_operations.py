# -*- coding: utf-8 -*-
"""Analyze TEM-LLM explicit memory operation logs.

Outputs:
  - operation_counts_by_time.csv
  - operation_counts_by_type.csv
  - memory_analysis_summary.json
  - memory_analysis_summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Any


def load_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-dir", default="../data/ICEWS14/tem_full")
    parser.add_argument("--output-dir", default="../results/tem_analysis")
    args = parser.parse_args()

    mem = Path(args.memory_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    op_path = mem / "operation_log.jsonl"
    state_path = mem / "final_memory_state.jsonl"
    summary_path = mem / "memory_summary.json"

    by_time: Dict[int, Counter] = defaultdict(Counter)
    by_type: Counter = Counter()
    reason_counts: Counter = Counter()
    total_ops = 0

    for op in load_jsonl(op_path) or []:
        t = int(op.get("time", 0))
        typ = str(op.get("op_type", "UNKNOWN"))
        by_time[t][typ] += 1
        by_type[typ] += 1
        reason_counts[str(op.get("reason", ""))] += 1
        total_ops += 1

    state_counts = Counter()
    confidence_sum = 0.0
    confidence_n = 0
    active_conf_sum = 0.0
    active_conf_n = 0
    for rec in load_jsonl(state_path) or []:
        active = bool(rec.get("active", False))
        state_counts["active" if active else "inactive"] += 1
        conf = float(rec.get("confidence", 0.0))
        confidence_sum += conf
        confidence_n += 1
        if active:
            active_conf_sum += conf
            active_conf_n += 1

    # operation_counts_by_time.csv
    all_types = sorted(by_type.keys())
    with (out / "operation_counts_by_time.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time"] + all_types + ["total"])
        for t in sorted(by_time):
            row = [t] + [by_time[t].get(k, 0) for k in all_types]
            row.append(sum(by_time[t].values()))
            writer.writerow(row)

    with (out / "operation_counts_by_type.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["operation", "count"])
        for k, v in by_type.most_common():
            writer.writerow([k, v])

    raw_summary: Dict[str, Any] = {}
    if summary_path.exists():
        raw_summary = json.load(summary_path.open("r", encoding="utf-8"))

    summary = {
        "memory_dir": str(mem),
        "total_operations": int(total_ops),
        "operation_counts": dict(by_type),
        "top_reasons": reason_counts.most_common(10),
        "state_counts": dict(state_counts),
        "mean_confidence_all": confidence_sum / confidence_n if confidence_n else 0.0,
        "mean_confidence_active": active_conf_sum / active_conf_n if active_conf_n else 0.0,
        "builder_summary": raw_summary,
    }
    with (out / "memory_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with (out / "memory_analysis_summary.md").open("w", encoding="utf-8") as f:
        f.write("# TEM-LLM Memory Operation Analysis\n\n")
        f.write("Memory directory: `{}`\n\n".format(mem))
        f.write("## Operation counts\n\n")
        for k, v in by_type.most_common():
            f.write("- {}: {}\n".format(k, v))
        f.write("\n## Final state\n\n")
        f.write("- active records: {}\n".format(state_counts.get("active", 0)))
        f.write("- inactive records: {}\n".format(state_counts.get("inactive", 0)))
        f.write("- mean confidence all: {:.6f}\n".format(summary["mean_confidence_all"]))
        f.write("- mean confidence active: {:.6f}\n".format(summary["mean_confidence_active"]))
        f.write("\n## Top operation reasons\n\n")
        for reason, count in reason_counts.most_common(10):
            f.write("- {}: {}\n".format(reason, count))

    print("saved", out / "operation_counts_by_time.csv")
    print("saved", out / "operation_counts_by_type.csv")
    print("saved", out / "memory_analysis_summary.json")
    print("saved", out / "memory_analysis_summary.md")


if __name__ == "__main__":
    main()
