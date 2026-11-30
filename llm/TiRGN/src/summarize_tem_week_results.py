# -*- coding: utf-8 -*-
"""Summarize TEM-LLM experiment logs into CSV and Markdown tables."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List

PATTERNS = {
    "raw_ent_mrr": r"MRR \(raw_ent\): ([0-9.]+)",
    "raw_ent_h1": r"Hits \(raw_ent\) @ 1: ([0-9.]+)",
    "raw_ent_h3": r"Hits \(raw_ent\) @ 3: ([0-9.]+)",
    "raw_ent_h10": r"Hits \(raw_ent\) @ 10: ([0-9.]+)",
    "filter_ent_mrr": r"MRR \(filter_ent\): ([0-9.]+)",
    "filter_ent_h1": r"Hits \(filter_ent\) @ 1: ([0-9.]+)",
    "filter_ent_h3": r"Hits \(filter_ent\) @ 3: ([0-9.]+)",
    "filter_ent_h10": r"Hits \(filter_ent\) @ 10: ([0-9.]+)",
    "raw_rel_mrr": r"MRR \(raw_rel\): ([0-9.]+)",
    "raw_rel_h1": r"Hits \(raw_rel\) @ 1: ([0-9.]+)",
    "raw_rel_h3": r"Hits \(raw_rel\) @ 3: ([0-9.]+)",
    "raw_rel_h10": r"Hits \(raw_rel\) @ 10: ([0-9.]+)",
    "filter_rel_mrr": r"MRR \(filter_rel\): ([0-9.]+)",
    "filter_rel_h1": r"Hits \(filter_rel\) @ 1: ([0-9.]+)",
    "filter_rel_h3": r"Hits \(filter_rel\) @ 3: ([0-9.]+)",
    "filter_rel_h10": r"Hits \(filter_rel\) @ 10: ([0-9.]+)",
}

DEBUG_PATTERNS = {
    "debug_ent_nnz": r"ent enabled=True lambda=[0-9.]+ shape=\([^)]+\) nnz=([0-9]+)",
    "debug_rel_nnz": r"rel enabled=True lambda=[0-9.]+ shape=\([^)]+\) nnz=([0-9]+)",
    "debug_gate": r"gate_mode=([a-zA-Z_]+)",
}


def parse_log(path: Path) -> Dict[str, str]:
    text = path.read_text(errors="ignore")
    row: Dict[str, str] = {"name": path.stem, "log": str(path)}
    for key, pat in PATTERNS.items():
        m = re.search(pat, text)
        row[key] = m.group(1) if m else ""
    for key, pat in DEBUG_PATTERNS.items():
        m = re.search(pat, text)
        row[key] = m.group(1) if m else ""
    return row


def fnum(x: str, default: float = -1.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def write_markdown(rows: List[Dict[str, str]], out: Path) -> None:
    sorted_rows = [r for r in rows if r.get("filter_ent_mrr")]
    sorted_rows.sort(key=lambda r: (fnum(r.get("filter_ent_mrr", "")), fnum(r.get("filter_rel_mrr", ""))), reverse=True)
    cols = ["name", "filter_ent_mrr", "filter_ent_h1", "filter_ent_h10", "filter_rel_mrr", "filter_rel_h1", "filter_rel_h10", "raw_ent_mrr", "raw_rel_mrr", "debug_gate"]
    with out.open("w", encoding="utf-8") as f:
        f.write("# TEM-LLM Result Summary\n\n")
        f.write("Sorted by filtered entity MRR, then filtered relation MRR.\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for r in sorted_rows:
            f.write("| " + " | ".join(r.get(c, "") for c in cols) + " |\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="../results/tem_week")
    parser.add_argument("--output-prefix", default="../results/tem_week_summary")
    args = parser.parse_args()

    log_dir = Path(args.results_dir)
    logs = sorted(log_dir.glob("*.log"))
    if not logs:
        print("No logs found in", log_dir)
        return

    rows = [parse_log(p) for p in logs]
    csv_path = Path(args.output_prefix + ".csv")
    md_path = Path(args.output_prefix + ".md")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["name", "log"] + list(PATTERNS.keys()) + list(DEBUG_PATTERNS.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    write_markdown(rows, md_path)
    print("saved", csv_path)
    print("saved", md_path)

    ranked = [r for r in rows if r.get("filter_ent_mrr")]
    ranked.sort(key=lambda r: (fnum(r.get("filter_ent_mrr", "")), fnum(r.get("filter_rel_mrr", ""))), reverse=True)
    print("name,filter_ent_mrr,filter_ent_h1,filter_ent_h10,filter_rel_mrr,filter_rel_h1,filter_rel_h10")
    for r in ranked[:30]:
        print("{},{},{},{},{},{},{}".format(
            r["name"], r.get("filter_ent_mrr", ""), r.get("filter_ent_h1", ""), r.get("filter_ent_h10", ""),
            r.get("filter_rel_mrr", ""), r.get("filter_rel_h1", ""), r.get("filter_rel_h10", ""),
        ))


if __name__ == "__main__":
    main()
