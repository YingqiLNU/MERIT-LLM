#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run MERIT-LLM performance-trick grid.

Usage:
  python run_merit_tricks_grid.py \
    --cmd-file ../results/tricks_grid/final_merit_test_command.txt \
    --out-dir ../results/tricks_grid

The base command should be a working MERIT-LLM test command. This script appends
optional reranking-trick flags and summarizes MRR/Hits.
"""
import argparse
import csv
import re
import subprocess
import time
from pathlib import Path


def read_text(path):
    return Path(path).read_text(encoding='utf-8', errors='ignore')


def normalize_command(cmd):
    return cmd.replace('\\\n', ' ').replace('\n', ' ').strip()


def parse_metric_from_line(line):
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", line)
    return float(nums[-1]) if nums else None


def parse_metrics(log_text):
    metrics = {'MRR': None, 'Hits@1': None, 'Hits@3': None, 'Hits@10': None, 'MRR_rel': None}
    for line in log_text.splitlines():
        low = line.lower()
        if 'filter_ent' in low and 'mrr' in low:
            metrics['MRR'] = parse_metric_from_line(line)
        if 'filter_ent' in low and 'hits' in low and '@ 1' in low:
            metrics['Hits@1'] = parse_metric_from_line(line)
        if 'filter_ent' in low and 'hits' in low and '@ 3' in low:
            metrics['Hits@3'] = parse_metric_from_line(line)
        if 'filter_ent' in low and 'hits' in low and '@ 10' in low:
            metrics['Hits@10'] = parse_metric_from_line(line)
        if 'filter_rel' in low and 'mrr' in low:
            metrics['MRR_rel'] = parse_metric_from_line(line)
    return metrics


def run_shell(cmd, log_path):
    start = time.perf_counter()
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, executable='/bin/bash')
    elapsed = time.perf_counter() - start
    log_text = proc.stdout or ''
    Path(log_path).write_text(log_text, encoding='utf-8', errors='ignore')
    out = parse_metrics(log_text)
    out['return_code'] = proc.returncode
    out['wall_time_sec'] = elapsed
    return out


def write_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cmd-file', required=True)
    ap.add_argument('--out-dir', default='../results/tricks_grid')
    ap.add_argument('--run-baseline', action='store_true', default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'logs').mkdir(exist_ok=True)
    base = normalize_command(read_text(args.cmd_file))

    variants = [
        ('baseline', ''),
        ('adaptive_default', '--tem-rule-adaptive'),
        ('adaptive_low_floor', '--tem-rule-adaptive --tem-rule-gate-floor 0.0'),
        ('adaptive_high_floor', '--tem-rule-adaptive --tem-rule-gate-floor 0.25'),
        ('adaptive_margin_003', '--tem-rule-adaptive --tem-rule-margin-threshold 0.03'),
        ('adaptive_margin_008', '--tem-rule-adaptive --tem-rule-margin-threshold 0.08'),
        ('adaptive_rank_fusion', '--tem-rule-adaptive --tem-rule-rank-fusion --tem-rule-rrf-k 60'),
        ('adaptive_rank_fusion_k30', '--tem-rule-adaptive --tem-rule-rank-fusion --tem-rule-rrf-k 30'),
        ('adaptive_norm_max', '--tem-rule-adaptive --tem-rule-norm max'),
        ('adaptive_norm_logsum', '--tem-rule-adaptive --tem-rule-norm logsum'),
        ('adaptive_protect_top1', '--tem-rule-adaptive --tem-rule-protect-top1 --tem-rule-protect-margin 0.20'),
        ('adaptive_rank_protect', '--tem-rule-adaptive --tem-rule-rank-fusion --tem-rule-protect-top1 --tem-rule-protect-margin 0.20'),
    ]

    rows = []
    for name, flags in variants:
        cmd = base + ' ' + flags
        log_path = out_dir / 'logs' / f'{name}.log'
        print('\n' + '=' * 100)
        print('[Variant]', name)
        print(cmd)
        res = run_shell(cmd, log_path)
        row = {'variant': name, 'flags': flags, **res, 'log_path': str(log_path)}
        rows.append(row)
        print(row)
        write_csv(rows, out_dir / 'tricks_grid_results_partial.csv')

    write_csv(rows, out_dir / 'tricks_grid_results.csv')
    print('\nSaved:', out_dir / 'tricks_grid_results.csv')


if __name__ == '__main__':
    main()
