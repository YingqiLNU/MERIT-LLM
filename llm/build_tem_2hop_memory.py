#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build optional 2-hop temporal path memory for TEM-LLM.

This module is intentionally conservative: it learns relation-path rules
(r1, r2) -> rh from train/valid data and only keeps top path rules, then builds
sparse tail_2hop_{time}.npz matrices compatible with TiRGN/TEM row indexing.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm


def read_stat(dataset_dir):
    vals = open(os.path.join(dataset_dir, "stat.txt"), "r", encoding="utf-8").read().strip().split()
    return int(vals[0]), int(vals[1])


def read_quads(path):
    rows = []
    if not os.path.exists(path):
        return np.zeros((0, 4), dtype=np.int64)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 4:
                rows.append([int(p[0]), int(p[1]), int(p[2]), int(p[3])])
    return np.asarray(rows, dtype=np.int64)


def add_inverse(q, num_rels):
    if q.size == 0:
        return q
    inv = q[:, [2, 1, 0, 3]].copy()
    inv[:, 1] += num_rels
    return np.concatenate([q, inv], axis=0)


def learn_path_rules(quads_aug, num_rels_total, window=1440, min_support=2, top_rules=5000, max_paths_per_fact=200):
    out_by_s = defaultdict(list)
    for s, r, o, t in quads_aug.tolist():
        out_by_s[int(s)].append((int(r), int(o), int(t)))
    for s in out_by_s:
        out_by_s[s].sort(key=lambda x: x[2])

    counts = defaultdict(float)
    head_counts = defaultdict(float)
    pair_counts = defaultdict(float)
    sorted_facts = sorted(quads_aug.tolist(), key=lambda x: x[3])

    for s, rh, o, th in tqdm(sorted_facts, desc="Learn 2-hop path rules"):
        s, rh, o, th = int(s), int(rh), int(o), int(th)
        head_counts[rh] += 1.0
        found = 0
        for r1, x, t1 in out_by_s.get(s, []):
            if t1 >= th:
                break
            if th - t1 > window:
                continue
            for r2, o2, t2 in out_by_s.get(x, []):
                if t2 >= th:
                    break
                if o2 != o:
                    continue
                if th - t2 > window:
                    continue
                counts[(r1, r2, rh)] += 1.0
                pair_counts[(r1, r2)] += 1.0
                found += 1
                if found >= max_paths_per_fact:
                    break
            if found >= max_paths_per_fact:
                break

    rules = []
    for (r1, r2, rh), c in counts.items():
        if c < min_support:
            continue
        conf = c / (pair_counts.get((r1, r2), 0.0) + 1e-12)
        w = conf * math.log(1.0 + c)
        rules.append((r1, r2, rh, w, c, conf))
    rules.sort(key=lambda x: x[3], reverse=True)
    rules = rules[:top_rules]

    by_pair = defaultdict(list)
    details = {}
    for r1, r2, rh, w, c, conf in rules:
        by_pair[(r1, r2)].append((rh, w))
        details["{}:{}->{}".format(r1, r2, rh)] = {"count": c, "confidence": conf, "weight": w}
    for k in list(by_pair.keys()):
        by_pair[k].sort(key=lambda x: x[1], reverse=True)
    return by_pair, details


def build_for_time(time_key, hist_events, by_pair, num_ents, num_rels_total,
                   window=720, decay=0.1, time_scale=24.0, max_paths_per_subject=500):
    out_by_s = defaultdict(list)
    for s, r, o, ti in hist_events:
        if time_key - ti <= 0:
            continue
        if time_key - ti > window:
            continue
        out_by_s[int(s)].append((int(r), int(o), int(ti)))

    rows, cols, vals = [], [], []
    for s, edges1 in out_by_s.items():
        path_count = 0
        for r1, x, t1 in edges1:
            for r2, o, t2 in out_by_s.get(x, []):
                targets = by_pair.get((r1, r2))
                if not targets:
                    continue
                dt = float(time_key - max(t1, t2)) / float(time_scale)
                dscore = math.exp(-float(decay) * dt)
                row_base = int(s) * num_rels_total
                for rh, w in targets[:5]:
                    rows.append(row_base + int(rh))
                    cols.append(int(o))
                    vals.append(float(w) * dscore)
                path_count += 1
                if path_count >= max_paths_per_subject:
                    break
            if path_count >= max_paths_per_subject:
                break
    shape = (num_ents * num_rels_total, num_ents)
    if not vals:
        return sp.csr_matrix(shape, dtype=np.float32)
    mat = sp.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=shape, dtype=np.float32)
    mat.sum_duplicates()
    return mat.tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--rule-source", default="train_valid", choices=["train", "train_valid"])
    ap.add_argument("--learn-window", type=float, default=1440.0)
    ap.add_argument("--memory-window", type=float, default=720.0)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--top-rules", type=int, default=5000)
    ap.add_argument("--decay", type=float, default=0.1)
    ap.add_argument("--time-scale", type=float, default=24.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ddir = os.path.join(args.data_dir, args.dataset)
    out_dir = args.output_dir or os.path.join(ddir, "tem_2hop")
    os.makedirs(out_dir, exist_ok=True)
    num_ents, num_rels = read_stat(ddir)
    num_rels_total = num_rels * 2
    train = read_quads(os.path.join(ddir, "train.txt"))
    valid = read_quads(os.path.join(ddir, "valid.txt"))
    test = read_quads(os.path.join(ddir, "test.txt"))
    allq = np.concatenate([train, valid, test], axis=0)
    all_times = sorted(set(int(x) for x in allq[:, 3].tolist()))
    rule_q = np.concatenate([train, valid], axis=0) if args.rule_source == "train_valid" else train
    rule_aug = add_inverse(rule_q, num_rels)
    all_aug = add_inverse(allq, num_rels)
    all_aug = all_aug[np.argsort(all_aug[:, 3])]
    by_pair, details = learn_path_rules(rule_aug, num_rels_total, window=args.learn_window,
                                        min_support=args.min_support, top_rules=args.top_rules)
    with open(os.path.join(out_dir, "path_rule_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "num_path_rules": sum(len(v) for v in by_pair.values()), "rules": details}, f, indent=2)

    hist = []
    ptr = 0
    for time_key in tqdm(all_times, desc="Build 2-hop TEM memory"):
        out_path = os.path.join(out_dir, "tail_2hop_{}.npz".format(time_key))
        while ptr < len(all_aug) and int(all_aug[ptr, 3]) < time_key:
            s, r, o, ti = all_aug[ptr]
            hist.append((int(s), int(r), int(o), int(ti)))
            ptr += 1
        if os.path.exists(out_path) and not args.overwrite:
            continue
        mat = build_for_time(time_key, hist, by_pair, num_ents, num_rels_total,
                             window=args.memory_window, decay=args.decay, time_scale=args.time_scale)
        sp.save_npz(out_path, mat)
    print("2-hop TEM memory saved to", out_dir)


if __name__ == "__main__":
    main()
