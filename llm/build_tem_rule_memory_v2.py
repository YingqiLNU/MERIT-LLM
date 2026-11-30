#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build high-confidence rule-aware temporal memory for TEM-LLM.

Version v2 is a denoised replacement for ``build_tem_rule_memory.py``.  It
keeps the same output format, so no change is required in ``main.py`` or
``rrgcn.py``:

    tail_rule_{time}.npz

with rows indexed by

    row = subject * (2 * num_relations) + target_relation
    col = candidate_tail

Main differences from v1:
  1. relation-transition confidence filtering;
  2. positive PMI calibration;
  3. short-term transition weighting;
  4. row-wise top-k pruning after sparse aggregation;
  5. low-confidence LLM semantic expansions are removed by default;
  6. explicit thresholds: --rule-conf-threshold, --pmi-threshold, --row-topk.
"""

from __future__ import print_function

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm


EPS = 1e-12


def read_stat(dataset_dir):
    p = os.path.join(dataset_dir, "stat.txt")
    vals = open(p, "r", encoding="utf-8").read().strip().split()
    if len(vals) < 2:
        raise ValueError("stat.txt should contain num_entities and num_relations")
    return int(vals[0]), int(vals[1])


def read_quadruples(path):
    if not os.path.exists(path):
        return np.zeros((0, 4), dtype=np.int64)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            rows.append([int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])])
    return np.asarray(rows, dtype=np.int64)


def add_inverse(quads, num_rels):
    if quads.size == 0:
        return quads
    inv = quads[:, [2, 1, 0, 3]].copy()
    inv[:, 1] += num_rels
    return np.concatenate([quads, inv], axis=0)


def load_llm_relation_memory(path, num_rels, sem_threshold=0.0):
    """Return semantic weights keyed by (body_relation, head_relation).

    The existing relation memory builders used several JSON layouts over the
    previous iterations.  This parser deliberately accepts all of them.
    """
    sem = defaultdict(float)
    if not path or not os.path.exists(path):
        return sem
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "policies" in data:
        data = data["policies"]
    if isinstance(data, dict) and "relations" in data:
        data = data["relations"]
    if isinstance(data, dict) and "memory" in data:
        data = data["memory"]

    if not isinstance(data, dict):
        return sem

    for head_key, val in data.items():
        try:
            rh = int(head_key)
        except Exception:
            continue
        if rh < 0 or rh >= num_rels:
            continue

        rels = None
        if isinstance(val, dict):
            rels = (val.get("related_relations") or val.get("relations") or
                    val.get("related") or val.get("body_relations") or
                    val.get("semantic_relations"))
        elif isinstance(val, list):
            rels = val
        if not rels:
            continue

        for item in rels:
            rb = None
            w = 1.0
            if isinstance(item, dict):
                for k in ["id", "relation_id", "rel_id", "rid", "relation"]:
                    if k in item:
                        rb = item[k]
                        break
                w = item.get("weight", item.get("score", item.get("confidence", 1.0)))
            else:
                rb = item
            try:
                rb = int(rb)
                w = float(w)
            except Exception:
                continue
            if rb < 0 or rb >= num_rels:
                continue
            if w < sem_threshold:
                continue
            sem[(rb, rh)] = max(sem[(rb, rh)], w)
            # mirror semantic association for inverse relations
            sem[(rb + num_rels, rh + num_rels)] = max(sem[(rb + num_rels, rh + num_rels)], w)
    return sem


def load_rule_reliability_bank(path):
    """Load offline coarse-to-fine rule reliability keyed by (rb, rh)."""
    bank = {}
    if not path or not os.path.exists(path):
        return bank
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rules = data.get("rules", data) if isinstance(data, dict) else {}
    if not isinstance(rules, dict):
        return bank
    for key, item in rules.items():
        if not isinstance(item, dict):
            continue
        try:
            if "body_relation" in item and "head_relation" in item:
                rb, rh = int(item["body_relation"]), int(item["head_relation"])
            else:
                a, b = str(key).split("->", 1)
                rb, rh = int(a), int(b)
        except Exception:
            continue
        bank[(rb, rh)] = {
            "plausible": bool(item.get("coarse_plausible", item.get("plausible", True))),
            "fine_reliability": float(max(0.0, min(1.0, float(item.get("fine_reliability", 1.0))))),
            "reason": str(item.get("coarse_reason", item.get("reason", ""))),
        }
    return bank


def _positive_pmi(count, rb_out_count, rh_in_count, total_trans, num_rel_total, smooth):
    p_pair = (count + smooth) / (total_trans + smooth * num_rel_total * num_rel_total + EPS)
    p_rb = (rb_out_count + smooth) / (total_trans + smooth * num_rel_total + EPS)
    p_rh = (rh_in_count + smooth) / (total_trans + smooth * num_rel_total + EPS)
    return max(0.0, math.log((p_pair + EPS) / (p_rb * p_rh + EPS)))


def learn_relation_rules_v2(quads_aug,
                            num_rels_total,
                            max_interval=None,
                            min_support=2,
                            rule_conf_threshold=0.003,
                            pmi_threshold=0.1,
                            llm_sem=None,
                            llm_sem_threshold=0.0,
                            allow_llm_only=False,
                            lambda_conf=1.0,
                            lambda_pmi=0.2,
                            lambda_short=0.5,
                            lambda_llm=0.15,
                            short_window=720.0,
                            short_decay=0.10,
                            time_scale=24.0,
                            pmi_smooth=1.0,
                            top_targets_per_body=8,
                            rule_reliability=None,
                            coarse_rule_filter=False,
                            require_rule_reliability=False,
                            min_fine_reliability=0.0,
                            fine_reliability_alpha=1.0):
    """Learn denoised body_relation -> head_relation transition weights."""
    pair_events = defaultdict(list)
    rel_event_count = defaultdict(float)

    for s, r, o, t in quads_aug.tolist():
        s, r, o, t = int(s), int(r), int(o), int(t)
        pair_events[(s, o)].append((t, r))
        rel_event_count[r] += 1.0

    trans_count = defaultdict(float)
    trans_short_weight = defaultdict(float)
    trans_short_count = defaultdict(float)
    rb_out_count = defaultdict(float)
    rh_in_count = defaultdict(float)
    total_trans = 0.0

    for evs in pair_events.values():
        evs.sort(key=lambda x: x[0])
        n = len(evs)
        for i in range(n):
            tb, rb = evs[i]
            for j in range(i + 1, n):
                th, rh = evs[j]
                if th <= tb:
                    continue
                dt = float(th - tb)
                if max_interval is not None and dt > max_interval:
                    break
                key = (rb, rh)
                trans_count[key] += 1.0
                rb_out_count[rb] += 1.0
                rh_in_count[rh] += 1.0
                total_trans += 1.0
                if short_window is None or dt <= short_window:
                    trans_short_count[key] += 1.0
                    trans_short_weight[key] += math.exp(-float(short_decay) * (dt / float(time_scale)))

    llm_sem = llm_sem or {}
    rule_reliability = rule_reliability or {}
    details = {}
    kept = {}
    drop_stats = defaultdict(int)

    keys = set(trans_count.keys())
    if allow_llm_only:
        keys = keys | set(llm_sem.keys())

    for rb, rh in keys:
        c = float(trans_count.get((rb, rh), 0.0))
        sem = float(llm_sem.get((rb, rh), 0.0))
        if sem < llm_sem_threshold:
            sem = 0.0

        if c < float(min_support):
            if not (allow_llm_only and sem > 0):
                drop_stats["min_support"] += 1
                continue

        denom = float(rel_event_count.get(rb, 0.0)) + EPS
        conf = c / denom
        if conf < rule_conf_threshold:
            if not (allow_llm_only and sem > 0 and c > 0):
                drop_stats["confidence"] += 1
                continue

        pmi = _positive_pmi(
            c,
            rb_out_count.get(rb, 0.0),
            rh_in_count.get(rh, 0.0),
            total_trans,
            num_rels_total,
            pmi_smooth,
        )
        if pmi < pmi_threshold:
            drop_stats["pmi"] += 1
            continue

        short_conf = float(trans_short_weight.get((rb, rh), 0.0)) / denom
        short_ratio = float(trans_short_count.get((rb, rh), 0.0)) / (c + EPS)

        base_score = (float(lambda_conf) * conf +
                      float(lambda_pmi) * pmi +
                      float(lambda_short) * short_conf +
                      float(lambda_llm) * sem)
        if base_score <= 0:
            drop_stats["nonpositive_score"] += 1
            continue

        rel_item = rule_reliability.get((rb, rh))
        if rel_item is None and require_rule_reliability:
            drop_stats["missing_reliability"] += 1
            continue

        plausible = True if rel_item is None else bool(rel_item.get("plausible", True))
        fine_reliability = 1.0 if rel_item is None else float(rel_item.get("fine_reliability", 1.0))
        fine_reliability = max(0.0, min(1.0, fine_reliability))

        if coarse_rule_filter and not plausible:
            drop_stats["coarse_implausible"] += 1
            continue
        if fine_reliability < float(min_fine_reliability):
            drop_stats["fine_reliability"] += 1
            continue

        alpha = max(0.0, min(1.0, float(fine_reliability_alpha)))
        reliability_factor = (1.0 - alpha) + alpha * fine_reliability
        score = float(base_score) * float(reliability_factor)
        if score <= 0:
            drop_stats["nonpositive_reliable_score"] += 1
            continue

        kept[(rb, rh)] = float(score)
        details["{}->{}".format(rb, rh)] = {
            "count": c,
            "confidence": conf,
            "pmi_pos": pmi,
            "short_conf": short_conf,
            "short_ratio": short_ratio,
            "llm_sem": sem,
            "coarse_plausible": plausible,
            "fine_reliability": fine_reliability,
            "reliability_factor": reliability_factor,
            "base_weight": float(base_score),
            "weight": float(score),
        }

    by_body = defaultdict(list)
    for (rb, rh), w in kept.items():
        by_body[int(rb)].append((int(rh), float(w)))

    for rb in list(by_body.keys()):
        by_body[rb].sort(key=lambda x: x[1], reverse=True)
        if top_targets_per_body and int(top_targets_per_body) > 0:
            by_body[rb] = by_body[rb][:int(top_targets_per_body)]

    summary = {
        "raw_transition_edges": int(len(trans_count)),
        "llm_sem_edges": int(len(llm_sem)),
        "rule_reliability_edges": int(len(rule_reliability)),
        "coarse_rule_filter": bool(coarse_rule_filter),
        "fine_reliability_alpha": float(fine_reliability_alpha),
        "min_fine_reliability": float(min_fine_reliability),
        "kept_edges_before_body_topk": int(len(kept)),
        "kept_edges_after_body_topk": int(sum(len(v) for v in by_body.values())),
        "num_body_relations": int(len(by_body)),
        "total_transitions": float(total_trans),
        "drop_stats": dict(drop_stats),
    }
    return by_body, details, summary


def rowwise_topk_csr(mat, k):
    """Keep at most k largest values in every non-empty row of a CSR matrix."""
    if k is None or int(k) <= 0:
        return mat
    k = int(k)
    mat = mat.tocsr()
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    nz_rows = np.flatnonzero(np.diff(indptr) > 0)
    if len(nz_rows) == 0:
        return mat

    out_rows = []
    out_cols = []
    out_vals = []
    for r in nz_rows:
        start, end = indptr[r], indptr[r + 1]
        length = end - start
        if length <= k:
            chosen = np.arange(start, end)
        else:
            local = data[start:end]
            # take top-k, then sort descending for deterministic output
            local_idx = np.argpartition(local, -k)[-k:]
            local_idx = local_idx[np.argsort(local[local_idx])[::-1]]
            chosen = start + local_idx
        out_rows.append(np.full(len(chosen), r, dtype=np.int64))
        out_cols.append(indices[chosen].astype(np.int64, copy=False))
        out_vals.append(data[chosen].astype(np.float32, copy=False))

    rows = np.concatenate(out_rows) if out_rows else np.asarray([], dtype=np.int64)
    cols = np.concatenate(out_cols) if out_cols else np.asarray([], dtype=np.int64)
    vals = np.concatenate(out_vals) if out_vals else np.asarray([], dtype=np.float32)
    return sp.coo_matrix((vals, (rows, cols)), shape=mat.shape, dtype=np.float32).tocsr()


def build_memory_for_time_v2(time_key,
                             hist_events,
                             by_body,
                             num_ents,
                             num_rels_total,
                             decay=0.1,
                             time_scale=24.0,
                             max_age=None,
                             top_targets=8,
                             short_window=720.0,
                             short_memory_boost=0.25,
                             row_topk=20):
    rows, cols, vals = [], [], []
    for s, rb, o, ti in hist_events:
        dt = float(time_key - ti)
        if dt <= 0:
            continue
        if max_age is not None and dt > max_age:
            continue
        targets = by_body.get(int(rb))
        if not targets:
            continue
        dscore = math.exp(-float(decay) * (dt / float(time_scale)))
        if short_window is not None and dt <= short_window:
            dscore *= (1.0 + float(short_memory_boost))
        row_base = int(s) * num_rels_total
        for rh, w in targets[:int(top_targets)]:
            rows.append(row_base + int(rh))
            cols.append(int(o))
            vals.append(float(w) * dscore)

    shape = (num_ents * num_rels_total, num_ents)
    if not vals:
        return sp.csr_matrix(shape, dtype=np.float32)
    mat = sp.coo_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=shape, dtype=np.float32)
    mat.sum_duplicates()
    mat = mat.tocsr()
    mat = rowwise_topk_csr(mat, row_topk)
    mat.eliminate_zeros()
    return mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--llm-relation-memory", default=None)
    ap.add_argument("--rule-reliability-bank", default=None,
                    help="offline coarse-to-fine weighted_rule_bank.json")
    ap.add_argument("--coarse-rule-filter", action="store_true", default=False,
                    help="drop rules marked implausible by the offline LLM coarse evaluator")
    ap.add_argument("--require-rule-reliability", action="store_true", default=False,
                    help="drop rules missing from the reliability bank")
    ap.add_argument("--min-fine-reliability", type=float, default=0.0,
                    help="minimum deterministic fine-grained rule reliability in [0,1]")
    ap.add_argument("--fine-reliability-alpha", type=float, default=1.0,
                    help="0 keeps original V2 weights; 1 fully multiplies by fine reliability")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--rule-source", default="train_valid", choices=["train", "train_valid"])

    # rule learning filters
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--rule-conf-threshold", type=float, default=0.003)
    ap.add_argument("--pmi-threshold", type=float, default=0.1)
    ap.add_argument("--pmi-smooth", type=float, default=1.0)
    ap.add_argument("--rule-max-interval", type=float, default=4320.0)

    # LLM semantic relation expansion controls
    ap.add_argument("--llm-sem-threshold", type=float, default=0.0)
    ap.add_argument("--allow-llm-only", action="store_true", default=False,
                    help="allow LLM-only relation edges; off by default for denoising")

    # scoring weights
    ap.add_argument("--lambda-conf", type=float, default=1.0)
    ap.add_argument("--lambda-pmi", type=float, default=0.2)
    ap.add_argument("--lambda-short", type=float, default=0.5)
    ap.add_argument("--lambda-llm", type=float, default=0.15)

    # time / memory controls
    ap.add_argument("--short-window", type=float, default=720.0)
    ap.add_argument("--short-decay", type=float, default=0.10)
    ap.add_argument("--memory-max-age", type=float, default=4320.0)
    ap.add_argument("--decay", type=float, default=0.1)
    ap.add_argument("--time-scale", type=float, default=24.0)
    ap.add_argument("--short-memory-boost", type=float, default=0.25)

    # pruning controls
    ap.add_argument("--top-targets-per-body", type=int, default=8)
    ap.add_argument("--row-topk", type=int, default=20)

    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ddir = os.path.join(args.data_dir, args.dataset)
    out_dir = args.output_dir or os.path.join(ddir, "tem_rule_v2")
    os.makedirs(out_dir, exist_ok=True)

    num_ents, num_rels = read_stat(ddir)
    num_rels_total = num_rels * 2

    train = read_quadruples(os.path.join(ddir, "train.txt"))
    valid = read_quadruples(os.path.join(ddir, "valid.txt"))
    test = read_quadruples(os.path.join(ddir, "test.txt"))
    all_for_times = np.concatenate([train, valid, test], axis=0)
    all_times = sorted(set(int(x) for x in all_for_times[:, 3].tolist()))

    if args.rule_source == "train_valid":
        rule_quads = np.concatenate([train, valid], axis=0)
    else:
        rule_quads = train

    rule_aug = add_inverse(rule_quads, num_rels)
    all_aug = add_inverse(all_for_times, num_rels)
    all_aug = all_aug[np.argsort(all_aug[:, 3])]

    sem = load_llm_relation_memory(
        args.llm_relation_memory,
        num_rels,
        sem_threshold=args.llm_sem_threshold,
    )
    reliability_bank = load_rule_reliability_bank(args.rule_reliability_bank)
    if args.rule_reliability_bank:
        print("Loaded rule reliability bank:", args.rule_reliability_bank, "edges=", len(reliability_bank))

    by_body, details, summary = learn_relation_rules_v2(
        rule_aug,
        num_rels_total=num_rels_total,
        max_interval=args.rule_max_interval,
        min_support=args.min_support,
        rule_conf_threshold=args.rule_conf_threshold,
        pmi_threshold=args.pmi_threshold,
        llm_sem=sem,
        llm_sem_threshold=args.llm_sem_threshold,
        allow_llm_only=args.allow_llm_only,
        lambda_conf=args.lambda_conf,
        lambda_pmi=args.lambda_pmi,
        lambda_short=args.lambda_short,
        lambda_llm=args.lambda_llm,
        short_window=args.short_window,
        short_decay=args.short_decay,
        time_scale=args.time_scale,
        pmi_smooth=args.pmi_smooth,
        top_targets_per_body=args.top_targets_per_body,
        rule_reliability=reliability_bank,
        coarse_rule_filter=args.coarse_rule_filter,
        require_rule_reliability=args.require_rule_reliability,
        min_fine_reliability=args.min_fine_reliability,
        fine_reliability_alpha=args.fine_reliability_alpha,
    )

    config = vars(args).copy()
    with open(os.path.join(out_dir, "rule_stats_v2.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dataset": args.dataset,
            "num_entities": num_ents,
            "num_relations_total": num_rels_total,
            "config": config,
            "summary": summary,
            "rules": details,
        }, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "rule_edges_v2.tsv"), "w", encoding="utf-8") as f:
        f.write("body_relation\thead_relation\tweight\tbase_weight\tcoarse_plausible\tfine_reliability\treliability_factor\tcount\tconfidence\tpmi_pos\tshort_conf\tshort_ratio\tllm_sem\n")
        for key, item in sorted(details.items(), key=lambda kv: kv[1]["weight"], reverse=True):
            rb, rh = key.split("->")
            f.write("{}\t{}\t{:.8f}\t{:.8f}\t{}\t{:.8f}\t{:.8f}\t{:.0f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\n".format(
                rb, rh, item["weight"], item.get("base_weight", item["weight"]),
                int(item.get("coarse_plausible", True)), item.get("fine_reliability", 1.0),
                item.get("reliability_factor", 1.0), item["count"], item["confidence"], item["pmi_pos"],
                item["short_conf"], item["short_ratio"], item["llm_sem"]
            ))

    pointer = 0
    hist = []
    nnz_report = []
    for time_key in tqdm(all_times, desc="Build rule-aware TEM memory v2"):
        out_path = os.path.join(out_dir, "tail_rule_{}.npz".format(time_key))
        while pointer < len(all_aug) and int(all_aug[pointer, 3]) < time_key:
            s, r, o, ti = all_aug[pointer]
            hist.append((int(s), int(r), int(o), int(ti)))
            pointer += 1
        if os.path.exists(out_path) and not args.overwrite:
            continue
        mat = build_memory_for_time_v2(
            time_key,
            hist,
            by_body,
            num_ents,
            num_rels_total,
            decay=args.decay,
            time_scale=args.time_scale,
            max_age=args.memory_max_age,
            top_targets=args.top_targets_per_body,
            short_window=args.short_window,
            short_memory_boost=args.short_memory_boost,
            row_topk=args.row_topk,
        )
        nnz_report.append((int(time_key), int(mat.nnz)))
        sp.save_npz(out_path, mat)

    with open(os.path.join(out_dir, "memory_nnz_v2.tsv"), "w", encoding="utf-8") as f:
        f.write("time\tnnz\n")
        for t, nnz in nnz_report:
            f.write("{}\t{}\n".format(t, nnz))

    print("Rule-aware TEM memory v2 saved to", out_dir)
    print("Summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
