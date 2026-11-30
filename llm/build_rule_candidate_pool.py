#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the candidate relation-transition pool for MERIT coarse-to-fine rule compilation.

This is an OFFLINE compiler stage. It mines body_relation -> head_relation
transitions from train/train+valid, computes the same statistical evidence used
by Rule Memory V2, but deliberately performs only light candidate filtering.
The resulting JSON is consumed by build_llm_rule_reliability.py.
"""
from __future__ import print_function

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from build_tem_rule_memory_v2 import (
    EPS,
    _positive_pmi,
    add_inverse,
    load_llm_relation_memory,
    read_quadruples,
    read_stat,
)
from tem_utils import load_index


def build_augmented_relation_names(dataset_dir, num_rels):
    _, id2rel = load_index(os.path.join(dataset_dir, "relation2id.txt"))
    names = {}
    for rid in range(num_rels):
        name = id2rel.get(rid, "relation_{}".format(rid))
        names[rid] = name
        names[rid + num_rels] = "inverse of {}".format(name)
    return names


def mine_candidates(quads_aug,
                    num_rels_total,
                    max_interval=None,
                    min_support=2,
                    llm_sem=None,
                    short_window=720.0,
                    short_decay=0.10,
                    time_scale=24.0,
                    pmi_smooth=1.0,
                    candidate_conf_threshold=0.0,
                    candidate_pmi_threshold=0.0,
                    lambda_conf=1.0,
                    lambda_pmi=0.2,
                    lambda_short=0.5,
                    lambda_llm=0.15):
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
                    trans_short_weight[key] += math.exp(
                        -float(short_decay) * (dt / float(time_scale))
                    )

    llm_sem = llm_sem or {}
    candidates = []
    for rb, rh in sorted(trans_count.keys()):
        c = float(trans_count[(rb, rh)])
        if c < float(min_support):
            continue

        denom = float(rel_event_count.get(rb, 0.0)) + EPS
        conf = c / denom
        if conf < float(candidate_conf_threshold):
            continue

        pmi = _positive_pmi(
            c,
            rb_out_count.get(rb, 0.0),
            rh_in_count.get(rh, 0.0),
            total_trans,
            num_rels_total,
            pmi_smooth,
        )
        if pmi < float(candidate_pmi_threshold):
            continue

        short_conf = float(trans_short_weight.get((rb, rh), 0.0)) / denom
        short_ratio = float(trans_short_count.get((rb, rh), 0.0)) / (c + EPS)
        sem = float(llm_sem.get((rb, rh), 0.0))
        base_score = (
            float(lambda_conf) * conf
            + float(lambda_pmi) * pmi
            + float(lambda_short) * short_conf
            + float(lambda_llm) * sem
        )
        candidates.append({
            "body_relation": int(rb),
            "head_relation": int(rh),
            "count": c,
            "confidence": conf,
            "pmi_pos": pmi,
            "short_conf": short_conf,
            "short_ratio": short_ratio,
            "llm_sem": sem,
            "base_v2_weight": float(base_score),
        })

    return candidates, {
        "candidate_edges": int(len(candidates)),
        "total_transitions": float(total_trans),
        "num_body_relations": int(len(set(x["body_relation"] for x in candidates))),
        "num_head_relations": int(len(set(x["head_relation"] for x in candidates))),
    }


def main():
    ap = argparse.ArgumentParser(description="Build MERIT rule candidate pool for offline C2F evaluation")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--output", default=None)
    ap.add_argument("--llm-relation-memory", default=None)
    ap.add_argument("--rule-source", default="train_valid", choices=["train", "train_valid"])
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--candidate-conf-threshold", type=float, default=0.0)
    ap.add_argument("--candidate-pmi-threshold", type=float, default=0.0)
    ap.add_argument("--pmi-smooth", type=float, default=1.0)
    ap.add_argument("--rule-max-interval", type=float, default=4320.0)
    ap.add_argument("--short-window", type=float, default=720.0)
    ap.add_argument("--short-decay", type=float, default=0.10)
    ap.add_argument("--time-scale", type=float, default=24.0)
    ap.add_argument("--lambda-conf", type=float, default=1.0)
    ap.add_argument("--lambda-pmi", type=float, default=0.2)
    ap.add_argument("--lambda-short", type=float, default=0.5)
    ap.add_argument("--lambda-llm", type=float, default=0.15)
    args = ap.parse_args()

    ddir = os.path.join(args.data_dir, args.dataset)
    output = args.output or os.path.join(ddir, "rule_reliability_v2", "rule_candidates.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)

    num_ents, num_rels = read_stat(ddir)
    train = read_quadruples(os.path.join(ddir, "train.txt"))
    valid = read_quadruples(os.path.join(ddir, "valid.txt"))
    if args.rule_source == "train_valid":
        rule_quads = np.concatenate([train, valid], axis=0)
    else:
        rule_quads = train
    rule_aug = add_inverse(rule_quads, num_rels)

    sem = load_llm_relation_memory(args.llm_relation_memory, num_rels, sem_threshold=0.0)
    candidates, summary = mine_candidates(
        rule_aug,
        num_rels_total=num_rels * 2,
        max_interval=args.rule_max_interval,
        min_support=args.min_support,
        llm_sem=sem,
        short_window=args.short_window,
        short_decay=args.short_decay,
        time_scale=args.time_scale,
        pmi_smooth=args.pmi_smooth,
        candidate_conf_threshold=args.candidate_conf_threshold,
        candidate_pmi_threshold=args.candidate_pmi_threshold,
        lambda_conf=args.lambda_conf,
        lambda_pmi=args.lambda_pmi,
        lambda_short=args.lambda_short,
        lambda_llm=args.lambda_llm,
    )

    names = build_augmented_relation_names(ddir, num_rels)
    for item in candidates:
        item["body_relation_name"] = names.get(item["body_relation"], str(item["body_relation"]))
        item["head_relation_name"] = names.get(item["head_relation"], str(item["head_relation"]))

    obj = {
        "dataset": args.dataset,
        "num_entities": num_ents,
        "num_relations": num_rels,
        "num_relations_total": num_rels * 2,
        "description": "Candidate body->head transition rules before LLM coarse filtering.",
        "config": vars(args),
        "summary": summary,
        "candidates": candidates,
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print("Saved candidate rule pool to", output)
    print("Summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
