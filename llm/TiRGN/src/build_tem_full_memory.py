# -*- coding: utf-8 -*-
"""Build full TEM-LLM memory artifacts for TiRGN.

Generated artifacts under --output-dir:
  - tail_tem_{t}.npz: entity prediction memory rows
  - rel_tem_{t}.npz: relation prediction memory rows
  - operation_log.jsonl: ADD / UPDATE / DELETE / EXPIRE trace
  - final_memory_state.jsonl: explicit M_t records after all timestamps
  - meta_full.json: build configuration and summary

This script preserves the previously validated TEM-light behavior while adding:
  1) editable memory state M_t with operation logs;
  2) relation TEM memory for relation prediction;
  3) deterministic policy execution controlled by optional LLM policy JSON;
  4) confidence-weighted memory scores.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, Tuple, List

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from tem_utils import (
    add_inverse_quadruples,
    ensure_dir,
    expand_relation_memory_with_inverse,
    load_json,
    load_quadruples,
    load_stat,
)
from tem_editable_memory import TemporalEditableMemory, load_relation_policy


def append_tail(rows, cols, data, s, r, o, total_rels, source_to_targets, self_weight, llm_weight):
    if self_weight != 0:
        rows.append(int(s) * int(total_rels) + int(r))
        cols.append(int(o))
        data.append(float(self_weight))
    if llm_weight != 0 and source_to_targets:
        for target_r, prior_w in source_to_targets.get(int(r), []):
            rows.append(int(s) * int(total_rels) + int(target_r))
            cols.append(int(o))
            data.append(float(llm_weight) * float(prior_w))


def append_rel(rows, cols, data, s, r, o, num_entities, source_to_targets, self_weight, llm_weight):
    row = int(s) * int(num_entities) + int(o)
    if self_weight != 0:
        rows.append(row)
        cols.append(int(r))
        data.append(float(self_weight))
    if llm_weight != 0 and source_to_targets:
        for target_r, prior_w in source_to_targets.get(int(r), []):
            rows.append(row)
            cols.append(int(target_r))
            data.append(float(llm_weight) * float(prior_w))


def build_matrices_from_state(memory: TemporalEditableMemory,
                              recent_events: Iterable[Tuple[int, int, int, int]],
                              current_time: int,
                              num_entities: int,
                              total_rels: int,
                              source_to_targets: Dict[int, List[Tuple[int, float]]],
                              args):
    tail_rows, tail_cols, tail_data = [], [], []
    rel_rows, rel_cols, rel_data = [], [], []

    # Long-term editable memory state.  Confidence is attached to each fact.
    if args.lambda_state != 0 or args.lambda_state_llm != 0:
        for rec in memory.active_records():
            conf = float(rec.confidence)
            if conf <= 0:
                continue
            age = max(float(current_time - int(rec.last_seen_time)), 0.0) / float(args.time_scale)
            state_decay = math.exp(-float(args.state_decay) * age)
            w_self = float(args.lambda_state) * conf * state_decay
            w_llm = float(args.lambda_state_llm) * conf * state_decay
            if args.build_tail:
                append_tail(tail_rows, tail_cols, tail_data, rec.subject, rec.relation, rec.object,
                            total_rels, source_to_targets, w_self, w_llm)
            if args.build_rel:
                append_rel(rel_rows, rel_cols, rel_data, rec.subject, rec.relation, rec.object,
                           num_entities, source_to_targets, w_self, w_llm)

    # Short-term recent evidence, same as TEM-light but now added on top of M_t.
    if args.lambda_short != 0 or args.lambda_short_llm != 0:
        for s, r, o, t in recent_events:
            delta = max(float(current_time - int(t)), 0.0) / float(args.time_scale)
            w = math.exp(-float(args.decay) * delta)
            if args.build_tail:
                append_tail(tail_rows, tail_cols, tail_data, s, r, o, total_rels, source_to_targets,
                            args.lambda_short * w, args.lambda_short_llm * w)
            if args.build_rel:
                append_rel(rel_rows, rel_cols, rel_data, s, r, o, num_entities, source_to_targets,
                           args.lambda_short * w, args.lambda_short_llm * w)

    tail_shape = (int(num_entities) * int(total_rels), int(num_entities))
    rel_shape = (int(num_entities) * int(num_entities), int(total_rels))

    tail_mat = None
    rel_mat = None
    if args.build_tail:
        if tail_rows:
            tail_mat = sp.csr_matrix(
                (np.asarray(tail_data, dtype=np.float32),
                 (np.asarray(tail_rows, dtype=np.int64), np.asarray(tail_cols, dtype=np.int64))),
                shape=tail_shape, dtype=np.float32,
            )
            tail_mat.sum_duplicates()
        else:
            tail_mat = sp.csr_matrix(tail_shape, dtype=np.float32)
    if args.build_rel:
        if rel_rows:
            rel_mat = sp.csr_matrix(
                (np.asarray(rel_data, dtype=np.float32),
                 (np.asarray(rel_rows, dtype=np.int64), np.asarray(rel_cols, dtype=np.int64))),
                shape=rel_shape, dtype=np.float32,
            )
            rel_mat.sum_duplicates()
        else:
            rel_mat = sp.csr_matrix(rel_shape, dtype=np.float32)
    return tail_mat, rel_mat


def main():
    parser = argparse.ArgumentParser(description="Build full TEM-LLM editable memory + sparse matrices")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--llm-relation-memory", default=None,
                        help="llm_relation_memory.json generated by build_llm_relation_memory.py")
    parser.add_argument("--operation-policy", default=None,
                        help="llm_operation_policy.json generated by build_llm_operation_policy.py")
    parser.add_argument("--disable-llm-rel", action="store_true", default=False)

    parser.add_argument("--lambda-state", type=float, default=1.0,
                        help="weight for explicit editable memory M_t")
    parser.add_argument("--lambda-state-llm", type=float, default=0.8,
                        help="weight for LLM-related relation expansion from M_t")
    parser.add_argument("--lambda-short", type=float, default=1.0)
    parser.add_argument("--lambda-short-llm", type=float, default=0.8)
    parser.add_argument("--short-window", type=int, default=7)
    parser.add_argument("--decay", type=float, default=0.1,
                        help="short-term temporal decay")
    parser.add_argument("--state-decay", type=float, default=0.02,
                        help="slow decay for long-term memory confidence by age")
    parser.add_argument("--time-scale", type=float, default=24.0)
    parser.add_argument("--default-expire-after", type=int, default=90,
                        help="default EXPIRE threshold in raw timestamp units")
    parser.add_argument("--enable-delete", action="store_true", default=False,
                        help="enable deterministic DELETE for relation-policy conflicts")

    parser.add_argument("--build-tail", action="store_true", default=False)
    parser.add_argument("--build-rel", action="store_true", default=False)
    parser.add_argument("--max-times", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--save-memory-snapshots", action="store_true", default=False,
                        help="save memory_snapshot_{t}.jsonl; can be large")
    parser.add_argument("--snapshot-stride", type=int, default=24,
                        help="save snapshots every N timestamps if --save-memory-snapshots")
    args = parser.parse_args()

    # If neither flag is specified, build both.
    if not args.build_tail and not args.build_rel:
        args.build_tail = True
        args.build_rel = True

    dataset_dir = os.path.join(args.data_dir, args.dataset)
    output_dir = args.output_dir or os.path.join(dataset_dir, "tem_full")
    ensure_dir(output_dir)

    num_entities, num_rels = load_stat(os.path.join(dataset_dir, "stat.txt"))
    total_rels = int(num_rels) * 2
    quads, all_times = load_quadruples(dataset_dir, "train.txt", "valid.txt", "test.txt")
    all_times = [int(t) for t in all_times]
    if args.max_times is not None:
        all_times = all_times[:int(args.max_times)]

    by_time = defaultdict(list)
    for q in quads:
        by_time[int(q[3])].append([int(q[0]), int(q[1]), int(q[2]), int(q[3])])
    sorted_fact_times = sorted(by_time.keys())

    source_to_targets = {}
    relation_memory_path = args.llm_relation_memory
    if relation_memory_path is None:
        relation_memory_path = os.path.join(dataset_dir, "tem_history", "llm_relation_memory.json")
    if not args.disable_llm_rel and os.path.exists(relation_memory_path):
        relation_memory = load_json(relation_memory_path)
        _target_to_related, source_to_targets = expand_relation_memory_with_inverse(relation_memory, num_rels)
        print("Loaded LLM relation memory from {}".format(relation_memory_path))
    else:
        print("[TEM-LLM] Build without LLM relation prior.")

    relation_policy = load_relation_policy(args.operation_policy)
    if relation_policy:
        print("Loaded operation policy from {}".format(args.operation_policy))

    memory = TemporalEditableMemory(
        default_expire_after=int(args.default_expire_after),
        relation_policy=relation_policy,
        enable_delete=bool(args.enable_delete),
    )
    recent_events = deque()
    added_times = set()
    op_log_path = os.path.join(output_dir, "operation_log.jsonl")
    if args.overwrite and os.path.exists(op_log_path):
        os.remove(op_log_path)
    op_written = 0

    meta = {
        "dataset": args.dataset,
        "num_entities": int(num_entities),
        "num_relations": int(num_rels),
        "total_relations_with_inverse": int(total_rels),
        "tail_shape": [int(num_entities) * int(total_rels), int(num_entities)],
        "rel_shape": [int(num_entities) * int(num_entities), int(total_rels)],
        "output_dir": output_dir,
        "llm_relation_memory": relation_memory_path,
        "operation_policy": args.operation_policy,
        "lambda_state": args.lambda_state,
        "lambda_state_llm": args.lambda_state_llm,
        "lambda_short": args.lambda_short,
        "lambda_short_llm": args.lambda_short_llm,
        "short_window": args.short_window,
        "decay": args.decay,
        "state_decay": args.state_decay,
        "default_expire_after": args.default_expire_after,
        "enable_delete": args.enable_delete,
        "build_tail": args.build_tail,
        "build_rel": args.build_rel,
    }
    with open(os.path.join(output_dir, "meta_full.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    pbar = tqdm(all_times, desc="Build full TEM-LLM memory")
    for current_time in pbar:
        current_time = int(current_time)

        # Add all observed facts strictly before current_time, matching TiRGN history.
        for t in sorted_fact_times:
            if t >= current_time:
                break
            if t in added_times:
                continue
            original_events = np.asarray(by_time[t], dtype=np.int64)
            if len(original_events) == 0:
                added_times.add(t)
                continue
            events = add_inverse_quadruples(original_events, num_rels)
            memory.apply_events_until(events, current_time=t, expire=False)
            for ev in events:
                recent_events.append(tuple(int(x) for x in ev))
            added_times.add(t)

        memory.expire_stale(current_time)
        op_written = memory.export_operations_jsonl(op_log_path, start_index=op_written)

        max_age = float(args.short_window) * float(args.time_scale)
        while recent_events and float(current_time - int(recent_events[0][3])) > max_age:
            recent_events.popleft()

        tail_mat, rel_mat = build_matrices_from_state(
            memory, recent_events, current_time,
            num_entities, total_rels, source_to_targets, args,
        )

        postfix = {"time": current_time, "active": memory.state_summary()["records_active"]}
        if args.build_tail:
            tail_out = os.path.join(output_dir, "tail_tem_{}.npz".format(current_time))
            if args.overwrite or not os.path.exists(tail_out):
                sp.save_npz(tail_out, tail_mat)
            postfix["tail_nnz"] = int(tail_mat.nnz)
        if args.build_rel:
            rel_out = os.path.join(output_dir, "rel_tem_{}.npz".format(current_time))
            if args.overwrite or not os.path.exists(rel_out):
                sp.save_npz(rel_out, rel_mat)
            postfix["rel_nnz"] = int(rel_mat.nnz)

        if args.save_memory_snapshots:
            # Save only selected snapshots to avoid huge disk usage.
            if len(added_times) % max(1, int(args.snapshot_stride)) == 0:
                snap_path = os.path.join(output_dir, "memory_snapshot_{}.jsonl".format(current_time))
                memory.export_state_jsonl(snap_path, active_only=True)

        pbar.set_postfix(postfix)

    final_state_path = os.path.join(output_dir, "final_memory_state.jsonl")
    memory.export_state_jsonl(final_state_path, active_only=False)
    summary = memory.state_summary()
    summary_path = os.path.join(output_dir, "memory_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Full TEM-LLM memory saved to {}".format(output_dir))
    print("Operation log:", op_log_path)
    print("Final state:", final_state_path)
    print("Summary:", summary)


if __name__ == "__main__":
    main()
