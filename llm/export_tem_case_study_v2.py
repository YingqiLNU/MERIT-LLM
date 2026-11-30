# -*- coding: utf-8 -*-
"""Export an interpretable TEM-LLM case study.

Compared with export_memory_case_study.py, this version can automatically find
queries whose gold answer is supported by the memory row, which is useful for a
paper case study.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np
import scipy.sparse as sp

from tem_utils import load_index, load_quadruples, load_stat


def split_by_time_np(quads: np.ndarray):
    times = sorted(set(int(x) for x in quads[:, 3]))
    return [quads[quads[:, 3] == t] for t in times], times


def topk_sparse_row(row, k: int) -> List[Tuple[int, float]]:
    row = row.tocsr()
    if row.nnz == 0:
        return []
    cols = row.indices
    vals = row.data
    order = np.argsort(-vals)[:k]
    return [(int(cols[i]), float(vals[i])) for i in order]


def sparse_value(row, col: int) -> float:
    row = row.tocsr()
    start, end = row.indptr[0], row.indptr[1]
    cols = row.indices[start:end]
    vals = row.data[start:end]
    idx = np.where(cols == int(col))[0]
    if len(idx) == 0:
        return 0.0
    return float(vals[idx[0]])


def load_operation_index(path: Path, max_lines: Optional[int] = None):
    idx: Dict[Tuple[int, int, int], List[dict]] = {}
    if not path.exists():
        return idx
    with path.open('r', encoding='utf-8') as f:
        for n, line in enumerate(f):
            if max_lines is not None and n >= max_lines:
                break
            try:
                op = json.loads(line)
            except Exception:
                continue
            key = (int(op.get('subject', -1)), int(op.get('relation', -1)), int(op.get('object', -1)))
            idx.setdefault(key, []).append(op)
    return idx


def find_supported_query(test_list, times, memory_dir: Path, num_rels: int, num_entities: int,
                         top_k: int, max_queries: int = 5000):
    seen = 0
    for snap_i, snap in enumerate(test_list):
        time_key = int(times[snap_i])
        tail_path = memory_dir / 'tail_tem_{}.npz'.format(time_key)
        rel_path = memory_dir / 'rel_tem_{}.npz'.format(time_key)
        if not tail_path.exists():
            continue
        tail_mat = sp.load_npz(str(tail_path))
        rel_mat = sp.load_npz(str(rel_path)) if rel_path.exists() else None
        for row_i, q in enumerate(snap):
            seen += 1
            if seen > max_queries:
                return None
            s, r, o, t = [int(x) for x in q[:4]]
            tail_row_idx = s * (2 * num_rels) + r
            top_tail = [x for x, _ in topk_sparse_row(tail_mat[tail_row_idx], top_k)]
            gold_tail_score = sparse_value(tail_mat[tail_row_idx], o)
            if o in top_tail or gold_tail_score > 0:
                return snap_i, row_i, q
            if rel_mat is not None:
                rel_row_idx = s * num_entities + o
                top_rel = [x for x, _ in topk_sparse_row(rel_mat[rel_row_idx], top_k)]
                if r in top_rel or sparse_value(rel_mat[rel_row_idx], r) > 0:
                    return snap_i, row_i, q
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description='Export TEM-LLM memory-grounded case study')
    parser.add_argument('--dataset', default='ICEWS14')
    parser.add_argument('--data-dir', default='../data')
    parser.add_argument('--memory-dir', default=None)
    parser.add_argument('--query-index', type=int, default=0)
    parser.add_argument('--find-supported', action='store_true', default=False)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--output', default='../results/tem_case_study.json')
    parser.add_argument('--max-op-lines', type=int, default=None)
    parser.add_argument('--trace-limit', type=int, default=8)
    args = parser.parse_args()

    dataset_dir = Path(args.data_dir) / args.dataset
    memory_dir = Path(args.memory_dir or (dataset_dir / 'tem_full'))

    num_entities, num_rels = load_stat(str(dataset_dir / 'stat.txt'))
    _ent2id, id2ent = load_index(str(dataset_dir / 'entity2id.txt'))
    _rel2id, id2rel = load_index(str(dataset_dir / 'relation2id.txt'))
    test, _test_times = load_quadruples(str(dataset_dir), 'test.txt')
    test_list, times = split_by_time_np(test)

    if args.find_supported:
        found = find_supported_query(test_list, times, memory_dir, num_rels, num_entities, args.top_k)
        if found is None:
            raise RuntimeError('No memory-supported query found within scan limit.')
        snap_i, row_i, q = found
        flat_index = sum(len(test_list[i]) for i in range(snap_i)) + row_i
    else:
        flat = []
        for snap_i, snap in enumerate(test_list):
            for row_i, q in enumerate(snap):
                flat.append((snap_i, row_i, q))
        if args.query_index < 0 or args.query_index >= len(flat):
            raise IndexError('query-index out of range: {}'.format(args.query_index))
        snap_i, row_i, q = flat[args.query_index]
        flat_index = args.query_index

    s, r, o, t = [int(x) for x in q[:4]]
    time_key = int(times[snap_i])

    tail_mat = sp.load_npz(str(memory_dir / 'tail_tem_{}.npz'.format(time_key)))
    rel_mat = sp.load_npz(str(memory_dir / 'rel_tem_{}.npz'.format(time_key)))

    tail_row_idx = s * (2 * num_rels) + r
    rel_row_idx = s * num_entities + o
    tail_row = tail_mat[tail_row_idx]
    rel_row = rel_mat[rel_row_idx]

    tail_top = topk_sparse_row(tail_row, args.top_k)
    rel_top = topk_sparse_row(rel_row, args.top_k)

    op_idx = load_operation_index(memory_dir / 'operation_log.jsonl', max_lines=args.max_op_lines)

    tail_candidates = []
    for rank, (cand_o, score) in enumerate(tail_top, start=1):
        key_direct = (s, r, cand_o)
        trace = op_idx.get(key_direct, [])[-args.trace_limit:]
        tail_candidates.append({
            'rank': rank,
            'entity_id': cand_o,
            'entity_name': id2ent.get(cand_o, str(cand_o)),
            'memory_score': score,
            'is_gold': cand_o == o,
            'operation_trace': trace,
        })

    rel_candidates = []
    for rank, (cand_r, score) in enumerate(rel_top, start=1):
        base_r = cand_r if cand_r < num_rels else cand_r - num_rels
        key_direct = (s, cand_r, o)
        trace = op_idx.get(key_direct, [])[-args.trace_limit:]
        rel_candidates.append({
            'rank': rank,
            'relation_id': cand_r,
            'relation_name': id2rel.get(base_r, str(cand_r)) + (' [INV]' if cand_r >= num_rels else ''),
            'memory_score': score,
            'is_gold': cand_r == r,
            'operation_trace': trace,
        })

    out = {
        'query': {
            'flat_index': int(flat_index),
            'snapshot_index': int(snap_i),
            'row_index': int(row_i),
            'time': time_key,
            'subject_id': s,
            'subject_name': id2ent.get(s, str(s)),
            'relation_id': r,
            'relation_name': id2rel.get(r, str(r)),
            'gold_object_id': o,
            'gold_object_name': id2ent.get(o, str(o)),
        },
        'gold_memory_support': {
            'tail_gold_score': sparse_value(tail_row, o),
            'relation_gold_score': sparse_value(rel_row, r),
        },
        'tail_memory_topk': tail_candidates,
        'relation_memory_topk': rel_candidates,
        'memory_dir': str(memory_dir),
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print('saved', args.output)
    print(json.dumps(out['query'], ensure_ascii=False, indent=2))
    print('gold support:', out['gold_memory_support'])
    print('top tail memory candidates:')
    for c in tail_candidates[:5]:
        print('  #{rank} {entity_id} {entity_name} score={memory_score:.4f} gold={is_gold}'.format(**c))
    print('top relation memory candidates:')
    for c in rel_candidates[:5]:
        print('  #{rank} {relation_id} {relation_name} score={memory_score:.4f} gold={is_gold}'.format(**c))


if __name__ == '__main__':
    main()
