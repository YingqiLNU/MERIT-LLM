# -*- coding: utf-8 -*-
"""Utility functions for the minimal TEM-LLM extension on TiRGN.

This module intentionally has no dependency on LLM SDKs. It only contains
file parsing, sparse-memory helpers, and relation-memory normalization logic.
"""

from __future__ import print_function

import json
import os
import re
from collections import defaultdict

import numpy as np


def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path)


def load_index(input_path):
    """Load a name-to-id mapping file such as entity2id.txt or relation2id.txt.

    The expected format is one item per line:
        name<TAB>id
    """
    name2id, id2name = {}, {}
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if '\t' in line:
                name, idx = line.rsplit('\t', 1)
            else:
                name, idx = line.rsplit(None, 1)
            idx = int(idx)
            name2id[name] = idx
            id2name[idx] = name
    return name2id, id2name


def load_stat(stat_path):
    with open(stat_path, 'r', encoding='utf-8') as f:
        parts = f.readline().strip().split()
    if len(parts) < 2:
        raise ValueError('Invalid stat file: {}'.format(stat_path))
    return int(parts[0]), int(parts[1])


def load_quadruples(data_dir, *filenames):
    """Load quadruples from train/valid/test files.

    Return ndarray with columns [subject, relation, object, timestamp].
    The optional fifth column in TiRGN datasets is ignored.
    """
    quads = []
    times = set()
    for filename in filenames:
        path = os.path.join(data_dir, filename)
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                s, r, o, t = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                quads.append([s, r, o, t])
                times.add(t)
    quads = np.asarray(quads, dtype=np.int64)
    times = np.asarray(sorted(times), dtype=np.int64)
    return quads, times


def add_inverse_quadruples(quads, num_rels):
    """Add inverse quadruples by mapping r to r + num_rels."""
    inv = quads[:, [2, 1, 0, 3]].copy()
    inv[:, 1] = inv[:, 1] + num_rels
    return np.concatenate([quads, inv], axis=0)


def normalize_text(text):
    text = text.lower().replace('_', ' ')
    text = re.sub(r'[^a-z0-9 ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def lexical_relation_similarity(a, b):
    """A small fallback similarity for offline relation-prior construction."""
    ta = set(normalize_text(a).split())
    tb = set(normalize_text(b).split())
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    jaccard = float(inter) / float(union) if union else 0.0

    # Weak domain priors for common ICEWS relation words.
    cue_groups = [
        {'consult', 'negotiate', 'negotiation', 'meet', 'visit', 'telephone', 'mediate'},
        {'aid', 'humanitarian', 'economic', 'material', 'military', 'provide', 'appeal', 'demand'},
        {'accuse', 'criticize', 'denounce', 'complain', 'pessimistic'},
        {'fight', 'force', 'military', 'attack', 'violence', 'assault', 'bombing'},
        {'cooperate', 'cooperation', 'diplomatic', 'economic', 'material', 'militarily'},
        {'sanction', 'embargo', 'boycott', 'restriction', 'blockade'},
    ]
    cue_bonus = 0.0
    for group in cue_groups:
        if ta & group and tb & group:
            cue_bonus += 0.15
    return jaccard + cue_bonus


def build_offline_relation_memory(id2rel, top_k=10):
    """Build relation memory without an LLM, used as a safe fallback.

    This is not intended to replace LLM guidance in the final paper; it is only
    useful when debugging the TEM pipeline without API calls.
    """
    memory = {}
    rel_ids = sorted(id2rel.keys())
    for rid in rel_ids:
        scored = []
        for cid in rel_ids:
            if cid == rid:
                continue
            score = lexical_relation_similarity(id2rel[rid], id2rel[cid])
            if score > 0:
                scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = scored[:top_k]
        if not chosen:
            # Last fallback: use neighboring relation ids to keep the pipeline runnable.
            chosen = [(1.0 / float(i + 1), cid) for i, cid in enumerate(rel_ids[:top_k]) if cid != rid]
        related = []
        for rank, (score, cid) in enumerate(chosen):
            related.append({
                'id': int(cid),
                'name': id2rel[cid],
                'weight': float(max(score, 1.0 / float(rank + 1)))
            })
        memory[str(rid)] = {
            'relation': id2rel[rid],
            'related_relations': related
        }
    return memory


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_llm_relation_memory(raw_memory, rel2id, id2rel, top_k=10):
    """Normalize multiple possible LLM output schemas into the canonical schema."""
    normalized = {}
    for rid in sorted(id2rel.keys()):
        item = raw_memory.get(str(rid), raw_memory.get(rid, {}))
        related_raw = item.get('related_relations', item.get('relations', item.get('items', [])))
        related = []
        seen = set()
        for rank, rr in enumerate(related_raw):
            if isinstance(rr, dict):
                cand_id = rr.get('id', rr.get('relation_id', None))
                cand_name = rr.get('name', rr.get('relation', None))
                weight = rr.get('weight', None)
            else:
                cand_id = None
                cand_name = str(rr)
                weight = None
            if cand_id is None and cand_name is not None:
                cand_id = rel2id.get(cand_name)
            if cand_id is None:
                continue
            cand_id = int(cand_id)
            if cand_id == rid or cand_id not in id2rel or cand_id in seen:
                continue
            seen.add(cand_id)
            if weight is None:
                weight = 1.0 / float(rank + 1)
            related.append({'id': cand_id, 'name': id2rel[cand_id], 'weight': float(weight)})
            if len(related) >= top_k:
                break
        normalized[str(rid)] = {'relation': id2rel[rid], 'related_relations': related}
    return normalized


def expand_relation_memory_with_inverse(memory, num_rels):
    """Create relation-prior mapping for original and inverse relations.

    If r' supports r, then inverse(r') supports inverse(r).
    Return target_to_related and source_to_targets:
      target_to_related[target_r] = [(source_r, weight), ...]
      source_to_targets[source_r] = [(target_r, weight), ...]
    """
    target_to_related = defaultdict(list)
    source_to_targets = defaultdict(list)

    for target_str, item in memory.items():
        target = int(target_str)
        if target < 0 or target >= num_rels:
            continue
        for rr in item.get('related_relations', []):
            source = int(rr['id'])
            weight = float(rr.get('weight', 1.0))
            if source < 0 or source >= num_rels:
                continue
            target_to_related[target].append((source, weight))
            source_to_targets[source].append((target, weight))

            inv_target = target + num_rels
            inv_source = source + num_rels
            target_to_related[inv_target].append((inv_source, weight))
            source_to_targets[inv_source].append((inv_target, weight))

    return dict(target_to_related), dict(source_to_targets)
