# -*- coding: utf-8 -*-
"""Editable temporal memory system for TEM-LLM.

This module implements the paper-level memory abstraction:

    M_t = {Fact, Interval, Confidence, Operation Log}

It is intentionally deterministic.  An optional LLM-generated operation policy
can control relation-specific expiry and conflict behavior, but the execution
itself is validated and grounded by the observed temporal facts.

The class is used by build_tem_full_memory.py to maintain an explicit memory
state while generating sparse TEM matrices for TiRGN inference.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple, Any

FactKey = Tuple[int, int, int]  # subject, relation, object


@dataclass
class MemoryRecord:
    subject: int
    relation: int
    object: int
    start_time: int
    end_time: int
    last_seen_time: int
    support: float = 1.0
    confidence: float = 1.0
    active: bool = True
    expired_time: Optional[int] = None
    deleted_time: Optional[int] = None
    update_count: int = 0

    def key(self) -> FactKey:
        return int(self.subject), int(self.relation), int(self.object)

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryOperation:
    op_id: int
    op_type: str  # ADD / UPDATE / DELETE / EXPIRE
    time: int
    subject: int
    relation: int
    object: int
    confidence_before: float
    confidence_after: float
    reason: str
    evidence_time: Optional[int] = None
    source: str = "deterministic"

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


class TemporalEditableMemory(object):
    """Deterministic executor for editable temporal memory.

    Relation-specific policy schema is optional.  A policy item may contain:
        expire_after: int, number of timestamp units before EXPIRE
        exclusive_subject_relation: bool, delete older objects for same (s,r)
        conflict_relations: list[int], delete active conflicting (s,r_conflict,o)
        base_confidence: float
        update_boost: float
    """

    def __init__(self, default_expire_after: int = 30, min_confidence: float = 0.05,
                 relation_policy: Optional[Dict[str, Dict[str, Any]]] = None,
                 enable_delete: bool = False):
        self.state: Dict[FactKey, MemoryRecord] = {}
        self.operations: List[MemoryOperation] = []
        self.default_expire_after = int(default_expire_after)
        self.min_confidence = float(min_confidence)
        self.relation_policy = relation_policy or {}
        self.enable_delete = bool(enable_delete)
        self._next_op_id = 0

    def _policy(self, relation: int) -> Dict[str, Any]:
        return self.relation_policy.get(str(int(relation)), {})

    def _expire_after(self, relation: int) -> int:
        p = self._policy(relation)
        try:
            return int(p.get("expire_after", self.default_expire_after))
        except Exception:
            return self.default_expire_after

    def _base_confidence(self, relation: int) -> float:
        p = self._policy(relation)
        try:
            return float(p.get("base_confidence", 1.0))
        except Exception:
            return 1.0

    def _update_boost(self, relation: int) -> float:
        p = self._policy(relation)
        try:
            return float(p.get("update_boost", 1.0))
        except Exception:
            return 1.0

    def _append_op(self, op_type: str, time: int, key: FactKey,
                   confidence_before: float, confidence_after: float,
                   reason: str, evidence_time: Optional[int] = None,
                   source: str = "deterministic") -> MemoryOperation:
        op = MemoryOperation(
            op_id=self._next_op_id,
            op_type=str(op_type),
            time=int(time),
            subject=int(key[0]),
            relation=int(key[1]),
            object=int(key[2]),
            confidence_before=float(confidence_before),
            confidence_after=float(confidence_after),
            reason=str(reason),
            evidence_time=None if evidence_time is None else int(evidence_time),
            source=source,
        )
        self._next_op_id += 1
        self.operations.append(op)
        return op

    def _confidence_from_support(self, support: float, relation: int) -> float:
        base = self._base_confidence(relation)
        # Saturating confidence; more repeated evidence increases confidence but
        # remains bounded.  Multiplying by base_confidence lets the LLM policy
        # encode relation-level reliability without stochastic execution.
        return max(self.min_confidence, min(1.0, base * (1.0 - math.exp(-0.5 * float(support)))))

    def apply_event(self, event: Iterable[int], current_time: Optional[int] = None,
                    source: str = "observed_fact") -> List[MemoryOperation]:
        """Apply an observed quadruple (s,r,o,t) as ADD/UPDATE and conflicts."""
        s, r, o, t = [int(x) for x in event]
        if current_time is None:
            current_time = t
        current_time = int(current_time)
        key = (s, r, o)
        emitted: List[MemoryOperation] = []

        # Optional deterministic conflict resolution before adding/updating.
        if self.enable_delete:
            emitted.extend(self._delete_conflicts_for_event(s, r, o, current_time))

        record = self.state.get(key)
        if record is None or not record.active:
            conf_after = self._confidence_from_support(1.0, r)
            self.state[key] = MemoryRecord(
                subject=s, relation=r, object=o,
                start_time=int(t), end_time=int(t), last_seen_time=int(t),
                support=1.0, confidence=conf_after, active=True,
                expired_time=None, deleted_time=None, update_count=0,
            )
            emitted.append(self._append_op(
                "ADD", current_time, key, 0.0, conf_after,
                reason="new observed temporal fact", evidence_time=t, source=source,
            ))
        else:
            conf_before = float(record.confidence)
            record.end_time = max(int(record.end_time), int(t))
            record.last_seen_time = int(t)
            record.support += self._update_boost(r)
            record.update_count += 1
            record.confidence = self._confidence_from_support(record.support, r)
            record.active = True
            record.expired_time = None
            emitted.append(self._append_op(
                "UPDATE", current_time, key, conf_before, record.confidence,
                reason="re-observed temporal fact; extend interval and support", evidence_time=t, source=source,
            ))
        return emitted

    def _delete_conflicts_for_event(self, s: int, r: int, o: int, current_time: int) -> List[MemoryOperation]:
        emitted: List[MemoryOperation] = []
        policy = self._policy(r)

        # If a relation is exclusive by subject+relation, a new object deletes
        # older active objects for the same (s,r).  Off by default because many
        # ICEWS relations are many-to-many.
        if bool(policy.get("exclusive_subject_relation", False)):
            for key, rec in list(self.state.items()):
                if rec.active and key[0] == s and key[1] == r and key[2] != o:
                    emitted.append(self.delete(key, current_time, reason="exclusive subject-relation conflict"))

        # For explicitly declared conflict relations, delete same (s,o) conflict.
        conflict_relations = policy.get("conflict_relations", []) or []
        conflict_set = set(int(x) for x in conflict_relations if str(x).strip() != "")
        if conflict_set:
            for key, rec in list(self.state.items()):
                if rec.active and key[0] == s and key[2] == o and key[1] in conflict_set:
                    emitted.append(self.delete(key, current_time, reason="LLM-policy conflict relation"))
        return [op for op in emitted if op is not None]

    def delete(self, key: FactKey, current_time: int, reason: str = "delete") -> Optional[MemoryOperation]:
        rec = self.state.get(tuple(key))
        if rec is None or not rec.active:
            return None
        before = float(rec.confidence)
        rec.active = False
        rec.deleted_time = int(current_time)
        rec.confidence = 0.0
        return self._append_op("DELETE", current_time, tuple(key), before, 0.0, reason=reason)

    def expire_stale(self, current_time: int) -> List[MemoryOperation]:
        """Expire records whose last_seen_time is too old."""
        current_time = int(current_time)
        emitted: List[MemoryOperation] = []
        for key, rec in list(self.state.items()):
            if not rec.active:
                continue
            expire_after = self._expire_after(rec.relation)
            if expire_after <= 0:
                continue
            if current_time - int(rec.last_seen_time) > expire_after:
                before = float(rec.confidence)
                rec.active = False
                rec.expired_time = current_time
                rec.confidence = max(0.0, before * 0.1)
                emitted.append(self._append_op(
                    "EXPIRE", current_time, key, before, rec.confidence,
                    reason="not observed within expire_after={}".format(expire_after),
                ))
        return emitted

    def apply_events_until(self, events: Iterable[Iterable[int]], current_time: int,
                           expire: bool = True) -> List[MemoryOperation]:
        emitted: List[MemoryOperation] = []
        for event in events:
            emitted.extend(self.apply_event(event, current_time=current_time))
        if expire:
            emitted.extend(self.expire_stale(current_time))
        return emitted

    def active_records(self) -> Iterable[MemoryRecord]:
        for rec in self.state.values():
            if rec.active:
                yield rec

    def all_records(self) -> Iterable[MemoryRecord]:
        return self.state.values()

    def export_state_jsonl(self, path: str, active_only: bool = False) -> None:
        records = self.active_records() if active_only else self.all_records()
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_json(), ensure_ascii=False) + "\n")

    def export_operations_jsonl(self, path: str, start_index: int = 0) -> int:
        with open(path, "a", encoding="utf-8") as f:
            for op in self.operations[start_index:]:
                f.write(json.dumps(op.to_json(), ensure_ascii=False) + "\n")
        return len(self.operations)

    def state_summary(self) -> Dict[str, Any]:
        total = len(self.state)
        active = sum(1 for r in self.state.values() if r.active)
        expired = sum(1 for r in self.state.values() if r.expired_time is not None)
        deleted = sum(1 for r in self.state.values() if r.deleted_time is not None)
        ops = {}
        for op in self.operations:
            ops[op.op_type] = ops.get(op.op_type, 0) + 1
        return {
            "records_total": int(total),
            "records_active": int(active),
            "records_expired": int(expired),
            "records_deleted": int(deleted),
            "operation_counts": ops,
        }


def load_relation_policy(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Accept either {rid: policy} or {"policies": {rid: policy}}
    if isinstance(data, dict) and "policies" in data:
        data = data["policies"]
    if not isinstance(data, dict):
        raise ValueError("Invalid relation policy JSON: {}".format(path))
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}
