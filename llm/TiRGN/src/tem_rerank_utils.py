# -*- coding: utf-8 -*-
"""Utility functions for TEM-LLM rule-aware reranking with LANTERN Shift Memory.

MERIT-V2 original:
    base score + rule memory boost

MERIT-LANTERN V1:
    base score + rule memory boost + relation-aware shift memory

The stable temporal memory mechanism is unchanged.
Shift memory is an additional evidence source.
"""

import torch
import torch.nn.functional as F


_ORIGINAL_LOG_SCORE = None


def normalize_memory(raw, eps=1e-12, mode='sum'):
    raw = raw.float()
    raw = torch.clamp(raw, min=0.0)
    mode = str(mode or 'sum').lower()

    if mode == 'max':
        denom = torch.max(raw, dim=1, keepdim=True).values + eps
        return raw / denom
    if mode == 'logsum':
        x = torch.log1p(raw)
        return x / (torch.sum(x, dim=1, keepdim=True) + eps)
    if mode == 'sqrt_sum':
        x = torch.sqrt(raw + eps)
        x = x * (raw > 0).float()
        return x / (torch.sum(x, dim=1, keepdim=True) + eps)

    return raw / (torch.sum(raw, dim=1, keepdim=True) + eps)


def topk_mask(scores, k):
    if k is None or int(k) <= 0:
        return torch.ones_like(scores, dtype=torch.bool)
    k = min(int(k), int(scores.size(1)))
    _, idx = torch.topk(scores, k=k, dim=1)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask


def reciprocal_rank_fusion(mem, mask, rrf_k=60, eps=1e-12):
    rrf_k = max(int(rrf_k), 1)
    masked_mem = mem.masked_fill(~mask, -1.0)
    order = torch.argsort(masked_mem, dim=1, descending=True)
    ranks = torch.zeros_like(mem)
    rank_values = torch.arange(mem.size(1), device=mem.device).float().view(1, -1)
    ranks.scatter_(1, order, rank_values.expand_as(order).float())
    rrf = float(rrf_k) / (float(rrf_k) + ranks + 1.0)
    return rrf * mask.float()


def _adaptive_lambda(original_log_score,
                     mem,
                     mask,
                     base_lambda,
                     min_evidence=0.005,
                     margin_threshold=0.05,
                     gate_alpha=20.0,
                     gate_beta=20.0,
                     gate_floor=0.10):

    if base_lambda <= 0:
        return torch.zeros((mem.size(0), 1), device=mem.device)

    evidence = mem.masked_fill(~mask, 0.0).max(dim=1, keepdim=True).values

    top2 = torch.topk(original_log_score, k=2, dim=1).values
    margin = top2[:, 0:1] - top2[:, 1:2]

    evidence_gate = torch.sigmoid(
        float(gate_alpha) * (evidence - float(min_evidence))
    )

    uncertainty_gate = torch.sigmoid(
        float(gate_beta) * (float(margin_threshold) - margin)
    )

    gate = evidence_gate * uncertainty_gate

    floor = max(0.0, min(float(gate_floor), 1.0))
    gate = floor + (1.0-floor) * gate

    return float(base_lambda) * gate


def _drift_gate(drift,
                threshold=0.3,
                temperature=5.0):
    """
    LANTERN drift gate.

    Low drift:
        suppress shift memory

    High drift:
        activate shift memory
    """
    return torch.sigmoid(
        torch.tensor(
            temperature * (drift - threshold),
            dtype=torch.float32
        )
    )


def apply_logboost_rerank(base_prob,
                           memories,
                           eps=1e-12,
                           base_topk=500,
                           adaptive=False,
                           min_evidence=0.005,
                           margin_threshold=0.05,
                           gate_alpha=20.0,
                           gate_beta=20.0,
                           gate_floor=0.10,
                           rank_fusion=False,
                           rrf_k=60,
                           norm='sum',
                           protect_top1=False,
                           protect_margin=0.20,
                           shift_memory=None,
                           shift_lambda=0.0,
                           shift_candidate_topk=20,
                           drift_gate=None,
                           debug=False):

    """
    Apply MERIT rule memory + optional LANTERN shift memory.

    shift_memory:
        Tensor [batch, num_entities]

    drift_gate:
        Tensor [batch,1]
        values in [0,1]

    """

    original_log_score = torch.log(torch.clamp(base_prob, min=eps))
    log_score = original_log_score.clone()

    union_mask = topk_mask(base_prob, base_topk)

    # LANTERN shift memory expands candidate pool.
    if shift_memory is not None and shift_lambda > 0:
        shift_candidate_mask = topk_mask(
            normalize_memory(
                shift_memory,
                eps=eps,
                mode='sum'
            ),
            shift_candidate_topk
        )
        union_mask |= shift_candidate_mask

    prepared=[]

    if memories:
        for item in memories:

            raw=item.get("raw")
            lam=float(item.get("lam",0.0))

            if raw is None or lam <= 0:
                continue

            if raw.device != base_prob.device:
                raw=raw.to(base_prob.device)

            mem=normalize_memory(
                raw,
                eps=eps,
                mode=norm
            )

            mask=topk_mask(
                mem,
                int(item.get("topk",100))
            )

            union_mask |= mask

            prepared.append(
                (
                    mem,
                    lam,
                    float(item.get("eta",10.0)),
                    mask
                )
            )


    # Original MERIT rule memory
    for mem,lam,eta,mask in prepared:

        local_mask=mask & union_mask

        if rank_fusion:

            boost=reciprocal_rank_fusion(
                mem,
                local_mask,
                rrf_k=rrf_k
            )

        else:

            boost=torch.log1p(
                float(eta)*mem
            )


        if adaptive:

            lam_eff=_adaptive_lambda(
                original_log_score,
                mem,
                local_mask,
                lam,
                min_evidence,
                margin_threshold,
                gate_alpha,
                gate_beta,
                gate_floor
            )

        else:

            lam_eff=float(lam)


        log_score += (
            lam_eff *
            boost *
            local_mask.float()
        )


    # LANTERN shift memory
    if shift_memory is not None and shift_lambda > 0:

        if shift_memory.device != base_prob.device:
            shift_memory=shift_memory.to(base_prob.device)


        shift_mem=normalize_memory(
            shift_memory,
            eps=eps,
            mode='sum'
        )


        shift_boost=torch.log1p(
            shift_mem
        )

        shift_mask = topk_mask(
            shift_mem,
            shift_candidate_topk
        )


        if drift_gate is not None:

            if drift_gate.device != base_prob.device:
                drift_gate=drift_gate.to(base_prob.device)

            shift_factor=drift_gate

        else:

            shift_factor=1.0


        log_score += (
            float(shift_lambda)
            *
            shift_factor
            *
            shift_boost
            *
            shift_mask.float()
        )


    if protect_top1:

        top2=torch.topk(
            original_log_score,
            k=2,
            dim=1
        ).values

        margin=top2[:,0:1]-top2[:,1:2]

        confident=(margin>float(protect_margin)).float()

        log_score=(
            confident*original_log_score
            +
            (1.0-confident)*log_score
        )


    if debug:

        print(
            '[TEM RERANK] '
            'adaptive={} rank_fusion={} shift={} lambda={}'.format(
                adaptive,
                rank_fusion,
                shift_memory is not None,
                shift_lambda
            )
        )


    return F.softmax(log_score, dim=1)
