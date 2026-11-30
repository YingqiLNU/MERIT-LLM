#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline coarse-to-fine rule reliability compiler for MERIT-LLM.

Stage 1 (coarse): DeepSeek judges whether body_relation -> head_relation is a
logically and temporally plausible ICEWS transition. The LLM is used only here,
offline, and produces a binary plausibility gate plus a short rationale.

Stage 2 (fine): retained rules receive a deterministic reliability score from
MERIT's existing quantitative evidence (transition confidence, support, PMI,
recent consistency, and compiled semantic prior). No LLM confidence elicitation
is used in the fine stage.

Output is a reusable weighted rule bank consumed by build_tem_rule_memory_v2.py.
"""
from __future__ import print_function

import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict

import numpy as np


def load_dotenv(path):
    if not path or not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def extract_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("Cannot parse JSON from LLM response: {}".format(text[:500]))


def chat_completion(api_key, base_url, model, messages, temperature=0.0, max_tokens=4096, timeout=120):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(api_key),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    return obj["choices"][0]["message"]["content"]


def build_coarse_prompt(head_id, head_name, candidates):
    system = (
        "You are an expert evaluator of temporal logical transition rules in ICEWS political event streams. "
        "Judge rule plausibility conservatively. Return strict JSON only."
    )
    candidate_payload = []
    for c in candidates:
        candidate_payload.append({
            "body_relation_id": int(c["body_relation"]),
            "body_relation": c["body_relation_name"],
            "support_count": float(c["count"]),
            "transition_confidence": float(c["confidence"]),
            "positive_pmi": float(c["pmi_pos"]),
            "short_ratio": float(c["short_ratio"]),
        })
    user = {
        "task": "Coarse-grained rule plausibility screening.",
        "target_head_relation": {"id": int(head_id), "name": head_name},
        "chronological_constraint": "body relation occurs before the target head relation",
        "candidate_rules": candidate_payload,
        "requirements": [
            "For each body relation, decide whether BODY -> HEAD is logically and semantically plausible as a temporal precursor in realistic political/social events.",
            "Use commonsense event progression and chronological coherence, not frequency alone.",
            "A rule may be plausible without deterministic causality, but it should provide meaningful precursor/support evidence.",
            "Reject spurious associations that are merely statistically frequent but have no convincing transition logic.",
            "Do not invent relation ids.",
            "Return every supplied body_relation_id exactly once.",
        ],
        "output_schema": {
            "judgments": [
                {
                    "body_relation_id": "integer",
                    "plausible": "boolean",
                    "reason": "short explanation, <= 25 words"
                }
            ]
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def robust_unit(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    if np.allclose(arr, arr[0]):
        return np.ones_like(arr) if arr[0] > 0 else np.zeros_like(arr)
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi <= lo + 1e-12:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo + 1e-12:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def add_fine_reliability(entries, weights):
    """Compute per-head robustly normalized fine reliability in [0,1]."""
    by_head = defaultdict(list)
    for idx, e in enumerate(entries):
        by_head[int(e["head_relation"])].append(idx)

    for _, idxs in by_head.items():
        support = robust_unit([math.log1p(float(entries[i]["count"])) for i in idxs])
        conf = robust_unit([float(entries[i]["confidence"]) for i in idxs])
        pmi = robust_unit([float(entries[i]["pmi_pos"]) for i in idxs])
        recent = robust_unit([float(entries[i]["short_ratio"]) for i in idxs])
        semantic = np.clip(np.asarray([float(entries[i]["llm_sem"]) for i in idxs]), 0.0, 1.0)

        for j, i in enumerate(idxs):
            parts = {
                "support": float(support[j]),
                "confidence": float(conf[j]),
                "pmi": float(pmi[j]),
                "recent": float(recent[j]),
                "semantic": float(semantic[j]),
            }
            score = sum(float(weights[k]) * parts[k] for k in weights)
            entries[i]["fine_components"] = parts
            entries[i]["fine_reliability"] = float(max(0.0, min(1.0, score)))
    return entries


def canonical_key(rb, rh, num_rels):
    rb, rh = int(rb), int(rh)
    if rb >= num_rels and rh >= num_rels:
        return rb - num_rels, rh - num_rels
    return rb, rh


def main():
    ap = argparse.ArgumentParser(description="Compile coarse-to-fine rule reliability bank with DeepSeek")
    ap.add_argument("--candidate-file", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--dotenv", default="../.env")
    ap.add_argument("--offline", action="store_true", default=False,
                    help="no API: pass all rules through coarse stage; fine reliability still computed")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--w-support", type=float, default=0.20)
    ap.add_argument("--w-confidence", type=float, default=0.35)
    ap.add_argument("--w-pmi", type=float, default=0.20)
    ap.add_argument("--w-recent", type=float, default=0.10)
    ap.add_argument("--w-semantic", type=float, default=0.15)
    args = ap.parse_args()

    load_dotenv(args.dotenv)
    with open(args.candidate_file, "r", encoding="utf-8") as f:
        obj = json.load(f)
    candidates = obj.get("candidates", [])
    num_rels = int(obj["num_relations"])

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    api_key = args.api_key or os.environ.get(args.api_key_env)
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com"
    use_api = (not args.offline) and bool(api_key)
    if not use_api and not args.offline:
        raise RuntimeError(
            "API key not found. Set {} or use --offline explicitly.".format(args.api_key_env)
        )

    # LLM-DR-like coarse evaluation is run only for canonical (non-inverse) rules;
    # the judgment is mirrored to the paired inverse transition.
    canonical_candidates = {}
    for c in candidates:
        rb, rh = canonical_key(c["body_relation"], c["head_relation"], num_rels)
        key = "{}->{}".format(rb, rh)
        if key not in canonical_candidates:
            cc = dict(c)
            cc["body_relation"] = rb
            cc["head_relation"] = rh
            if int(c["body_relation"]) >= num_rels:
                cc["body_relation_name"] = c["body_relation_name"].replace("inverse of ", "", 1)
            if int(c["head_relation"]) >= num_rels:
                cc["head_relation_name"] = c["head_relation_name"].replace("inverse of ", "", 1)
            canonical_candidates[key] = cc

    judgments = {}
    partial_path = args.output + ".partial"
    if args.resume and os.path.exists(partial_path):
        try:
            with open(partial_path, "r", encoding="utf-8") as f:
                saved = json.load(f).get("canonical_judgments", {})
            # Ignore fallback_missing entries written by the earlier unsafe version.
            for key, value in saved.items():
                if value.get("source") in ("llm", "offline") and isinstance(value.get("plausible"), bool):
                    judgments[key] = value
            print("Resumed {} valid coarse judgments".format(len(judgments)))
        except Exception:
            pass

    by_head = defaultdict(list)
    for key, c in canonical_candidates.items():
        by_head[int(c["head_relation"])].append((key, c))

    def save_partial():
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump({"canonical_judgments": judgments}, f, ensure_ascii=False, indent=2)

    def validate_response(content, batch):
        parsed = extract_json(content)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("judgments"), list):
            raise ValueError("response must contain a judgments list")
        expected = {int(c["body_relation"]) for _, c in batch}
        returned = {}
        for item in parsed["judgments"]:
            try:
                rid = int(item["body_relation_id"])
            except Exception:
                continue
            if rid not in expected:
                continue
            plausible = item.get("plausible")
            if isinstance(plausible, bool):
                pass
            elif isinstance(plausible, str) and plausible.strip().lower() in ("true", "false"):
                plausible = plausible.strip().lower() == "true"
            else:
                raise ValueError("plausible must be a JSON boolean for relation {}".format(rid))
            if rid in returned:
                raise ValueError("duplicate body_relation_id {}".format(rid))
            returned[rid] = {
                "plausible": plausible,
                "reason": str(item.get("reason", ""))[:240],
                "source": "llm",
            }
        missing = expected - set(returned)
        if missing:
            raise ValueError("LLM response omitted candidate ids {}".format(sorted(missing)[:10]))
        return returned

    def judge_batch(rh, head_name, batch, batch_label):
        if not batch:
            return
        if not use_api:
            for key, _ in batch:
                judgments[key] = {
                    "plausible": True,
                    "reason": "offline pass-through (LLM coarse filter disabled)",
                    "source": "offline",
                }
            save_partial()
            return

        messages = build_coarse_prompt(rh, head_name, [c for _, c in batch])
        returned = None
        last_error = None
        malformed = False

        for attempt in range(int(args.max_retries)):
            try:
                content = chat_completion(
                    api_key, base_url, args.model, messages,
                    temperature=0.0, max_tokens=args.max_tokens, timeout=args.timeout,
                )
                returned = validate_response(content, batch)
                break
            except urllib.error.HTTPError as e:
                # Authentication and payment failures are not transient.
                if e.code in (401, 402, 403):
                    raise RuntimeError(
                        "DeepSeek HTTP {}: stop without fallback. Check API key/account balance.".format(e.code)
                    )
                last_error = e
                print("[warning] head {} batch {} attempt {} failed: HTTP {}".format(
                    rh, batch_label, attempt + 1, e.code
                ))
            except (ValueError, KeyError, TypeError) as e:
                last_error = e
                malformed = True
                print("[warning] head {} batch {} attempt {} returned invalid/incomplete JSON: {}".format(
                    rh, batch_label, attempt + 1, e
                ))
                # Large malformed outputs often become valid when split into smaller batches.
                if len(batch) > 1:
                    break
            except Exception as e:
                last_error = e
                print("[warning] head {} batch {} attempt {} failed: {}".format(
                    rh, batch_label, attempt + 1, e
                ))
            time.sleep(max(1.0, float(args.sleep)) * (attempt + 1))

        if returned is None:
            if len(batch) > 1 and malformed:
                mid = len(batch) // 2
                print("[info] splitting malformed batch {} ({} rules) into {} + {}".format(
                    batch_label, len(batch), mid, len(batch) - mid
                ))
                judge_batch(rh, head_name, batch[:mid], str(batch_label) + "a")
                judge_batch(rh, head_name, batch[mid:], str(batch_label) + "b")
                return
            raise RuntimeError(
                "Could not obtain a valid judgment for head {} batch {} after retries: {}. "
                "Completed judgments were saved to {}. Rerun with --resume after fixing the cause.".format(
                    rh, batch_label, last_error, partial_path
                )
            )

        judgments.update({
            key: returned[int(c["body_relation"])]
            for key, c in batch
        })
        save_partial()
        time.sleep(float(args.sleep))

    for rh in sorted(by_head.keys()):
        group = by_head[rh]
        head_name = group[0][1]["head_relation_name"]
        pending = [(k, c) for k, c in group if k not in judgments]
        for start in range(0, len(pending), max(1, int(args.batch_size))):
            batch = pending[start:start + max(1, int(args.batch_size))]
            if batch:
                judge_batch(rh, head_name, batch, start)

    entries = []
    for c in candidates:
        rb, rh = int(c["body_relation"]), int(c["head_relation"])
        crb, crh = canonical_key(rb, rh, num_rels)
        j = judgments.get("{}->{}".format(crb, crh), {
            "plausible": True,
            "reason": "no coarse judgment; conservative pass-through",
            "source": "fallback_missing",
        })
        e = dict(c)
        e["coarse_plausible"] = bool(j["plausible"])
        e["coarse_reason"] = j["reason"]
        e["coarse_source"] = j["source"]
        entries.append(e)

    weights = {
        "support": float(args.w_support),
        "confidence": float(args.w_confidence),
        "pmi": float(args.w_pmi),
        "recent": float(args.w_recent),
        "semantic": float(args.w_semantic),
    }
    s = sum(weights.values())
    if s <= 0:
        raise ValueError("Fine reliability weights must sum to a positive value")
    weights = {k: v / s for k, v in weights.items()}
    entries = add_fine_reliability(entries, weights)

    rules = {}
    plausible_count = 0
    for e in entries:
        key = "{}->{}".format(e["body_relation"], e["head_relation"])
        rules[key] = e
        plausible_count += int(bool(e["coarse_plausible"]))

    out = {
        "dataset": obj.get("dataset"),
        "description": "MERIT offline coarse-to-fine rule reliability bank.",
        "coarse_stage": {
            "model": args.model if use_api else "offline",
            "base_url": base_url if use_api else None,
            "chronological_constraint": "body before head",
            "canonical_judgments": int(len(judgments)),
            "plausible_rules": int(plausible_count),
            "total_rules": int(len(entries)),
        },
        "fine_stage": {
            "normalization": "per-head robust 5-95 percentile",
            "weights": weights,
            "features": ["support", "confidence", "pmi", "recent", "semantic"],
        },
        "rules": rules,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    tsv = os.path.splitext(args.output)[0] + ".tsv"
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("body_relation\thead_relation\tplausible\tfine_reliability\tcount\tconfidence\tpmi_pos\tshort_ratio\tllm_sem\treason\n")
        for e in sorted(entries, key=lambda x: x["fine_reliability"], reverse=True):
            f.write("{}\t{}\t{}\t{:.8f}\t{:.0f}\t{:.8f}\t{:.8f}\t{:.8f}\t{:.8f}\t{}\n".format(
                e["body_relation"], e["head_relation"], int(e["coarse_plausible"]),
                e["fine_reliability"], e["count"], e["confidence"], e["pmi_pos"],
                e["short_ratio"], e["llm_sem"], e["coarse_reason"].replace("\t", " ").replace("\n", " ")
            ))
    print("Saved coarse-to-fine reliability bank to", args.output)
    print("Plausible: {}/{}".format(plausible_count, len(entries)))
    print("Fine weights:", json.dumps(weights, ensure_ascii=False))


if __name__ == "__main__":
    main()
