# -*- coding: utf-8 -*-
"""Build an LLM-guided memory operation policy for TEM-LLM.

The policy is relation-level and lightweight, so it can be generated once and
then executed deterministically.  It controls editable memory behavior such as
expiry length, base confidence, and optional conflict handling.

Default mode is offline heuristic for reproducibility.  With an API key, use an
OpenAI-compatible chat endpoint such as DeepSeek to generate policy JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List
from urllib import request, error

from tem_utils import load_index, save_json


def load_env_file(path: str) -> None:
    if not path or not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def normalize_relation_text(name: str) -> str:
    return re.sub(r"\s+", " ", name.replace("_", " ").strip().lower())


def offline_policy_for_relation(name: str) -> Dict[str, Any]:
    text = normalize_relation_text(name)

    # Heuristic durations in ICEWS-style political events.
    long_cues = ["cooperate", "agreement", "ally", "support", "provide aid", "diplomatic cooperation"]
    short_cues = ["protest", "attack", "fight", "assault", "demonstrate", "threaten", "reject", "demand"]
    conflict_cues = ["accuse", "criticize", "fight", "attack", "sanction", "reject"]

    if any(c in text for c in long_cues):
        expire_after = 90
        duration_type = "long"
        base_confidence = 0.95
    elif any(c in text for c in short_cues):
        expire_after = 14
        duration_type = "short"
        base_confidence = 0.85
    else:
        expire_after = 45
        duration_type = "medium"
        base_confidence = 0.90

    return {
        "duration_type": duration_type,
        "expire_after": int(expire_after),
        "base_confidence": float(base_confidence),
        "update_boost": 1.0,
        "exclusive_subject_relation": False,
        "conflict_relations": [],
        "operation_hint": "ADD_UPDATE_EXPIRE",
        "conflict_sensitive": bool(any(c in text for c in conflict_cues)),
        "rationale": "offline heuristic policy based on relation lexical cues"
    }


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def chat_completion(base_url: str, api_key: str, model: str, messages: List[Dict[str, str]], timeout: int = 60) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(api_key),
        },
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def llm_policy_for_relation(rid: int, name: str, relation_names: List[str], args) -> Dict[str, Any]:
    system = (
        "You are a temporal knowledge graph memory controller. "
        "Return strict JSON only. Do not invent relation IDs outside the candidate list."
    )
    user = {
        "task": "Create a deterministic memory operation policy for one temporal relation.",
        "relation_id": int(rid),
        "relation_name": name,
        "allowed_schema": {
            "duration_type": "short|medium|long",
            "expire_after": "integer timestamp units, e.g. 14/45/90",
            "base_confidence": "float in [0.5,1.0]",
            "update_boost": "float in [0.5,2.0]",
            "exclusive_subject_relation": "boolean; true only if one subject should have one object for this relation",
            "conflict_relations": "list of relation ids that conflict with this relation for same subject-object",
            "operation_hint": "ADD_UPDATE_EXPIRE or ADD_UPDATE_DELETE_EXPIRE",
            "rationale": "short reason"
        },
        "candidate_relation_names_with_ids": relation_names,
        "requirements": [
            "The executor will apply operations deterministically, so the policy must be conservative.",
            "Most political event relations are not exclusive; set exclusive_subject_relation=false unless clearly necessary.",
            "Use DELETE only for clear contradictions; otherwise prefer EXPIRE."
        ]
    }
    content = chat_completion(
        args.base_url, os.environ[args.api_key_env], args.model,
        [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}],
        timeout=args.timeout,
    )
    policy = extract_json_object(content)
    # Normalize and clamp.
    out = offline_policy_for_relation(name)
    out.update(policy)
    out["expire_after"] = int(max(1, min(3650, int(out.get("expire_after", 45)))))
    out["base_confidence"] = float(max(0.5, min(1.0, float(out.get("base_confidence", 0.9)))))
    out["update_boost"] = float(max(0.1, min(3.0, float(out.get("update_boost", 1.0)))))
    out["exclusive_subject_relation"] = bool(out.get("exclusive_subject_relation", False))
    cr = out.get("conflict_relations", []) or []
    out["conflict_relations"] = [int(x) for x in cr if str(x).isdigit()]
    out["source"] = "llm"
    return out


def main():
    parser = argparse.ArgumentParser(description="Build TEM-LLM relation-level memory operation policy")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--output", default=None)
    parser.add_argument("--offline", action="store_true", default=False)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--env-file", default="../.env")
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    dataset_dir = Path(args.data_dir) / args.dataset
    rel2id, id2rel = load_index(str(dataset_dir / "relation2id.txt"))
    output = args.output or str(dataset_dir / "tem_full" / "llm_operation_policy.json")
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    load_env_file(args.env_file)
    if args.base_url is None:
        args.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")

    use_api = (not args.offline) and bool(os.environ.get(args.api_key_env))
    relation_names = ["{}: {}".format(i, id2rel[i]) for i in sorted(id2rel.keys())]

    policies = {}
    for idx, rid in enumerate(sorted(id2rel.keys()), 1):
        name = id2rel[rid]
        if use_api:
            try:
                print("[{}/{}] querying policy for relation {} ({})".format(idx, len(id2rel), rid, name))
                pol = llm_policy_for_relation(rid, name, relation_names, args)
                time.sleep(float(args.sleep))
            except (error.URLError, TimeoutError, json.JSONDecodeError, KeyError, Exception) as e:
                print("[warning] LLM policy failed for relation {}: {}. Use offline policy.".format(rid, e))
                pol = offline_policy_for_relation(name)
                pol["source"] = "offline_fallback"
        else:
            pol = offline_policy_for_relation(name)
            pol["source"] = "offline"
        pol["relation"] = name
        policies[str(rid)] = pol

    obj = {
        "dataset": args.dataset,
        "description": "Relation-level operation policy for TEM-LLM editable memory.",
        "policies": policies,
    }
    save_json(obj, output)
    print("Saved operation policy to", output)


if __name__ == "__main__":
    main()
