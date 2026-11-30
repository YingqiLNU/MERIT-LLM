# -*- coding: utf-8 -*-
"""Build LLM-guided relation evolution memory for TEM-LLM.

This script is intentionally offline-cache based. It calls an OpenAI-compatible
chat-completions API only during preprocessing, never during TiRGN training/test.

Examples:
  # Fully offline smoke test, no API dependency:
  python build_llm_relation_memory.py --dataset ICEWS14 --offline --top-k 10

  # DeepSeek / OpenAI-compatible API:
  export OPENAI_API_KEY=xxx
  python build_llm_relation_memory.py --dataset ICEWS14 \
      --model deepseek-chat --base-url https://api.deepseek.com --top-k 10
"""

from __future__ import print_function

import argparse
import json
import os
import re
import time
import urllib.request
import urllib.error

from tem_utils import (
    build_offline_relation_memory,
    ensure_dir,
    load_index,
    normalize_llm_relation_memory,
    save_json,
)


def load_dotenv(dotenv_path):
    """Minimal .env loader to avoid an extra python-dotenv dependency."""
    if not dotenv_path or not os.path.exists(dotenv_path):
        return
    with open(dotenv_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def extract_json(text):
    """Extract JSON object/list from an LLM response."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # Remove common markdown fences.
    text = re.sub(r'^```(?:json)?', '', text, flags=re.IGNORECASE).strip()
    text = re.sub(r'```$', '', text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # Greedy object/list extraction.
    for left, right in [('{', '}'), ('[', ']')]:
        start = text.find(left)
        end = text.rfind(right)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                continue
    raise ValueError('Cannot parse JSON from LLM response: {}'.format(text[:500]))


def chat_completion(api_key, base_url, model, messages, temperature=0.0, max_tokens=1024, timeout=120):
    """Call an OpenAI-compatible /chat/completions endpoint with urllib."""
    base_url = base_url.rstrip('/')
    url = base_url + '/chat/completions'
    payload = {
        'model': model,
        'messages': messages,
        'temperature': temperature,
        'max_tokens': max_tokens,
    }
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            'Content-Type': 'application/json',
            'Authorization': 'Bearer {}'.format(api_key),
        },
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode('utf-8')
    obj = json.loads(body)
    return obj['choices'][0]['message']['content']


def build_prompt(target_id, target_name, id2rel, top_k):
    candidates = [{'id': int(i), 'name': id2rel[i]} for i in sorted(id2rel.keys()) if int(i) != int(target_id)]
    system = (
        'You are an expert in temporal knowledge graph reasoning over ICEWS political events. '
        'Your task is to select relations that are semantically close to the target relation or may serve as temporal precursor relations.'
    )
    user = {
        'task': 'Select top-k related relations for a target ICEWS relation.',
        'target_relation': {'id': int(target_id), 'name': target_name},
        'top_k': int(top_k),
        'candidate_relations': candidates,
        'requirements': [
            'Prefer relations that are semantically close, causally progressive, or temporally preceding the target relation.',
            'Do not select the target relation itself.',
            'Return relation ids from the candidate list only.',
            'Return strict JSON only, no explanation.'
        ],
        'output_schema': {
            'related_relations': [
                {'id': 'integer relation id', 'weight': 'float in [0,1]'}
            ]
        }
    }
    return [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': json.dumps(user, ensure_ascii=False)},
    ]


def main():
    parser = argparse.ArgumentParser(description='Build LLM-guided relation memory for TEM-LLM')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--data-dir', type=str, default='../data')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--offline', action='store_true', default=False,
                        help='do not call API; use lexical fallback relation memory')
    parser.add_argument('--model', type=str, default='deepseek-chat')
    parser.add_argument('--base-url', type=str, default=None,
                        help='OpenAI-compatible base URL, e.g. https://api.deepseek.com')
    parser.add_argument('--api-key', type=str, default=None)
    parser.add_argument('--api-key-env', type=str, default='OPENAI_API_KEY')
    parser.add_argument('--dotenv', type=str, default='../.env')
    parser.add_argument('--sleep', type=float, default=0.2)
    parser.add_argument('--max-retries', type=int, default=3)
    args = parser.parse_args()

    load_dotenv(args.dotenv)

    dataset_dir = os.path.join(args.data_dir, args.dataset)
    relation_path = os.path.join(dataset_dir, 'relation2id.txt')
    rel2id, id2rel = load_index(relation_path)
    output = args.output or os.path.join(dataset_dir, 'tem_history', 'llm_relation_memory.json')
    ensure_dir(os.path.dirname(output))

    api_key = args.api_key or os.environ.get(args.api_key_env)
    base_url = args.base_url or os.environ.get('OPENAI_BASE_URL') or 'https://api.deepseek.com'

    if args.offline or not api_key:
        if not api_key and not args.offline:
            print('[TEM-LLM Warning] API key not found. Falling back to offline lexical relation memory.')
        memory = build_offline_relation_memory(id2rel, top_k=args.top_k)
        save_json(memory, output)
        print('Saved offline relation memory to {}'.format(output))
        return

    memory = {}
    fallback_memory = build_offline_relation_memory(id2rel, top_k=args.top_k)
    for idx, rid in enumerate(sorted(id2rel.keys())):
        target_name = id2rel[rid]
        print('[{}/{}] querying relation {} ({})'.format(idx + 1, len(id2rel), rid, target_name))
        messages = build_prompt(rid, target_name, id2rel, args.top_k)
        parsed = None
        for attempt in range(args.max_retries):
            try:
                content = chat_completion(api_key, base_url, args.model, messages)
                parsed = extract_json(content)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError, KeyError, json.JSONDecodeError) as e:
                print('  attempt {} failed: {}'.format(attempt + 1, e))
                time.sleep(max(args.sleep, 1.0) * (attempt + 1))
        if parsed is None:
            print('  fallback to offline memory for relation {}'.format(rid))
            memory[str(rid)] = fallback_memory[str(rid)]
        else:
            if isinstance(parsed, list):
                parsed = {'related_relations': parsed}
            raw = {str(rid): {'relation': target_name, 'related_relations': parsed.get('related_relations', [])}}
            normalized = normalize_llm_relation_memory(raw, rel2id, id2rel, top_k=args.top_k)
            if not normalized[str(rid)]['related_relations']:
                normalized[str(rid)] = fallback_memory[str(rid)]
            memory[str(rid)] = normalized[str(rid)]
        save_json(memory, output + '.partial')
        time.sleep(args.sleep)

    save_json(memory, output)
    print('Saved LLM relation memory to {}'.format(output))


if __name__ == '__main__':
    main()
