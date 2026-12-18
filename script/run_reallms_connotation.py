#!/usr/bin/env python3
"""Run the 40-sentence connotation pilot on IU REALLMS chat models.

Uses only the sentence/verb/dimension/X/Y fields; no human or Qwen labels enter prompts.
Requires only Python 3 standard library. Does not run until given an API key.

Example:
  export REALLMS_API_KEY=...  # enter your key locally, never share it
  python3 run_reallms_connotation.py --input reallms_contextual_40_input.csv --dry-run --limit 1
  python3 run_reallms_connotation.py --input reallms_contextual_40_input.csv --limit 1 --model gemma-4-31B-it
  python3 run_reallms_connotation.py --input reallms_contextual_40_input.csv
"""

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = 'https://reallms.rescloud.iu.edu/direct/v1'
DEFAULT_MODELS = [
    'gemma-4-31B-it',
    'glm-5.3-flash',
    'gpt-oss-120b',
    'qwen3.8-27b',
]
PROMPT_VERSION = 'contextual_v1_reconstructed_2026_12_09'
FIELDS = [
    'timestamp_utc', 'model_requested', 'model_returned', 'item_id',
    'verb', 'dimension', 'x', 'y', 'prediction', 'status', 'raw_content',
    'elapsed_seconds', 'prompt_version', 'temperature', 'max_tokens',
    'input_tokens', 'output_tokens', 'error'
]


def load_items(path):
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'item_id', 'verb', 'dimension', 'sentence', 'x', 'y'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Input CSV must have item_id, verb, dimension, sentence, x, y')
    ids = [r['item_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate item_id values in input CSV')
    if any(r['dimension'] not in ('Effect(o)', 'Perspective(so)') for r in rows):
        raise ValueError('Unrecognized dimension in input CSV')
    if any(not all(r[c].strip() for c in required) for r in rows):
        raise ValueError('Empty required field in input CSV')
    return rows


def build_messages(r):
    question = (
        f"What attitude does X ({r['x']}) have toward Y ({r['y']}) in this event?"
        if r['dimension'] == 'Perspective(so)' else
        f"What effect does the event have on Y ({r['y']})?"
    )
    # The same role/dimension-aware template is sent to every IU model.
    # If strict comparability with your earlier Colab Qwen run is required,
    # verify/reuse its exact original prompt before drawing cross-run conclusions.
    content = (
        "Classify the connotation in this sentence.\n"
        f"Sentence: {r['sentence']}\n"
        f"Target verb: {r['verb']}\n"
        f"X (actor): {r['x']}\n"
        f"Y (target): {r['y']}\n"
        f"Dimension: {r['dimension']}\n"
        f"Question: {question}\n"
        "Base your answer on the sentence context, not only on the verb's usual meaning.\n"
        "Choose exactly one label: Positive, Neutral, or Negative.\n"
        "Answer with the label only."
    )
    return [{'role': 'user', 'content': content}]


def parse_label(content):
    if content is None:
        return ''
    s = str(content).strip()
    # Do NOT infer a label from a longer explanation, which may contain many labels.
    s = s.strip(' \n\t\r`*.:')
    m = re.fullmatch(r'(Positive|Neutral|Negative)', s, re.IGNORECASE)
    return m.group(1).capitalize() if m else ''


def request_json(method, url, token, payload=None, timeout=120, retries=5):
    body = json.dumps(payload).encode('utf-8') if payload is not None else None
    last_error = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=body, method=method,
            headers={
                'Authorization': 'Bearer ' + token,
                'Content-Type': 'application/json',
                'Accept': 'application/json',
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return json.loads(res.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')[:350]
            last_error = f'HTTP {exc.code}: {detail}'
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries-1:
                raise RuntimeError(last_error) from exc
            wait = min(30, 2**attempt + 1)
            header = exc.headers.get('Retry-After')
            if header and header.isdigit():
                wait = min(60, max(wait, int(header)))
            print(f'  Server busy; retrying after {wait}s', file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = f'Network issue: {exc}'
            if attempt == retries-1:
                raise RuntimeError(last_error) from exc
            time.sleep(min(30, 2**attempt + 1))
    raise RuntimeError(last_error or 'Unknown request failure')


def completed_keys(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open('r', encoding='utf-8', newline='') as f:
        return {
            (r['model_requested'], r['item_id'])
            for r in csv.DictReader(f) if r.get('status') == 'ok'
        }


def append_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: result.get(k, '') for k in FIELDS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='reallms_contextual_40_input.csv')
    parser.add_argument('--output', default='reallms_predictions.csv')
    parser.add_argument('--model', action='append', dest='models', help='Repeat for several; default uses four IU general-purpose models')
    parser.add_argument('--limit', type=int, default=None, help='Pilot this many items per selected model')
    parser.add_argument('--dry-run', action='store_true', help='Preview prompt without sending requests or requiring API key')
    parser.add_argument('--list-models', action='store_true', help='List models available to your REALLMS allocation')
    parser.add_argument('--delay', type=float, default=1.5, help='Pause between requests to respect shared service')
    parser.add_argument('--max-tokens', type=int, default=256)
    args = parser.parse_args()
    token = os.environ.get('REALLMS_API_KEY', '').strip()
    if not args.dry_run and not token:
        parser.error('Set REALLMS_API_KEY in your local terminal. Do not paste it into chat or scripts.')
    if args.list_models:
        result = request_json('GET', BASE_URL + '/models', token)
        print(json.dumps(result, indent=2))
        return
    items = load_items(args.input)
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be >= 1')
        items = items[:args.limit]
    models = args.models or DEFAULT_MODELS
    print(f'Loaded {len(items)} sentence(s). Using {len(models)} model(s).')
    if args.dry_run:
        print('Models:', ', '.join(models))
        print('Sample payload for first sentence (NO request sent):')
        print(json.dumps(build_messages(items[0]), indent=2, ensure_ascii=False))
        return
    output = Path(args.output)
    done = completed_keys(output)
    total = sum((m, r['item_id']) not in done for m in models for r in items)
    print(f'Outstanding requests: {total}; successful previous results will be skipped.')
    for model in models:
        print(f'\nMODEL: {model}')
        for j, r in enumerate(items, start=1):
            key = (model, r['item_id'])
            if key in done:
                continue
            payload = {
                'model': model, 'messages': build_messages(r),
                'temperature': 0, 'max_tokens': args.max_tokens,
            }
            start = time.monotonic()
            result = {
                'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'model_requested': model, 'item_id': r['item_id'],
                'verb': r['verb'], 'dimension': r['dimension'],
                'x': r['x'], 'y': r['y'],
                'prompt_version': PROMPT_VERSION,
                'temperature': 0, 'max_tokens': args.max_tokens,
            }
            try:
                response = request_json('POST', BASE_URL + '/chat/completions', token, payload)
                choice = response.get('choices', [{}])[0]
                msg = choice.get('message', {}) or {}
                content = msg.get('content', '')
                # Most APIs return strings. Retain unanticipated structures for audit.
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                label = parse_label(content)
                usage = response.get('usage') or {}
                result.update({
                    'model_returned': response.get('model', ''),
                    'raw_content': content,
                    'prediction': label,
                    'status': 'ok' if label else 'invalid_label',
                    'input_tokens': usage.get('prompt_tokens', ''),
                    'output_tokens': usage.get('completion_tokens', ''),
                })
            except Exception as exc:
                result.update({'status': 'request_error', 'error': str(exc)})
            result['elapsed_seconds'] = round(time.monotonic()-start, 3)
            append_result(output, result)
            print(f'  {j:02d}/{len(items)} {r["item_id"]}: {result["status"]} {result.get("prediction", "")}', flush=True)
            if result['status'] == 'ok':
                done.add(key)
            if result['status'] == 'request_error' and any(
                f'HTTP {code}' in result.get('error', '') for code in (400, 401, 403, 404, 422)
            ):
                sys.exit('API rejected the request. Check the error and model/parameters before continuing.')
            if args.delay > 0:
                time.sleep(args.delay)
    print('\nFinished. Saved:', output)
    print('Before analysis, review any invalid_label or request_error rows and verify role corrections.')


if __name__ == '__main__':
    main()
