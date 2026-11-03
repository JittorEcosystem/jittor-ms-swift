#!/usr/bin/env python3
"""Select fixed prompts from an existing Swift JSONL training fixture."""
import argparse
import hashlib
import json
from pathlib import Path


def messages_from_row(row):
    if isinstance(row.get('messages'), list):
        messages = list(row['messages'])
        while messages and messages[-1].get('role') == 'assistant':
            messages.pop()
    elif isinstance(row.get('query'), str):
        messages = [{'role': 'user', 'content': row['query']}]
    elif isinstance(row.get('instruction'), str):
        content = row['instruction']
        if row.get('input'):
            content += '\n' + str(row['input'])
        messages = [{'role': 'user', 'content': content}]
    else:
        raise ValueError(f'Unsupported Swift JSONL row keys: {sorted(row)}')
    if not messages or any(not isinstance(m, dict) for m in messages):
        raise ValueError('Each selected row must contain at least one prompt message.')
    return messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--count', type=int, default=2)
    args = parser.parse_args()
    source = Path(args.input_jsonl)
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'No rows found in {source}')
    payload = {
        'source': str(source),
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'row_indices': list(range(min(args.count, len(rows)))),
        'requests': [{'messages': messages_from_row(row)} for row in rows[:args.count]],
    }
    Path(args.output_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
