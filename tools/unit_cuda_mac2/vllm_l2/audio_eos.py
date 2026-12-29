"""Account for post-EOS sampler rows without discarding the raw trace."""
import hashlib
import json
import sys
from pathlib import Path

from compare import check, compare


def load_config(root, filename, digest):
    raw = (root / 'model' / filename).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, filename)
    return json.loads(raw)


def sequence(path):
    config = load_config(path.parent, 'generation_config.json',
                         '8d9ef5bcbf4f16db89ef19828420d69546680e2ae413411523688090b40f337a')
    tokenizer = load_config(path.parent, 'tokenizer_config.json',
                            'c738158e70eeecf25736a6c4d8e5f34cfce683079980757edfb0665a7b2457ed')
    ids = [json.loads(line)['token'] for line in (path / 'tokens.jsonl').read_text().splitlines()]
    stop = next(i for i, t in enumerate(ids) if t in config['eos_token_id'])
    item = tokenizer['added_tokens_decoder'][str(ids[stop])]
    check(item['special'] and item['content'] == tokenizer['eos_token'], 'stop token')
    return ids[:stop + 1], ids[stop + 1:]


if __name__ == '__main__':
    n, c = map(Path, sys.argv[1:])
    report = compare(n, c)
    check(report['node'] == 'test_qwen2_audio', 'node')
    a, extra_a = sequence(n)
    b, extra_b = sequence(c)
    check(a == b and len(a) == report['comparable_steps'], 'unmatched pre-EOS prefix')
    check(report['text_equal'], 'decoded text')
    report['first_raw_trace_difference'] = report.pop('first_token_difference')
    report.update(tokens_equal_through_eos=True, eos=a[-1], post_eos_rows=[extra_a, extra_b])
    print(json.dumps(report, indent=2, allow_nan=False))
