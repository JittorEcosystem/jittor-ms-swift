"""Compare retained, complete tensor digests before launching an official test."""
import argparse
import json
from pathlib import Path


def read_records(folder):
    rows = [json.loads(line) for line in (folder / 'layers.jsonl').read_text().splitlines()]
    result = {row['tag']: row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError('Missing or duplicate records')
    return result


def check(native, candidate, video):
    ref, trial = read_records(native), read_records(candidate)
    count = 110 if video else 1146
    if ref.keys() != trial.keys() or len(ref) != count:
        raise ValueError('Unpaired record sets')
    if not {'pixels', 'patch', 'vision00', 'vision31', 'merger', 'projection',
            'language00.00.0', 'language35.00.0', 'logits.00'} <= ref.keys():
        raise ValueError('Incomplete layer coverage')
    different = [tag for tag in ref if ref[tag]['sha'] != trial[tag]['sha']]
    return dict(records=len(ref), identical=len(ref)-len(different),
                first_difference=next(iter(different), None), different=different,
                diagnostic_only=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('native', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    report = check(args.native, args.candidate, args.video)
    print(json.dumps(report, indent=2))
    raise SystemExit(int(bool(report['different'])))
