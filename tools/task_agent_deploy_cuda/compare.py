"""Compare the semantic observations from the two GPU runs."""

import argparse
import json
from pathlib import Path


def compare(native, candidate):
    assert native['model'] == candidate['model'] == 'Qwen2.5-7B-Instruct'
    comparison = {}
    for mode in ('non_stream', 'stream'):
        reference = native['round_trips'][mode]
        actual = candidate['round_trips'][mode]
        function = reference['tool_call']['function']
        actual_function = actual['tool_call']['function']
        assert function['name'] == actual_function['name'] == 'get_current_weather', mode
        expected_args = json.loads(function['arguments'])
        actual_args = json.loads(actual_function['arguments'])
        assert all('beijing' in args['location'].casefold() for args in (expected_args, actual_args)), mode
        assert reference['finish'] == actual['finish'] == 'stop', mode
        comparison[mode] = {
            'function': function['name'],
            'native_arguments': expected_args,
            'jittor_arguments': actual_args,
            'identical_arguments': expected_args == actual_args,
            'identical_final_text': reference['answer'] == actual['answer'],
        }
    return comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('native', type=Path)
    parser.add_argument('jittor', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.native.read_text()), json.loads(args.jittor.read_text())),
                     ensure_ascii=False, indent=2))
