"""Check both HTTP tool-call round trips from the pinned Agent deployment example."""

import argparse
import importlib.util
import json
import re

from openai import OpenAI


def complete(client, model, messages, tools, stream):
    response = client.chat.completions.create(
        model=model, messages=messages, tools=tools, max_tokens=512,
        temperature=0, stream=stream,
    )
    if not stream:
        choice = response.choices[0]
        return choice.message.content, [
            call.model_dump() for call in choice.message.tool_calls or []
        ], choice.finish_reason

    content = []
    calls = {}
    finish_reason = None
    for chunk in response:
        for choice in chunk.choices:
            delta = choice.delta
            if delta.content:
                content.append(delta.content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            for position, call in enumerate(delta.tool_calls or []):
                index = getattr(call, 'index', None)
                entry = calls.setdefault(position if index is None else index, {
                    'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''},
                })
                entry['id'] += call.id or ''
                if call.function:
                    entry['function']['name'] += call.function.name or ''
                    entry['function']['arguments'] += call.function.arguments or ''
    return ''.join(content), [calls[index] for index in sorted(calls)], finish_reason


def run(base_url, source, timeout):
    spec = importlib.util.spec_from_file_location('official_agent_client', source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    client = OpenAI(api_key='EMPTY', base_url=base_url, timeout=timeout, max_retries=0)
    model = 'Qwen2.5-7B-Instruct'
    assert [entry.id for entry in client.models.list().data] == [model]
    messages, descriptors = upstream.get_infer_request()
    tools = [{'type': 'function', 'function': tool} for tool in descriptors]
    evidence = {}
    for stream in (False, True):
        content, calls, finish = complete(client, model, messages, tools, stream)
        assert finish in ('tool_calls', 'stop') and len(calls) == 1, (finish, content, calls)
        call = calls[0]
        assert call['id'] and call['function']['name'] == 'get_current_weather', call
        arguments = json.loads(call['function']['arguments'])
        assert 'beijing' in arguments['location'].casefold(), arguments
        # Swift may return the raw Hermes block alongside the structured call.
        assistant_text = re.sub(r'<tool_call>.*?</tool_call>', '', content or '', flags=re.S).strip()
        follow_up = messages + [
            {'role': 'assistant', 'content': assistant_text, 'tool_calls': calls},
            {'role': 'tool', 'tool_call_id': call['id'],
             'content': '{"temperature": 32, "condition": "Sunny", "humidity": 50}'},
        ]
        answer, extra_calls, final_finish = complete(client, model, follow_up, tools, stream)
        assert final_finish == 'stop' and not extra_calls and answer, (answer, extra_calls, final_finish)
        assert all(re.search(pattern, answer, re.I) for pattern in (
            r'\bbeijing\b', r'\b32\b', r'\bsunny\b', r'\b50\s*(?:%|percent\b)',
        )), answer
        evidence['stream' if stream else 'non_stream'] = {
            'tool_call': call, 'tool_finish': finish, 'answer': answer, 'finish': final_finish,
        }
    print(json.dumps({'model': model, 'round_trips': evidence}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base_url')
    parser.add_argument('source')
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args()
    run(args.base_url, args.source, args.timeout)
