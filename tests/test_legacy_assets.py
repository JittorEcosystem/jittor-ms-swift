"""Historical provenance remains separate from current runtime acceptance."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text())


def test_imported_assets_preserve_pinned_source_bytes():
    manifest = load('support/legacy-import.json')
    assert manifest['current_repository_acceptance'] is False
    assert manifest['raw_external_evidence_reverified'] is False
    assert len(manifest['assets']) == 11
    for asset in manifest['assets']:
        path = asset['path']
        if path.startswith('docs/'):
            # The paired overview explicitly adapts the old baseline to this repo.
            assert manifest['source_commit'] in (ROOT / path).read_text()
        else:
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == asset['source_sha256']


def test_historical_cases_cannot_supply_current_acceptance():
    cases = load('support/legacy-evidence.json')['historical_cases']
    cases += load('support/legacy-qwen-llama.json')['historical_cases']
    assert len(cases) == 13
    assert len({case['id'] for case in cases}) == 13
    current = load('support/results.json')['runtime_runs']
    for case in cases:
        assert case['current_repository_acceptance'] is False
        assert case['acceptance_level'] is None
        assert case['limitations']
        assert case['id'] not in current


def test_historical_recipes_remain_inert_and_input_is_exact():
    recipe = load('examples/deepseek_v2_lite/legacy-sft-cuda.json')
    assert recipe['executable_by_repository_runner'] is False
    data = (ROOT / 'examples/deepseek_v2_lite/sft-input.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest() == recipe['input_sha256']
    assert recipe['source']['jittor_commit'] != load('compatibility.json')['framework_source_commit']
    qwen = load('examples/qwen3/legacy-sft.json')
    assert qwen['current_repository_acceptance'] is False
    assert qwen['status'] == 'historical_workload_not_executable'
