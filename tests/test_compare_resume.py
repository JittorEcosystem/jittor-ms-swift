"""Guard the comparator's symmetric selected-event inventory contract."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
COMPARATOR_PATH = ROOT / 'examples/train/tuners/lora/compare_resume.py'
SPEC = importlib.util.spec_from_file_location('compare_resume', COMPARATOR_PATH)
COMPARATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARATOR)


def _measurement(path, trace):
    path.mkdir(parents=True)
    (path / 'measurement.json').write_text(json.dumps({'trace': trace}))
    np.savez(path / 'measurement.npz', **{'pre/1/value': np.array([1.0], dtype=np.float32)})


def _event(name):
    return {'event': name, 'step': 1, 'value': 1}


@pytest.mark.parametrize(
    ('left_trace', 'right_trace', 'expected_issue'),
    [
        ([_event('forward'), _event('update')], [_event('forward')], 'Event inventory differs'),
        ([_event('forward')], [_event('forward'), _event('update')], 'Event inventory differs'),
        ([_event('forward'), _event('forward')], [_event('forward')], 'Duplicate selected event keys on left'),
        ([_event('forward')], [_event('forward'), _event('forward')], 'Duplicate selected event keys on right'),
    ],
)
def test_selected_event_inventory_is_symmetric_and_unique(tmp_path, left_trace, right_trace, expected_issue):
    left, right = tmp_path / 'left', tmp_path / 'right'
    _measurement(left, left_trace)
    _measurement(right, right_trace)

    result = COMPARATOR.compare(left, right, ['pre/1/'], atol=0, rtol=0)

    assert not result['passed']
    assert any(expected_issue in issue for issue in result['issues'])


def test_matching_unique_event_inventory_passes(tmp_path):
    trace = [_event('forward'), _event('update')]
    left, right = tmp_path / 'left', tmp_path / 'right'
    _measurement(left, trace)
    _measurement(right, trace)

    result = COMPARATOR.compare(left, right, ['pre/1/'], atol=0, rtol=0)

    assert result['passed']
    assert result['arrays_compared'] == 1
