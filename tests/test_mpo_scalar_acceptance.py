"""Tests for the explicitly task-scoped MPO scalar convergence profile."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from mpo_scalar_acceptance import evaluate_scalar_mpo


def metrics(native, candidate=None):
    candidate = native if candidate is None else candidate
    return evaluate_scalar_mpo(native, candidate, native, candidate, native, candidate)


def test_near_zero_plateau_and_scalar_parity_pass():
    native = [0.00195] * 50 + [0.00194] * 50
    candidate = [value + 1e-6 for value in native]
    result = metrics(native, candidate)
    assert result['plateau']
    assert result['scalar_parity']
    assert result['passed']


def test_materially_decreasing_curve_is_not_a_plateau():
    native = [0.1] * 50 + [0.09] * 50
    result = metrics(native)
    assert not result['plateau']
    assert not result['passed']


def test_scalar_loss_outside_declared_tolerance_fails():
    native = [0.00195] * 100
    candidate = [value + 3e-5 for value in native]
    result = metrics(native, candidate)
    assert result['plateau']
    assert not result['scalar_parity']
    assert not result['passed']


@pytest.mark.parametrize('kwargs', [
    {'native_loss': [1.0] * 100, 'candidate_loss': [1.0] * 99,
     'native_nll': [1.0] * 100, 'candidate_nll': [1.0] * 100,
     'native_grad_norm': [1.0] * 100, 'candidate_grad_norm': [1.0] * 100},
    {'native_loss': [1.0] * 50, 'candidate_loss': [1.0] * 50,
     'native_nll': [1.0] * 50, 'candidate_nll': [1.0] * 50,
     'native_grad_norm': [1.0] * 50, 'candidate_grad_norm': [1.0] * 50},
    {'native_loss': [1.0] * 99 + [float('nan')], 'candidate_loss': [1.0] * 100,
     'native_nll': [1.0] * 100, 'candidate_nll': [1.0] * 100,
     'native_grad_norm': [1.0] * 100, 'candidate_grad_norm': [1.0] * 100},
])
def test_invalid_or_incomplete_traces_are_rejected(kwargs):
    with pytest.raises(ValueError):
        evaluate_scalar_mpo(**kwargs)


def test_profile_does_not_promote_strict_l2():
    profile = json.loads((ROOT / 'support/mpo-scalar-acceptance.json').read_text())
    evidence = profile['evidence']
    assert evidence['scalar_gate_passed']
    assert evidence['strict_l2_tensor_gradient_mask_gate'] == 'failed; unchanged'
    assert any('does not establish or promote L2/L3' in item for item in profile['limitations'])
