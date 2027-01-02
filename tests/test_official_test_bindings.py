"""A matching Swift package cannot excuse modified official test assertions."""
import json
from pathlib import Path

import pytest

from support_matrix import validate_official_test_bindings

ROOT=Path(__file__).resolve().parents[1]
FILE='tests/utils/test_teacher_advantage.py'
NODE=FILE+'::test_teacher_advantage'


def test_observed_original_test_is_bound_even_after_temporary_copy_is_removed():
    expected=json.loads((ROOT/'upstream/lock.json').read_text())['files_sha256'][FILE]
    run={'node_placement':{NODE:{'source_sha256':{'/removed/temporary/tests/utils/test_teacher_advantage.py':expected}}}}
    validate_official_test_bindings(run,[NODE])


@pytest.mark.parametrize('sources', [{}, {'/temporary/'+FILE:'a'*64}, {'/different/test.py':'a'*64}])
def test_modified_missing_or_unrelated_test_source_cannot_grant_ascend_support(sources):
    with pytest.raises(ValueError,match='locked official'):
        validate_official_test_bindings({'node_placement':{NODE:{'source_sha256':sources}}},[NODE])
