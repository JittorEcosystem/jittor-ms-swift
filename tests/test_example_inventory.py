"""Guard full official example coverage and directory-level grouping."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import feature_inventory as features


def paths():
    return json.loads((ROOT / 'upstream/snapshot/source-tree.json').read_text())


def test_every_official_script_candidate_belongs_to_one_directory():
    source = paths()
    rows = features.example_tasks(source)
    flattened = [path for row in rows for path in row['sources']]
    expected = {path for path in source if features.example_candidate(path)}
    assert set(flattened) == expected
    assert len(flattened) == len(set(flattened))
    assert any(path.endswith('.sh') for path in flattened)
    assert any(path.endswith('.ipynb') for path in flattened)
    assert all(row['description_zh'] != row['task_path'] and row['description_en'] != row['task_path'] for row in rows)
    assert all(any(path.startswith(row['task_path'] + '/') for path in source) for row in rows)


def test_chip_and_launch_variants_share_their_task():
    rows = {row['task_path']: row for row in features.example_tasks(paths())}
    assert not any('/ascend/grpo/' in key for key in rows)
    assert any(path.startswith('examples/ascend/grpo/fsdp2/') for path in rows['examples/train/grpo']['sources'])
    assert any(path.startswith('examples/ascend/grpo/megatron/') for path in rows['examples/megatron/grpo']['sources'])
    assert any(path.startswith('examples/yaml/megatron/') for path in rows['examples/megatron']['sources'])
    assert any(path.startswith('examples/train/grpo/internal/') for path in rows['examples/train/grpo']['sources'])
    assert any(path.startswith('examples/train/grpo/external/') for path in rows['examples/train/grpo']['sources'])


def test_examples_are_discovered_without_vendored_runtime_files(tmp_path, monkeypatch):
    monkeypatch.setattr(features, 'SNAPSHOT', tmp_path)
    sample = ['examples/train/grpo/new_model.sh', 'examples/train/grpo/README.md']
    rows = features.discover({'axes': [], 'official_test_files': []}, sample)
    assert len(rows) == 1
    assert rows[0]['task_path'] == 'examples/train/grpo'
    assert rows[0]['sources'] == [sample[0]]


@pytest.mark.parametrize('path', ['examples/new_task/run.sh', 'examples/train/new_method/run.py'])
def test_new_task_requires_classification(path):
    with pytest.raises(ValueError, match='Unclassified official example task'):
        features.example_tasks([path])


def test_readme_and_package_helpers_do_not_create_tasks():
    assert features.example_tasks(['examples/new_task/README.md', 'examples/new_task/__init__.py',
                                  'examples/new_task/setup.py', 'examples/new_task/config.yaml']) == []
