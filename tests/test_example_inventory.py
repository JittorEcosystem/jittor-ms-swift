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
    assert all((row['task_path'] in features.FLAT_TASKS and row['sources'] == [row['task_path']])
               or any(path.startswith(row['task_path'] + '/') for path in source) for row in rows)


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
    sample = ['examples/train/grpo/internal/transformers.sh', 'examples/train/grpo/README.md']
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


def test_training_tasks_do_not_collapse_into_train_parent():
    rows = {row['task_path']: row for row in features.example_tasks(paths())}
    assert 'examples/train' not in rows
    expected = {root for root in features.TASK_ROOTS if root.startswith('examples/train/')}
    assert expected <= set(rows)
    actual = [source for row in rows.values() for source in row['sources']
              if source.startswith(('examples/train/', 'examples/ascend/train/'))]
    required = {path for path in paths() if features.example_candidate(path)
                and path.startswith(('examples/train/', 'examples/ascend/train/'))}
    assert set(actual) == required
    assert len(actual) == len(set(actual))
    owner = {source: root for root, row in rows.items() for source in row['sources']}
    assert owner['examples/train/lora_sft.sh'] == 'examples/train/tuners/lora'
    assert owner['examples/train/infer.sh'] == 'examples/infer'
    assert owner['examples/train/on_policy_distillation.sh'] == 'examples/train/grpo'
    assert owner['examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_megatron.sh'] == 'examples/megatron/grpo'
    assert owner['examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_fsdp2.sh'] == 'examples/train/grpo'
    assert owner['examples/ascend/train/qwen3/qwen3_lora_megatron.sh'] == 'examples/megatron/lora'


@pytest.mark.parametrize('path', ['examples/train/new_algorithm.sh',
                                 'examples/ascend/train/qwen3/new_algorithm.sh'])
def test_new_top_level_training_script_requires_semantic_assignment(path):
    with pytest.raises(ValueError, match='Unclassified official example task'):
        features.example_tasks([path])


def test_flat_preference_algorithms_keep_distinct_tasks_and_real_script_links():
    import validation_report as vr
    source = paths()
    rows = features.example_tasks(source)
    by_path = {row['task_path']: row for row in rows}
    assert 'examples/train/rlhf' not in by_path
    assert set(features.FLAT_TASKS) <= set(by_path)
    names = json.loads((ROOT / 'support/tasks.json').read_text())
    example_names = {row['task_path']: names[row['task_path']] for row in rows}
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    tasks = {task['id']: task for task in vr.make_tasks({'upstream_features': rows}, lock, example_names)}
    for path in features.FLAT_TASKS:
        assert by_path[path]['sources'] == [path]
        assert by_path[path]['category'] == 'official_example_script'
        assert tasks[path]['url'] == lock['repository'] + '/blob/' + lock['commit'] + '/' + path
    for algorithm in ('dpo', 'gkd', 'opsd', 'ppo', 'rm'):
        assert 'examples/train/rlhf/' + algorithm in by_path
    with pytest.raises(ValueError, match='Unclassified official example task'):
        features.example_tasks(['examples/train/rlhf/new_algorithm.sh'])


def test_distinct_workflows_and_all_reviewed_ownership():
    from task_sources import TASK_SOURCES
    rows = {row['task_path']: row['sources'] for row in features.example_tasks(paths())}
    assert rows == TASK_SOURCES
    for task in ('examples/export/merge_lora.sh', 'examples/export/ollama.sh',
                 'examples/export/push_to_hub.sh', 'examples/megatron/pretrain.sh',
                 'examples/train/grpo/internal/rloo.sh', 'examples/infer/demo_embedding.py',
                 'examples/train/multimodal/ocr.sh'):
        assert rows[task] == [task]
    assert 'examples/train/tuners/qlora/train.sh' in rows['examples/train/qlora']
    assert 'examples/megatron/lora/dpo.sh' in rows['examples/megatron/rlhf/dpo']
    for source in ('examples/train/grpo/internal/new_algorithm.sh',
                   'examples/infer/new_workflow.py', 'examples/megatron/new_method.sh'):
        with pytest.raises(ValueError, match='Unclassified official example task'):
            features.example_tasks([source])
