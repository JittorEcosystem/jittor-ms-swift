import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_legacy_ascend_map_is_reproducible_and_covers_official_example_tasks():
    subprocess.run([sys.executable, "tools/build_legacy_ascend_task_map.py"], cwd=ROOT, check=True)
    mapping = json.loads((ROOT / "support/legacy-ascend-task-map.json").read_text())
    tasks = json.loads((ROOT / "support/tasks.json").read_text())
    expected = [path for path in tasks if path.startswith("examples/")]
    assert mapping["official_example_task_count"] == len(expected) == 151
    assert [row["path"] for row in mapping["task_rows"]] == expected
    assert mapping["cli_navigation_rows_excluded"] == 16
    assert sum(row["history_status"] == "historical_evidence" for row in mapping["task_rows"]) == 7
    assert sum(row["history_status"] == "reusable_source_only" for row in mapping["task_rows"]) == 2


def test_legacy_ascend_map_does_not_promote_history_to_current_acceptance():
    mapping = json.loads((ROOT / "support/legacy-ascend-task-map.json").read_text())
    assert mapping["historical_statuses_do_not_update_current_support"] is True
    assert "not CUDA acceptance" in mapping["device_scope"]
    assert all(row["history_status"] != "passed" for row in mapping["task_rows"])


def test_only_groups_with_ascend_snapshots_are_exposed_as_ascend_reuse_groups():
    mapping = json.loads((ROOT / "support/legacy-ascend-task-map.json").read_text())
    summary = mapping["retained_asset_summary"]
    assert summary["ascend_source_snapshots"] == 81
    assert summary["all_source_snapshots"] == 475
    assert summary["asset_groups"] == 46
    assert summary["group_script_counts"] == {
        "reuse-40": 5,
        "reuse-41": 33,
        "reuse-42": 11,
        "reuse-45": 53,
    }


def test_hw00_live_state_is_not_baked_into_historical_mapping():
    mapping = json.loads((ROOT / "support/legacy-ascend-task-map.json").read_text())
    assert "live_state" not in mapping["host_observation"]
    assert mapping["host_observation"]["credential_material_recorded"] is False
