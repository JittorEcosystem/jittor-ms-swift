import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mapping():
    return json.loads((ROOT / "support/legacy-ascend-task-map.json").read_text())


def test_legacy_ascend_map_is_reproducible_and_covers_official_example_tasks():
    target = ROOT / "support/legacy-ascend-task-map.json"
    before = target.read_bytes()
    subprocess.run([sys.executable, "tools/build_legacy_ascend_task_map.py"], cwd=ROOT, check=True)
    assert target.read_bytes() == before
    data = mapping()
    tasks = json.loads((ROOT / "support/tasks.json").read_text())
    expected = [path for path in tasks if path.startswith("examples/")]
    assert data["official_example_task_count"] == len(expected) == 151
    assert [row["path"] for row in data["task_rows"]] == expected
    assert data["cli_navigation_rows_excluded"] == 16
    assert sum(data["counts"].values()) == len(expected)
    assert all(row["audit"]["state"] == "reviewed" and row["audit"]["rationale"] for row in data["task_rows"])


def test_history_does_not_promote_current_acceptance_or_conflate_absence_with_failure():
    data = mapping()
    assert data["historical_statuses_do_not_update_current_support"] is True
    assert "not CUDA acceptance" in data["device_scope"]
    rows = {r["path"]: r for r in data["task_rows"]}
    assert all(row["current_repository_acceptance"] is False for row in rows.values())
    assert rows["examples/train/rlhf/ppo"]["state"] == "partial"
    assert rows["examples/train/optimizer/muon.sh"]["state"] == "blocked"
    assert rows["examples/train/optimizer/muonclip.sh"]["state"] == "complete"
    assert rows["examples/train/grpo/internal/gspo.sh"]["state"] == "no_evidence"
    assert rows["examples/train/embedding"]["state"] == "no_evidence"


def test_later_results_and_independent_legacy_capabilities_are_preserved():
    data = mapping()
    records = {r["id"]: r for r in data["historical_cases"]}
    assert records["orpo-full"]["state"] == "complete"
    assert records["orpo-full"]["correction"]
    assert records["dora-resume"]["state"] == "complete"
    assert records["deepseek-lora"]["state"] == "partial"
    for key in ("ia3-resume", "prompt-resume", "side-crossload", "part-crossload"):
        assert key in data["unmapped_historical_cases"]
        assert records[key]["task_paths"] == []
    assert len(data["historical_cases"]) == 42


def test_each_claim_has_verified_sources_and_explicit_task_ownership():
    data = mapping()
    sources = {s["id"]: s for s in data["sources"]}
    records = {r["id"]: r for r in data["historical_cases"]}
    assert len(sources) == len(data["sources"])
    for s in sources.values():
        assert s["server_verified"] is True
        assert re.fullmatch(r"[0-9a-f]{64}", s["sha256"])
        assert s["path"].startswith(("ascend-state/", "deepseek-state/"))
    for r in records.values():
        assert r["evidence_ids"] and set(r["evidence_ids"]) <= sources.keys()
        assert r["remaining"] and r["model"] and r["source_revision"]
    for row in data["task_rows"]:
        assert set(row["evidence_ids"]) <= sources.keys()
        if row["state"] != "no_evidence":
            assert row["record_ids"] and row["evidence_ids"]
        for rid in row["record_ids"]:
            assert row["path"] in records[rid]["task_paths"]
    assert set(data["unit_test"]["evidence_ids"]) <= sources.keys()


def test_inventory_scope_and_model_metadata_are_not_support_counts():
    scope = mapping()["audit_scope"]
    assert scope["archived_reports"] == scope["server_reports_sha256_matched"] == 4265
    assert scope["total_reports"] == scope["archived_reports"] + scope["extra_reports"]
    assert scope["asset_references_checked"] == scope["asset_references_present"] + scope["asset_references_missing"]
    assert scope["run_directories"] == 1780
    assert scope["code_checkouts"] == 73


def test_only_groups_with_ascend_snapshots_are_exposed_as_ascend_reuse_groups():
    summary = mapping()["retained_asset_summary"]
    assert summary["ascend_source_snapshots"] == 81
    assert summary["all_source_snapshots"] == 475
    assert summary["asset_groups"] == 46
    assert summary["group_script_counts"] == {"reuse-40": 5, "reuse-41": 33, "reuse-42": 11, "reuse-45": 53}


def test_hw00_live_state_and_private_routes_are_not_baked_into_mapping():
    data = mapping()
    assert "live_state" not in data["host_observation"]
    assert data["host_observation"]["credential_material_recorded"] is False
    text = json.dumps(data)
    assert "/home/xinshen" not in text
    assert "192.168." not in text
