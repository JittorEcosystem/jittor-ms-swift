"""Historical reuse preserves source integrity and never grants device support."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text())


def test_reuse_sources_are_exact_inert_snapshots_and_all_are_bound():
    manifest = load("examples/legacy/ascend-direct-reuse/manifest.json")
    plan = load("support/ascend-direct-reuse.json")
    scripts = {s["id"]: s for s in manifest["scripts"]}
    groups = {d["id"]: d for d in plan["decisions"]}
    assert len(scripts) == manifest["source_count"] == 52
    for sid, source in scripts.items():
        path = ROOT / source["path"]
        assert path.suffix == ".source" and not path.stat().st_mode & 0o111
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == source["sha256"]
        assert len(content) == source["bytes"]
        assert source["reuse_groups"]
        for group in source["reuse_groups"]:
            assert sid in groups[group]["script_ids"]
    for group, decision in groups.items():
        assert decision["script_ids"]
        for sid in decision["script_ids"]:
            assert group in scripts[sid]["reuse_groups"]
    stored = list((ROOT / "examples/legacy/ascend-direct-reuse/sources").glob("*.source"))
    assert len(stored) == manifest["new_unique_snapshots"] == 51
    assert {p.relative_to(ROOT).as_posix() for p in stored} == {s["path"] for s in scripts.values()}


def test_reuse_ownership_is_explicit_and_does_not_inherit_parent_claims():
    plan = load("support/ascend-direct-reuse.json")
    review = load("support/legacy-ascend-review.json")
    records = {r["id"]: r for r in review["records"]}
    sources = {s["id"]: s for s in plan["sources"]}
    assert len(plan["decisions"]) == 8
    paths = set()
    for d in plan["decisions"]:
        expected = {p for rid in d["record_ids"] for p in records[rid]["task_paths"]}
        assert set(d["task_paths"]) == expected
        paths.update(expected)
        assert set(d["source_ids"]) <= sources.keys()
        assert d["current_repository_acceptance"] is False
        assert d["existing_scope"] and d["remaining_boundary"]
    assert len(paths) == 19
    assert "examples/train/optimizer/muon.sh" not in paths
    assert "examples/infer/vllm" not in paths
    mapped = load("support/legacy-ascend-task-map.json")
    decisions = plan["decisions"] + plan["artifact_reuse"]
    for row in mapped["task_rows"]:
        assert row["reuse_decision_ids"] == [d["id"] for d in decisions if row["path"] in d["task_paths"]]
        assert row["current_repository_acceptance"] is False


def test_missing_history_and_export_only_evidence_remain_separate():
    plan = load("support/ascend-direct-reuse.json")
    assert plan["current_repository_acceptance"] is False
    assert plan["historical_counts_are_provisional"] is True
    assert plan["collection_limit"]["missing_original_entries"] == 646
    assert plan["collection_limit"]["other_backups_available"] is False
    ollama, = plan["artifact_reuse"]
    assert ollama["task_paths"] == ["examples/export/ollama.sh"]
    assert ollama["evidence_level"] == "export log and inventory metadata only"
    assert ollama["current_repository_acceptance"] is False
    fp16 = next(d for d in plan["decisions"] if d["id"] == "direct-reuse-7")
    assert fp16["required_core_revisions"]["overlay"] == "f7d97aa7e5851f315132011cf92d58b8a2515160"
