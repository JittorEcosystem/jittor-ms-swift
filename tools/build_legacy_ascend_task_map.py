#!/usr/bin/env python3
"""Render reviewed Ascend history in official task order, without granting support."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def build():
    tasks = load("support/tasks.json")
    review = load("support/legacy-ascend-review.json")
    catalog = load("examples/legacy/reusable/catalog.json")
    scripts = load("examples/legacy/reusable/scripts.json")
    reuse = load("support/ascend-direct-reuse.json")
    reuse_by_path = {}
    for decision in reuse["decisions"] + reuse["artifact_reuse"]:
        if decision["current_repository_acceptance"] is not False:
            raise ValueError("Reuse cannot grant current acceptance")
        for path in decision["task_paths"]:
            if path not in tasks or not path.startswith("examples/"):
                raise ValueError(f"Invented reuse task: {path}")
            reuse_by_path.setdefault(path, []).append(decision["id"])
    expected = [path for path in tasks if path.startswith("examples/")]
    rows_by_path = {row["path"]: row for row in review["task_reviews"]}
    if len(rows_by_path) != len(review["task_reviews"]) or set(rows_by_path) != set(expected):
        raise ValueError("Every official task needs exactly one explicit review")
    sources = {source["id"]: source for source in review["sources"]}
    records = {record["id"]: record for record in review["records"]}
    for record in records.values():
        if not record["evidence_ids"] or not set(record["evidence_ids"]) <= sources.keys():
            raise ValueError(f"Missing source evidence for {record['id']}")
        if not set(record["task_paths"]) <= set(expected):
            raise ValueError(f"Invented task for {record['id']}")
    rows = []
    for path in expected:
        row = dict(rows_by_path[path], name=tasks[path])
        if row["state"] not in review["status_meanings"] or row["audit"]["state"] != "reviewed":
            raise ValueError(f"Unreviewed task: {path}")
        if row["state"] != "no_evidence" and not row["record_ids"]:
            raise ValueError(f"Evidence-free conclusion: {path}")
        if row["current_repository_acceptance"] is not False:
            raise ValueError("Historical review cannot grant current acceptance")
        for record_id in row["record_ids"]:
            if path not in records[record_id]["task_paths"]:
                raise ValueError(f"Incorrect source ownership: {path}")
        row["history_status"] = row["state"]
        row["reuse_decision_ids"] = reuse_by_path.get(path, [])
        rows.append(row)
    counts = dict(Counter(row["state"] for row in rows))
    if counts != review["counts"]:
        raise ValueError("Reviewed totals are inconsistent")
    groups = sorted({group for script in scripts["scripts"]
                     if script["origin_device"] == "ascend" for group in script["asset_groups"]})
    return {
        "schema_version": 3,
        "generated_from": ["support/tasks.json", "support/legacy-ascend-review.json",
                           "examples/legacy/reusable/catalog.json", "examples/legacy/reusable/scripts.json",
                           "support/ascend-direct-reuse.json"],
        "historical_counts_are_provisional": reuse["historical_counts_are_provisional"],
        "direct_reuse": reuse,
        "official_example_task_count": len(rows),
        "cli_navigation_rows_excluded": sum(path.startswith("swift/") for path in tasks),
        "historical_statuses_do_not_update_current_support": True,
        "device_scope": "Ascend historical configurations; not CUDA acceptance or current repository acceptance.",
        "audited_at": review["audited_at"],
        "audit_scope": review["scope"],
        "status_meanings": review["status_meanings"],
        "counts": counts,
        "unit_test": review["unit_test"],
        "retained_asset_summary": {
            "asset_groups": catalog["group_count"],
            "all_source_snapshots": scripts["total"],
            "ascend_source_snapshots": scripts["counts_by_origin"]["ascend"],
            "groups_with_ascend_source": groups,
            "group_script_counts": {
                group: sum(script["origin_device"] == "ascend" and group in script["asset_groups"]
                           for script in scripts["scripts"]) for group in groups
            },
        },
        "task_rows": rows,
        "historical_cases": review["records"],
        "sources": review["sources"],
        "unmapped_historical_cases": [r["id"] for r in review["records"] if not r["task_paths"]],
        "host_observation": {
            "configured_alias": "cscg-hw00",
            "credential_material_recorded": False,
            "note": "Read-only inventory is separate from original execution host and live resource availability.",
        },
    }


def main():
    out = build()
    destination = ROOT / "support/legacy-ascend-task-map.json"
    destination.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {destination}: {len(out['task_rows'])} tasks; {out['counts']}")


if __name__ == "__main__":
    main()
