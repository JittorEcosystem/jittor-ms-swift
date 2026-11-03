#!/usr/bin/env python3
"""Build a per-example index of retained Ascend history without changing support claims."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# These links are explicit and intentionally narrow. A missing mapping means that
# this retained index has no confirmed task-specific Ascend record, not that the
# upstream task was never exercised anywhere.
CASE_TASKS = {
    "examples/train/tuners/lora": [
        "ascend-lora-sft-6890",
        "ascend-lora-sft-6912",
        "llama-tiny-peft-resume",
        "qwen3-tiny-sft-convergence-resume",
    ],
    "examples/train/tuners/adapter": ["qwen2-tiny-adapter-public"],
    "examples/train/tuners/llamapro": ["ascend-llamapro-public-training"],
    "examples/train/grpo": ["llama-tiny-grpo-world2"],
    "examples/train/rlhf/orpo.sh": ["llama-tiny-orpo-world2-withdrawn"],
    "examples/train/rlhf/dpo": ["dpo-world2-comparator-fixture-pending"],
    "examples/infer/transformers": [
        "qwen3-tiny-eager-generation",
        "qwen3-tiny-beam2-generation",
        "qwen3-0.6b-cachedecode-r22",
    ],
}

# Only groups that contain Ascend-origin source snapshots are eligible here.
# They are references for reuse, never support-status evidence by themselves.
GROUP_TASKS = {
    "reuse-40": [
        "examples/train/tuners/adapter",
        "examples/train/tuners/ia3",
        "examples/train/tuners/llamapro",
    ],
    "reuse-41": [
        "examples/train/tuners/prompt",
        "examples/train/tuners/part",
        "examples/train/tuners/restuning",
        "examples/train/tuners/side",
    ],
    "reuse-42": [
        "examples/train/tuners/adapter",
        "examples/train/tuners/lora",
        "examples/infer/transformers",
    ],
    "reuse-45": [
        "examples/train/tuners/dora",
        "examples/train/tuners/neftune",
    ],
}


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main() -> None:
    tasks = load("support/tasks.json")
    legacy = load("support/legacy-evidence.json")
    qwen = load("support/legacy-qwen-llama.json")
    catalog = load("examples/legacy/reusable/catalog.json")
    scripts = load("examples/legacy/reusable/scripts.json")

    cases = [c for c in legacy["historical_cases"] + qwen["historical_cases"] if c["backend"] == "ascend"]
    cases.append(
        {
            "id": "ascend-llamapro-public-training",
            "backend": "ascend",
            "kind": "historical_public_training_partial",
            "source": "artifacts/cuda-adaptation-board/history/sources/ascend-current-matrix.md#LLaMAPro",
            "summary": "公开 Swift 单 NPU 三步训练及梯度、更新、参数对拍；恢复、多卡、性能未覆盖。",
            "limitations": ["历史设备为 Ascend；不是当前 CUDA 或当前 hw00 验收。", "公开恢复、optimizer/RNG 跨侧对拍、多卡与性能未覆盖。"],
        }
    )
    by_id = {c["id"]: c for c in cases}

    groups_with_ascend = {
        group_id
        for script in scripts["scripts"]
        if script["origin_device"] == "ascend"
        for group_id in script["asset_groups"]
    }

    rows = []
    for path, name in tasks.items():
        if not path.startswith("examples/"):
            continue
        linked_cases = [by_id[case_id] for case_id in CASE_TASKS.get(path, []) if case_id in by_id]
        related_groups = [
            group_id for group_id in GROUP_TASKS
            if group_id in groups_with_ascend and path in GROUP_TASKS[group_id]
        ]
        if linked_cases:
            status = "historical_evidence"
        elif related_groups:
            status = "reusable_source_only"
        else:
            status = "no_confirmed_task_match"
        rows.append({
            "path": path,
            "name": name,
            "history_status": status,
            "historical_cases": [c["id"] for c in linked_cases],
            "reusable_groups": related_groups,
            "note": (
                "历史结果保留原设备、源码和配置，不构成当前仓/当前 hw00 验收。"
                if linked_cases else
                "已收录资产可能可复用；没有本索引确认的该任务 Ascend 运行结论。"
                if related_groups else
                "此索引未找到可绑定到该任务的 Ascend 历史记录；不代表其他未归档位置不存在。"
            ),
        })

    out = {
        "schema_version": 1,
        "generated_from": [
            "support/tasks.json",
            "support/legacy-evidence.json",
            "support/legacy-qwen-llama.json",
            "examples/legacy/reusable/catalog.json",
            "examples/legacy/reusable/scripts.json",
        ],
        "official_example_task_count": len(rows),
        "cli_navigation_rows_excluded": sum(k.startswith("swift/") for k in tasks),
        "historical_statuses_do_not_update_current_support": True,
        "device_scope": "Ascend historical evidence. It is not CUDA acceptance and does not imply current cscg-hw00 availability.",
        "retained_asset_summary": {
            "asset_groups": catalog["group_count"],
            "all_source_snapshots": scripts["total"],
            "ascend_source_snapshots": scripts["counts_by_origin"]["ascend"],
            "groups_with_ascend_source": sorted(groups_with_ascend),
            "group_script_counts": {
                group_id: sum(
                    1 for script in scripts["scripts"]
                    if script["origin_device"] == "ascend" and group_id in script["asset_groups"]
                )
                for group_id in sorted(groups_with_ascend)
            },
        },
        "task_rows": rows,
        "historical_cases": cases,
        "host_observation": {
            "configured_alias": "cscg-hw00",
            "credential_material_recorded": False,
            "local_history_note": "The only explicit cscg-hw00 execution record found was an accidental login-node core compile that was interrupted before tests; no pass is claimed. Most retained public Ascend runs name cscg-hw01.",
        },
    }
    destination = ROOT / "support/legacy-ascend-task-map.json"
    destination.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}: {len(rows)} example tasks, {len(cases)} Ascend case records")


if __name__ == "__main__":
    main()
