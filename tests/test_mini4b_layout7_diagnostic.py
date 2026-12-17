"""Diagnostic reporting preserves materialization and acceptance boundaries."""
import json
from pathlib import Path

import public_support_report as report

ROOT = Path(__file__).resolve().parents[1]
STEM = "b-mini4b-actual-layout7-diagnostic-20261216"


def diagnostic():
    return json.loads((ROOT / "support/evidence" / (STEM + ".json")).read_text())


def test_actual_layout_packet_keeps_unobserved_values_unknown():
    evidence = diagnostic()
    assert evidence["actual_layout"] == 7
    assert evidence["prior_synthetic_layout"] == 0
    assert evidence["diagnostic_only"] and evidence["inputs_qualified"]
    assert evidence["materialization"]["changes_fusion"]
    assert evidence["materialization"]["roles_without_materialized_storage_before_sync"] == ["V", "bias"]
    for role, values in evidence["physical_fields"].items():
        assert values["raw_NPY_and_layout_audit_pass"] and values["noalias_to_all_originals"]
        assert values["post_sync_original_matches_clone"]
        assert values["original_storage_materialized_before_sync"] == (role not in {"V", "bias"})
        assert values["pre_sync_raw_values_captured"] is False
        assert values["pre_sync_raw_value_bits"] == "UNKNOWN"
    assert not evidence["control_boundary"]["plain_fidelity"]
    assert not evidence["control_boundary"]["unperturbed_kernel_input_claim"]
    assert not evidence["RNG_scope"]["separate_raw_RNG_state_captured"]


def test_diagnostic_does_not_promote_levels_or_publish_private_runtime():
    evidence = diagnostic()
    assert evidence["original_JUnit"]["tests"] == 1
    assert evidence["official_credit"] is False
    assert evidence["new_unique_L1"] == evidence["new_full_nodes"] == 0
    assert not evidence["whole_L2_pass"]
    assert not evidence["model_rootcause_proven"] and not evidence["rootcause_excluded"]
    payload = json.dumps(evidence)
    assert all(forbidden not in payload for forbidden in ("/Users/", "/home/", "/tmp/", "ptr_now", "GPU-"))


def test_bilingual_validation_exposes_only_diagnostic_progress():
    registry, titles, lock = report.inputs()
    for english in (False, True):
        suffix = ".en" if english else ""
        page = report.validation(registry, titles, lock, english)
        assert "270550.0" in page
        assert "UNKNOWN" in page
        assert "../support/evidence/" + STEM + suffix + ".md" in page
        text = (ROOT / "support/evidence" / (STEM + suffix + ".md")).read_text()
        assert "layout7" in text and "270133" in text
