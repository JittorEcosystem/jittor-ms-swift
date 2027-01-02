"""Bind the two independent framework trees without promoting a device run."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from unit_recipe import candidate_recipe


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def selection(tmp_path):
    config = json.loads((ROOT / "compatibility.json").read_bytes())
    base = tmp_path / "support"
    base.mkdir()
    for name in ("ascend-unit-public-base-compatibility.json", "ascend-unit-recipe.json",
                 "default-framework-archive.json", "ascend-source-audit/selection-v2.json"):
        (base / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "support" / name, base / name)
    return tmp_path, config


def test_current_selection_has_independent_archive_and_vendor_bytes(selection):
    root, config = selection
    selected, receipt = candidate_recipe(config, "ascend", root)
    review = receipt["public_base_compatibility"]["lock"]
    assert review["schema_version"] == 2
    assert review["public_framework_source_commit"] == config["framework_source_commit"]
    assert selected["framework_source_commit"] == review["vendor_framework_source_commit"]
    assert config["framework_source_commit"] != selected["framework_source_commit"]
    assert review["historical_results_promoted"] is False
    assert review["public_vendor_core_equivalence_claimed"] is False
    assert candidate_recipe(config, "cpu", root) == (config, None)


@pytest.mark.parametrize("fault", [
    "missing", "digest", "claims", "vendor", "parent", "archive", "overlap",
    "changed-file", "traversal", "downgrade", "commit", "missing-archive",
])
def test_selection_rejects_substitution_even_with_updated_file_hash(selection, fault):
    root, config = selection
    lock_path = root / "support/ascend-unit-public-base-compatibility.json"
    lock = json.loads(lock_path.read_bytes())
    source = lock["source_audit"]
    audit_path = root / "support" / source["artifact"]
    audit = json.loads(audit_path.read_bytes())
    if fault == "claims":
        audit["claims"]["historical_results_promoted"] = True
    elif fault == "vendor":
        audit["vendor_source"]["verified_source_sha256"].popitem()
    elif fault == "parent":
        lock["source_review"]["public_framework_parent_commit"] = "a" * 40
    elif fault == "archive":
        audit["public_source"]["archive_sha256"] = "0" * 64
    elif fault == "overlap":
        audit["overlapping_paths"].pop()
    elif fault == "changed-file":
        audit["public_source"]["changed_entries"].popitem()
    elif fault == "traversal":
        source["artifact"] = "../selection-v2.json"
    elif fault == "downgrade":
        lock["schema_version"] = 1
    elif fault == "commit":
        config["framework_source_commit"] = "0" * 40
    elif fault == "missing-archive":
        (root / "support/default-framework-archive.json").unlink()
    audit_path.write_text(json.dumps(audit))
    source["sha256"] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    if fault == "missing":
        audit_path.unlink()
    if fault == "digest":
        source["sha256"] = "a" * 64
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(ValueError):
        candidate_recipe(config, "ascend", root)
