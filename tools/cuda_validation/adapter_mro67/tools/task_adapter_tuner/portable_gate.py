"""Host-only file and assertion gate for the downstream Adapter publication port."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("portable-source-manifest.json")
TEST = ROOT / "tests/test_adapter_tuner_cuda_integration.py"
WORKER = Path(__file__).with_name("worker.py")
RUNNER = ROOT / "run_activation_cuda.sh"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assertions(test, worker, runner):
    required_test = (
        'np.testing.assert_allclose(before["active"], after["active"], atol=1e-5, rtol=1e-5)',
        'assert saved["pid"] != loaded["pid"]',
        'assert saved["adapter_hash_before"] == loaded["adapter_hash_before"]',
        'assert saved["base_hash_before"] == loaded["base_hash_before"]',
        'assert report["model_devices"] == ["cuda:0"]',
        'assert report["fallback_after"] == report["fallback_before"] == report["fallback_at_exit"]',
    )
    required_worker = (
        'assert digest(model_file) == "9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad"',
        'assert digest(old_file) == "3ba5fa3d0b739b12a2842f0de6977575391ea71793be74de38d4c4a2d678036c"',
        'assert len(expected) == 96',
        'assert len(adapter_params) == 96',
        'assert all(p.device.type == "cuda" and p.dtype == torch.float32 for p in model.parameters())',
        'np.testing.assert_allclose(arrays["base"], arrays["deactivated"], atol=1e-5, rtol=1e-5)',
        'np.testing.assert_allclose(arrays["active"], arrays["reactivated"], atol=1e-5, rtol=1e-5)',
        'assert report["fallback_after"] == report["fallback_before"]',
    )
    required_runner = (
        'flock -n 9',
        'test ! -e "$ADAPTER_OUTPUT_ROOT" && test ! -e "$ADAPTER_CACHE_ROOT"',
        'ADAPTER_EXPECTED_JIT_KEY',
        'test -d "$JITTOR_HOME/$ADAPTER_EXPECTED_JIT_KEY"',
        'test -n "${SLURMD_NODENAME:-}"',
        'sleep 300',
        'hold_end=%s',
        'for i in {1..8}',
        '--junitxml="$ADAPTER_OUTPUT_ROOT/junit-$index.xml"',
    )
    assert all(part in test for part in required_test)
    assert all(part in worker for part in required_worker)
    assert all(part in runner for part in required_runner)
    assert runner.index('export CUBLAS_WORKSPACE_CONFIG=:4096:8') < runner.index('bootstrap.stdout')
    assert runner.count('-m pytest -q -s') == 1
    assert '/home/' not in runner and '/home/' not in test and '/home/' not in worker


def check():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["baseline"] == "portable Adapter downstream activation port"
    assert manifest["source_test_sha256"] == "d95cda0f268c6fca50436f80a69d1ecc053af4ad563d3e22b60d0b23567faf58"
    assert manifest["files_sha256"]
    for name, expected in manifest["files_sha256"].items():
        assert sha(ROOT / name) == expected, name
    assertions(TEST.read_text(), WORKER.read_text(), RUNNER.read_text())
    return len(manifest["files_sha256"])


def receipt(junit_xml, save_json, reload_json):
    root = ET.parse(junit_xml).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    assert root.tag in ("testsuite", "testsuites") and len(suites) == 1
    suite = suites[0]
    assert [int(suite.get(name, -1)) for name in ("tests", "failures", "errors", "skipped")] == [1, 0, 0, 0]
    cases = list(suite.findall("testcase"))
    assert len(cases) == 1 and cases[0].get("name") == "test_qwen2_adapter_activation_and_saved_state_reuse"
    save, reload = json.loads(Path(save_json).read_text()), json.loads(Path(reload_json).read_text())
    assert save["status"] == reload["status"] == "passed"
    assert save["phase"] == "save" and reload["phase"] == "reload"
    assert save["backend"] == reload["backend"] == "jittor"
    assert save["pid"] != reload["pid"]
    assert save["model_devices"] == reload["model_devices"] == ["cuda:0"]
    assert save["base_hash_before"] == reload["base_hash_before"]
    assert save["adapter_hash_before"] == reload["adapter_hash_before"]
    assert len(save["base_hash_before"]) == 290
    assert len(save["adapter_hash_before"]) == 96
    for report in (save, reload):
        assert report["fallback_before"] == report["fallback_after"] == report["fallback_at_exit"] == 0
    return {"tests": 1, "failed": 0, "skipped": 0, "fallback": 0}


def selftest():
    test, worker, runner = TEST.read_text(), WORKER.read_text(), RUNNER.read_text()
    assertions(test, worker, runner)
    negatives = (
        (test.replace('atol=1e-5, rtol=1e-5', 'atol=1e-4, rtol=1e-4'), worker, runner),
        (test.replace('assert saved["pid"] != loaded["pid"]', ''), worker, runner),
        (test.replace('assert report["model_devices"] == ["cuda:0"]', ''), worker, runner),
        (test.replace('assert report["fallback_after"] == report["fallback_before"] == report["fallback_at_exit"]', ''), worker, runner),
        (test, worker.replace('assert len(expected) == 96', ''), runner),
        (test, worker.replace('assert len(adapter_params) == 96', ''), runner),
        (test, worker.replace('assert report["fallback_after"] == report["fallback_before"]', ''), runner),
        (test, worker, runner.replace('flock -n 9', 'true')),
        (test, worker, runner.replace('test -d "$JITTOR_HOME/$ADAPTER_EXPECTED_JIT_KEY"', 'true')),
        (test, worker, runner.replace('sleep 300', 'sleep 0')),
        (test, worker, runner.replace('hold_end=%s', 'hold_missing=%s')),
        (test, worker, runner.replace('test ! -e "$ADAPTER_OUTPUT_ROOT" && test ! -e "$ADAPTER_CACHE_ROOT"', 'true')),
    )
    for case in negatives:
        try:
            assertions(*case)
        except (AssertionError, ValueError):
            pass
        else:
            raise AssertionError("unsafe mutation accepted")
    return len(negatives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--junit")
    parser.add_argument("--save")
    parser.add_argument("--reload")
    args = parser.parse_args()
    if args.junit:
        assert args.save and args.reload
        print(json.dumps(receipt(args.junit, args.save, args.reload)))
    else:
        print(json.dumps({"checked_files": check(), "positive": 1, "negative": selftest()}))
