"""Host contracts for conservative observations; fixtures grant no device support."""
import hashlib
import _thread
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from unit_evidence import NodeEvidence


class FixtureTensor:
    """A synthetic backend object for testing the observer, never runtime evidence."""

    def __init__(self, device="cpu", location="cpu", backend="cpu", pointer=17):
        self.device = device
        self.dtype = "float32"
        self.shape = (2,)
        self.requires_grad = False
        self._location, self._backend, self._pointer = location, backend, pointer

    def numel(self):
        return 2

    def location(self):
        return self._location

    def untyped_storage(self):
        return SimpleNamespace(device=self.device)

    def data_ptr(self):
        return self._pointer


def fixture_backend(candidate=False):
    torch = SimpleNamespace(Tensor=FixtureTensor)
    if not candidate:
        return torch, None
    jt = SimpleNamespace(Var=FixtureTensor,
                         core=SimpleNamespace(dispatch_context=lambda values: (values[0]._backend, 0)))
    return torch, jt


def source_fixture(tmp_path, body):
    root = tmp_path / "official"
    path = root / "tests" / "test_observed.py"
    path.parent.mkdir(parents=True)
    path.write_text("def test_case():\n" + "\n".join("    " + line for line in body.splitlines()) + "\n", encoding="utf-8")
    namespace = {"FixtureTensor": FixtureTensor, "threading": threading, "_thread": _thread,
                 "subprocess": subprocess, "sys": sys}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return root, path, namespace["test_case"]


def observe(tmp_path, body, *, platform="cpu", candidate=False, reports=True):
    root, path, workload = source_fixture(tmp_path, body)
    torch, jt = fixture_backend(candidate)
    observer = NodeEvidence(torch, jt, platform, tmp_path / "traces", root)
    nodeid = "tests/test_observed.py::test_case"
    observer.start(nodeid)
    workload()
    lifecycle = [{"nodeid": nodeid, "when": when, "outcome": "passed"} for when in ("setup", "call", "teardown")] if reports else None
    result = observer.finish(nodeid, lifecycle)
    return result, observer, path


def raw(record):
    return [json.loads(line) for line in Path(record["trace_path"]).read_text(encoding="utf-8").splitlines()]


def test_no_probe_or_host_only_node_can_grant_device_placement(tmp_path):
    record, _, _ = observe(tmp_path, "answer = 2 + 2\nassert answer == 4", platform="ascend")
    assert record["tensor_observations"] == record["tensors_observed"] == 0
    assert record["lifecycle_complete"] is True
    assert record["host_only_or_no_qualifying_tensor"] is True
    assert record["placement_eligible"] is record["device_pass_eligible"] is False
    assert [r["event"] for r in raw(record)].count("tensor_observation") == 0


def test_trace_binds_actual_locals_source_lifecycle_and_complete_hash(tmp_path):
    record, observer, path = observe(tmp_path, "x = FixtureTensor()\ny = {'nested': [x]}\nassert y['nested'][0] is x")
    assert record["tensors_observed"] > 0
    assert record["worker_scope"] == "single_process"
    assert record["device_pass_eligible"] is True
    assert record["source_sha256"][str(path.resolve())] == hashlib.sha256(path.read_bytes()).hexdigest()
    trace = Path(record["trace_path"])
    assert record["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    rows = raw(record)
    assert record["trace_events"] == len(rows)
    assert rows[0]["event"] == "node_start" and rows[-1]["event"] == "node_finish"
    assert sum(r["event"] == "tensor_observation" for r in rows) == record["tensor_observations"]
    assert observer.placements["tests/test_observed.py::test_case"] == record
    assert all(r["pid"] == record["pid"] for r in rows)


def test_candidate_acl_requires_var_physical_residency_and_real_dispatch(tmp_path):
    record, _, _ = observe(tmp_path, "x = FixtureTensor('npu:0', 'device', 'acl')\nassert x.numel() == 2",
                           platform="ascend", candidate=True)
    tensors = [r for r in raw(record) if r["event"] == "tensor_observation"]
    assert record["tensors_observed"] > 0
    assert tensors and all(t["candidate_var"] for t in tensors)
    assert all(t["physical_location"] == "device" and t["dispatch_backend"] == "acl" for t in tensors)


@pytest.mark.parametrize("location,backend", [("none", "acl"), ("cpu", "acl"), ("device", "cuda"), ("device", "acl_legacy")])
def test_logical_npu_label_without_physical_acl_is_not_evidence(tmp_path, location, backend):
    record, _, _ = observe(tmp_path, f"x = FixtureTensor('npu:0', {location!r}, {backend!r})\nassert x.numel() == 2",
                           platform="ascend", candidate=True)
    assert record["tensor_observations"] > 0 and record["tensors_observed"] == 0
    assert record["placement_eligible"] is False


def test_cpu_to_npu_boundary_is_recorded_without_rejecting_host_preprocessing(tmp_path):
    record, _, _ = observe(tmp_path,
                           "host = FixtureTensor()\ndevice = FixtureTensor('npu:0', 'device', 'acl')\nassert host is not device",
                           platform="ascend", candidate=True)
    assert set(record["observed_devices"]) == {"cpu", "npu:0"}
    assert record["tensors_observed"] > 0 and record["placement_eligible"] is True
    assert record["observation_errors"] == []


def test_candidate_wrong_tensor_identity_is_rejected_before_observation(tmp_path):
    torch = SimpleNamespace(Tensor=FixtureTensor)
    jt = SimpleNamespace(Var=type("DifferentVar", (), {}))
    with pytest.raises(ValueError, match="not owned"):
        NodeEvidence(torch, jt, "ascend", tmp_path / "trace", tmp_path / "tests")


def test_missing_lifecycle_never_grants_pass(tmp_path):
    record, _, _ = observe(tmp_path, "x = FixtureTensor()\nassert x.numel() == 2", reports=False)
    assert record["placement_eligible"] is True
    assert record["lifecycle_complete"] is record["device_pass_eligible"] is False


def test_changed_source_is_a_recorded_evidence_failure(tmp_path):
    root, path, workload = source_fixture(tmp_path, "x = FixtureTensor()\nassert x.numel() == 2")
    torch, jt = fixture_backend()
    observer = NodeEvidence(torch, jt, "cpu", tmp_path / "traces", root)
    nodeid = "tests/test_observed.py::test_case"
    observer.start(nodeid)
    workload()
    path.write_text("changed\n", encoding="utf-8")
    record = observer.finish(nodeid)
    assert record["placement_eligible"] is False
    assert any(error["error_type"] == "SourceChanged" for error in record["observation_errors"])


def test_subprocess_and_thread_scope_are_not_reported_as_single_process(tmp_path):
    record, _, _ = observe(tmp_path,
                           "thread = threading.Thread(target=lambda: None)\nthread.start()\nthread.join()\nsubprocess.run([sys.executable, '-c', 'pass'], check=True)\nx = FixtureTensor()\nassert x.numel() == 2")
    assert record["worker_scope"] == "unobserved_workers"
    assert "subprocess.Popen" in record["spawn_events"]
    assert len(record["threads"]) > 1
    assert record["placement_eligible"] is False


def test_node_trace_refuses_overwrite_or_escape(tmp_path):
    root, _, workload = source_fixture(tmp_path, "answer = 4\nassert answer == 4")
    torch, jt = fixture_backend()
    observer = NodeEvidence(torch, jt, "cpu", tmp_path / "traces", root)
    with pytest.raises(ValueError, match="contained"):
        observer.start("../outside.py::test_case")
    nodeid = "tests/test_observed.py::test_case"
    observer.start(nodeid)
    workload()
    observer.finish(nodeid)
    with pytest.raises(ValueError, match="overwritten"):
        observer.start(nodeid)
    with pytest.raises(ValueError, match="outside"):
        NodeEvidence(torch, jt, "cpu", root / "traces", root)


def test_existing_profiler_is_restored_and_still_receives_events(tmp_path):
    calls = []
    previous = sys.getprofile()

    def tracker(frame, event, arg):
        if frame.f_code.co_name == "test_case":
            calls.append(event)

    sys.setprofile(tracker)
    try:
        record, _, _ = observe(tmp_path, "x = FixtureTensor()\nassert x.numel() == 2")
        assert sys.getprofile() is tracker
        assert "call" in calls and "return" in calls
        assert "no tensor evaluation" in record["synchronization"]
    finally:
        sys.setprofile(previous)


def test_metadata_failure_is_preserved_and_cannot_grant_placement(tmp_path, monkeypatch):
    def unavailable(self):
        raise RuntimeError("physical location unavailable")

    monkeypatch.setattr(FixtureTensor, "location", unavailable)
    record, _, _ = observe(tmp_path, "x = FixtureTensor('npu:0', 'device', 'acl')",
                           platform="ascend", candidate=True)
    assert record["tensors_observed"] == 0
    assert record["placement_eligible"] is False
    assert any(error["error_type"] == "RuntimeError" and "unavailable" in error["message"] for error in record["observation_errors"])
    assert any(row["event"] == "observation_error" for row in raw(record))


def test_zero_element_tensor_is_not_device_computation_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(FixtureTensor, "numel", lambda self: 0)
    record, _, _ = observe(tmp_path, "x = FixtureTensor('npu:0', 'device', 'acl')",
                           platform="ascend", candidate=True)
    assert record["tensor_observations"] > 0
    assert record["tensors_observed"] == 0 and record["placement_eligible"] is False


def test_worker_running_past_teardown_cannot_write_after_trace_finish(tmp_path):
    root, _, workload = source_fixture(tmp_path,
                                       "released = threading.Event()\nthread = threading.Thread(target=released.wait)\nthread.start()\nx = FixtureTensor()\nreturn released, thread")
    torch, jt = fixture_backend()
    observer = NodeEvidence(torch, jt, "cpu", tmp_path / "traces", root)
    nodeid = "tests/test_observed.py::test_case"
    observer.start(nodeid)
    released, worker = workload()
    try:
        record = observer.finish(nodeid)
        digest = record["trace_sha256"]
    finally:
        released.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert record["worker_scope"] == "unobserved_workers"
    assert record["placement_eligible"] is False
    assert hashlib.sha256(Path(record["trace_path"]).read_bytes()).hexdigest() == digest


def test_raw_thread_launch_is_retained_even_if_it_finishes_before_teardown(tmp_path):
    record, _, _ = observe(tmp_path,
                           "done = threading.Event()\n_thread.start_new_thread(done.set, ())\nassert done.wait(5)\nx = FixtureTensor()")
    assert record["thread_spawn_events"] > 0
    assert record["worker_scope"] == "unobserved_workers"
    assert record["placement_eligible"] is False


@pytest.mark.parametrize("change", ["sys.setprofile(None)", "threading.setprofile(None)"])
def test_replaced_profile_cannot_grant_placement(tmp_path, change):
    record, _, _ = observe(tmp_path, "x = FixtureTensor()\n" + change)
    assert record["tensors_observed"] == 0
    assert record["placement_eligible"] is False
    assert record["worker_scope"] == "unobserved_workers"
    assert any("ProfilerReplaced" in error["error_type"] for error in record["observation_errors"])


def test_repeated_events_keep_all_tensor_observations_without_repeated_filesystem_resolution(tmp_path, monkeypatch):
    root, path, workload = source_fixture(tmp_path, "x = FixtureTensor()\nfor _ in range(40):\n    assert len(x.shape) == 1")
    original = Path.resolve
    resolutions = []
    def tracked(value, *args, **kwargs):
        if str(value) == str(path):
            resolutions.append(str(value))
        return original(value, *args, **kwargs)
    monkeypatch.setattr(Path, 'resolve', tracked)
    torch, jt = fixture_backend()
    observer = NodeEvidence(torch, jt, 'cpu', tmp_path/'traces', root)
    node = 'tests/test_observed.py::test_case'
    observer.start(node)
    workload()
    record = observer.finish(node)
    assert record['tensor_observations'] >= 40
    assert len(resolutions) <= 5
    assert not record['observation_errors']


def test_cached_source_path_cannot_hide_rebinding(tmp_path, monkeypatch):
    root, path, workload = source_fixture(tmp_path, 'x = FixtureTensor()')
    torch, jt = fixture_backend()
    observer = NodeEvidence(torch, jt, 'cpu', tmp_path/'traces', root)
    node = 'tests/test_observed.py::test_case'
    observer.start(node)
    workload()
    original = Path.resolve
    changed = tmp_path/'different-source.py'
    changed.write_bytes(path.read_bytes())
    def rebound(value, *args, **kwargs):
        return original(changed if str(value) == str(path) else value, *args, **kwargs)
    monkeypatch.setattr(Path, 'resolve', rebound)
    record = observer.finish(node)
    assert record['placement_eligible'] is False
    assert any(error['error_type'] == 'SourcePathChanged' for error in record['observation_errors'])


def test_large_import_metadata_retains_late_tensor_mutations_and_scalar_subclasses(tmp_path):
    torch,jt=fixture_backend()
    observer=NodeEvidence(torch,jt,'cpu',tmp_path/'traces',tmp_path/'official')
    lines=['metadata source line']*10000
    first,second,third=FixtureTensor(),FixtureTensor(),FixtureTensor()
    class TextPayload(str):
        __module__='swift.fixture'
    payload=TextPayload('metadata with tensor state')
    payload.tensor=third
    root={'lines':lines,'nested':[first,payload]}
    root['cycle']=root
    assert {id(value) for value in observer._walk(root)}=={id(first),id(third)}
    lines[-1]=second
    assert {id(value) for value in observer._walk(root)}=={id(first),id(second),id(third)}
    lines[-1]='metadata restored'
    assert {id(value) for value in observer._walk(root)}=={id(first),id(third)}


def test_metadata_scalars_do_not_enter_attribute_or_backend_inspection(tmp_path,monkeypatch):
    torch,jt=fixture_backend()
    observer=NodeEvidence(torch,jt,'cpu',tmp_path/'traces',tmp_path/'official')
    original=observer._object_values
    inspected=[]
    def tracked(value):
        inspected.append(type(value))
        return original(value)
    monkeypatch.setattr(observer,'_object_values',tracked)
    assert list(observer._walk(['source']*10000+[None,1,2.,True,b'bytes']))==[]
    assert inspected==[list]
