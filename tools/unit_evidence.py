"""Observe test-owned tensors without changing test code or tensor computation.

The profiler records Python-visible tensor locals and returns in test/framework
frames. It does not create a probe, force evaluation/synchronization, transfer a
tensor, or claim to observe opaque C++ temporaries or uninstrumented workers.
Every observation is retained in an external JSONL trace; counts are observation
counts, not unique allocations. Backend/source/oracle/numerical checks remain
the runner's responsibility in addition to these placement records.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
import unittest
import weakref

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


ROOT = Path(__file__).resolve().parents[1]
_ACTIVE = weakref.WeakSet()
_AUDIT_INSTALLED = False
_SPAWN_EVENTS = frozenset(("subprocess.Popen", "os.fork", "os.forkpty", "os.posix_spawn"))
_FRAME_MODULES = ("torch", "swift", "jittor", "transformers", "peft", "accelerate")
_METADATA_ERRORS = (AttributeError, RuntimeError, TypeError, ValueError, OverflowError)
# Exact builtins cannot contain tensor attributes. Subclasses remain eligible:
# a string/int subclass may have a framework-owned __dict__ with tensor state.
_ATOMIC_TYPES = frozenset((str, bytes, bytearray, int, float, complex, bool, type(None)))
# Bound the I/O buffer, never the trace or observation count. Lifecycle records
# are explicitly flushed so partial runs retain their completed phases.
_TRACE_BUFFER_BYTES = 64 * 1024
_FLUSH_EVENTS = frozenset(("node_start", "lifecycle", "node_finish", "observation_error"))
TEST_FRAME_SCOPE = "test_frames"
LIFECYCLE_SCOPE = "lifecycle"


def _under(path, root):
    return path == root or root in path.parents


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit(event, args):
    if event in _SPAWN_EVENTS:
        for observer in tuple(_ACTIVE):
            observer._spawn(event)


def _install_audit():
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_audit)
        _AUDIT_INSTALLED = True


def _children():
    """Read Linux's direct-child inventory; do not import or alter a runtime."""
    path = Path("/proc") / str(os.getpid()) / "task" / str(os.getpid()) / "children"
    if path.is_file():
        return {int(value) for value in path.read_text(encoding="ascii").split()}
    return set()


def _serialize_trace_row(row):
    # The measurement itself still comes from the original observer on every
    # callback. Only tensor-row JSON whitespace changes on the fast path.
    if _orjson is not None and row.get("event") == "tensor_observation":
        try:
            return _orjson.dumps(row, option=_orjson.OPT_SORT_KEYS | _orjson.OPT_APPEND_NEWLINE)
        except _orjson.JSONEncodeError:
            pass
    return (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


class NodeEvidence:
    """Collect one node at a time around its complete pytest lifecycle.

    ``test_root`` is the external pytest working directory containing ``tests``;
    passing that ``tests`` directory itself is also accepted. ``trace_root``
    must be outside both the integration checkout and the copied test tree.

    Call ``start(nodeid)`` before setup, ``record_lifecycle`` for each report,
    then ``finish(nodeid)`` after teardown. ``placements[nodeid]`` is populated
    even for nodes that observed no tensors. A host-only success is never
    converted into positive device placement evidence.
    """

    def __init__(self, torch, jt, device, trace_root, test_root, *, test_frames_only=False, lifecycle_only=False):
        if device not in ("cpu", "cuda", "rocm", "ascend", "npu"):
            raise ValueError("Unknown evidence platform: " + str(device))
        if not isinstance(getattr(torch, "Tensor", None), type):
            raise ValueError("The actual backend Tensor type is required")
        if jt is not None and not issubclass(torch.Tensor, jt.Var):
            raise ValueError("Candidate torch.Tensor is not owned by Jittor Var")
        self.torch, self.jt = torch, jt
        self.device = "ascend" if device == "npu" else device
        self.tensor_kind = {"ascend": "npu", "rocm": "cuda"}.get(self.device, self.device)
        self._expected_backend = "acl" if self.device == "ascend" else self.device
        self._expected_location = "cpu" if self.device == "cpu" else "device"
        self.trace_root = Path(trace_root).expanduser().resolve()
        self.test_root = Path(test_root).expanduser().resolve()
        self._test_frames_only = test_frames_only
        self._lifecycle_only = lifecycle_only
        if test_frames_only and lifecycle_only:
            raise ValueError("Choose one observation scope")
        self._tensor_trace_scope = (LIFECYCLE_SCOPE if lifecycle_only else TEST_FRAME_SCOPE if test_frames_only else None)
        if _under(self.trace_root, ROOT) or _under(self.trace_root, self.test_root):
            raise ValueError("Raw traces must remain outside the source and test trees")
        self.placements = {}
        self._node = None
        self._capturing = False
        self._lock = threading.RLock()
        self._owner_pid = os.getpid()
        self._profile_callback = self._profile
        self._test_frame_callback = self._profile_test_frame
        self._resolved_paths = {}
        self._initializer_source_eligibility = {}
        self._frame_eligibility = {}

    def _source(self, nodeid):
        relative = Path(nodeid.split("::", 1)[0].replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Only contained official test node paths are accepted")
        path = self.test_root / relative
        if not path.is_file() and self.test_root.name == "tests" and relative.parts[:1] == ("tests",):
            path = self.test_root.joinpath(*relative.parts[1:])
        path = path.resolve()
        if not _under(path, self.test_root) or not path.is_file():
            raise ValueError("Missing contained official test source: " + nodeid)
        return path

    def _write(self, event, **payload):
        row = {"event": event, "nodeid": self._node, "pid": os.getpid(),
               "thread_id": threading.get_ident(), "time_ns": time.monotonic_ns(), **payload}
        # No line/observation cap: raw data are complete for the stated profiler.
        with self._lock:
            if self._trace_error is not None:
                raise RuntimeError("Node trace previously failed") from self._trace_error
            try:
                line = _serialize_trace_row(row)
                if self._stream.write(line) != len(line):
                    raise OSError("Incomplete node trace write")
                if event in _FLUSH_EVENTS:
                    self._stream.flush()
                self._events += 1
            except BaseException as error:
                # CPython may disable a profiler after a callback exception.
                # Keep a permanent error so finish cannot publish that trace.
                self._trace_error = error
                self._capturing = False
                raise

    def _close_trace(self):
        """Attempt both operations; either failure prevents a receipt."""
        try:
            self._stream.flush()
        finally:
            self._stream.close()

    def start(self, nodeid):
        if self._node is not None or any(observer._node is not None for observer in tuple(_ACTIVE)):
            raise RuntimeError("A node evidence observer is already active in this process")
        if nodeid in self.placements:
            raise ValueError("A node trace cannot be overwritten: " + nodeid)
        self._resolved_paths = {}
        self._initializer_source_eligibility = {}
        self._frame_eligibility = {}
        source = self._source(nodeid)
        self.trace_root.mkdir(parents=True, exist_ok=True)
        path = self.trace_root / (hashlib.sha256(nodeid.encode("utf-8")).hexdigest() + ".jsonl")
        stream = path.open("xb", buffering=_TRACE_BUFFER_BYTES)
        self._owner_pid, self._owner_thread = os.getpid(), threading.get_ident()
        self._node, self._source_path, self._trace_path = nodeid, source, path
        self._stream = stream
        self._trace_error = None
        self._events = self._observations = self._qualifying = 0
        self._devices, self._physical = Counter(), Counter()
        self._errors, self._lifecycle, self._spawn_events = [], [], []
        self._thread_spawns = 0
        self._source_hashes = {str(source): _sha(source)}
        self._initial_threads = {t.ident for t in threading.enumerate() if t.ident is not None}
        self._seen_threads = {self._owner_thread}
        self._initial_children = _children()
        self._foreign_accelerators = set()
        self._previous_profile = sys.getprofile()
        self._previous_thread_profile = threading.getprofile()
        try:
            if self._lifecycle_only:
                scope = "Pytest lifecycle and process-spawn audit events; no tensor or transient thread observation"
            elif self._test_frames_only:
                scope = ("Python-visible locals and returns in the selected test file; framework calls and "
                         "opaque native temporaries are outside this tensor observation scope")
            else:
                scope = ("Python-visible test/framework frame locals, returns, builtin containers and module "
                         "parameters/buffers; opaque native temporaries are not observed")
            self._write("node_start", platform=self.device, source=str(source),
                        source_sha256=self._source_hashes[str(source)],
                        owner_thread=self._owner_thread,
                        existing_threads=sorted(self._initial_threads),
                        existing_child_pids=sorted(self._initial_children),
                        synchronization="none; observation does not evaluate or synchronize tensors",
                        observation_scope=scope,
                        **({"tensor_trace_scope": self._tensor_trace_scope} if self._tensor_trace_scope else {}))
        except BaseException:
            try:
                self._close_trace()
            finally:
                self._node = None
            raise
        _install_audit()
        _ACTIVE.add(self)
        self._capturing = True
        if self._lifecycle_only:
            return
        callback = self._test_frame_callback if self._test_frames_only else self._profile_callback
        self._active_callback = callback
        self._test_frame_filename_matches = {str(source): True}
        threading.setprofile(callback)
        sys.setprofile(callback)

    def _spawn(self, event):
        with self._lock:
            if self._capturing and self._node is not None and os.getpid() == self._owner_pid:
                self._spawn_events.append(event)
                self._write("worker_spawn", audit_event=event,
                            scope="child process is not instrumented by this parent trace")

    def _resolved_path(self, filename):
        # Profiling an import can visit the same file millions of times. Keep
        # path resolution out of that hot loop, then rebind observed sources
        # at finish so a changed symlink cannot reuse the cached identity.
        if filename not in self._resolved_paths:
            self._resolved_paths[filename] = Path(filename).resolve()
        return self._resolved_paths[filename]

    def _eligible(self, frame):
        filename = frame.f_code.co_filename
        if filename.startswith("<"):
            return False
        module = str(frame.f_globals.get("__name__", ""))
        key = (filename, module, self.test_root, _FRAME_MODULES)
        if key not in self._frame_eligibility:
            path = self._resolved_path(filename)
            if self._test_frames_only:
                self._frame_eligibility[key] = path == self._source_path
            else:
                self._frame_eligibility[key] = (any(module == name or module.startswith(name + ".")
                                                    for name in _FRAME_MODULES)
                                                or _under(path, self.test_root))
        return self._frame_eligibility[key]

    def _object_values(self, value):
        if isinstance(value, dict):
            return tuple(dict.values(value))
        if isinstance(value, (list, tuple)):
            return tuple(value)
        if isinstance(value, (set, frozenset)):
            return tuple(value)
        if isinstance(value, (types.ModuleType, types.FunctionType, types.MethodType, type)):
            return ()
        module_type = getattr(getattr(self.torch, "nn", None), "Module", ())
        allowed = isinstance(value, (unittest.TestCase, types.SimpleNamespace))
        if isinstance(module_type, type) and isinstance(value, module_type):
            allowed = True
        module = type(value).__module__
        if module.startswith(("tests.", "swift.", "transformers.", "peft.", "accelerate.")):
            allowed = True
        initializer = vars(type(value)).get("__init__")
        code = getattr(initializer, "__code__", None)
        if not allowed and code is not None and not code.co_filename.startswith("<"):
            # A class's initializer code filename is immutable. Resolve and
            # check containment once per filename rather than repeating the
            # parent-chain membership test for every object of that class.
            filename = code.co_filename
            if filename not in self._initializer_source_eligibility:
                self._initializer_source_eligibility[filename] = _under(
                    self._resolved_path(filename), self.test_root)
            allowed = self._initializer_source_eligibility[filename]
        if allowed:
            try:
                attributes = object.__getattribute__(value, "__dict__")
            except AttributeError:
                return ()
            if isinstance(attributes, dict):
                return tuple(dict.values(attributes))
        return ()

    def _walk(self, value):
        stack, seen = [value], set()
        while stack:
            current = stack.pop()
            if type(current) in _ATOMIC_TYPES:
                continue
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            if isinstance(current, self.torch.Tensor):
                yield current
            else:
                # Import scanners keep large source-line/name lists in locals.
                # Avoid revisiting each scalar as an object on every event,
                # while inspecting the current contents anew after mutations.
                children = self._object_values(current)
                if children:
                    stack.extend([child for child in children if type(child) not in _ATOMIC_TYPES])

    def _tensor(self, value):
        device = str(value.device)
        kind = device.split(":", 1)[0]
        row = {"tensor_type": type(value).__module__ + "." + type(value).__qualname__,
               "device": device, "dtype": str(value.dtype),
               "shape": [int(x) for x in value.shape], "numel": int(value.numel()),
               "requires_grad": bool(value.requires_grad),
               "candidate_var": isinstance(value, self.jt.Var) if self.jt is not None else None}
        if self.jt is not None:
            if not row["candidate_var"]:
                raise ValueError("Observed candidate Tensor is not a Jittor Var")
            physical = str(value.location())
            dispatch = self.jt.core.dispatch_context([value])
            raw_backend, index = dispatch[0], dispatch[1]
            backend = raw_backend
            row.update(physical_location=physical, dispatch_backend=backend,
                       dispatch_backend_raw=raw_backend, dispatch_device=int(index))
            qualifying = (kind == self.tensor_kind and backend == self._expected_backend
                          and physical == self._expected_location)
            row["placement_state"] = ("unmaterialized" if physical == "none" else
                                      "requested_device" if qualifying else
                                      "host_boundary" if kind == "cpu" and self.tensor_kind != "cpu" else
                                      "off_target_or_mismatched_dispatch")
        else:
            storage = value.untyped_storage()
            row.update(physical_location="native_storage", storage_device=str(storage.device),
                       storage_pointer=int(value.data_ptr()))
            qualifying = (kind == self.tensor_kind and row["storage_device"].split(":", 1)[0] == self.tensor_kind
                          and row["storage_pointer"] != 0)
            row["placement_state"] = ("requested_device" if qualifying else
                                      "host_boundary" if kind == "cpu" and self.tensor_kind != "cpu" else
                                      "off_target_storage")
        row["qualifies_for_requested_placement"] = bool(qualifying and row["numel"] > 0)
        if kind not in ("cpu", "meta", self.tensor_kind):
            self._foreign_accelerators.add(kind)
        return row

    def _profile(self, frame, event, arg):
        if os.getpid() != self._owner_pid:
            return
        tid = threading.get_ident()
        previous = self._previous_profile if tid == self._owner_thread else self._previous_thread_profile
        if previous is not None and previous is not self._profile_callback:
            previous(frame, event, arg)
        if not self._capturing:
            # Already-running threads keep the hook they inherited at creation.
            # Restore that thread's old hook on its next callback after finish.
            if tid != self._owner_thread:
                sys.setprofile(self._previous_thread_profile)
            return
        with self._lock:
            if self._capturing:
                self._observe_profile(frame, event, arg, tid)

    def _profile_test_frame(self, frame, event, arg):
        if not self._capturing or self._previous_profile is not None or self._previous_thread_profile is not None:
            self._profile(frame, event, arg)
            return
        tid = threading.get_ident()
        if tid not in self._seen_threads:
            self._profile(frame, event, arg)
            return
        if event == 'c_call':
            if getattr(arg, '__module__', None) == '_thread' and getattr(arg, '__name__', None) == 'start_new_thread':
                self._profile(frame, event, arg)
            return
        if event not in ('call', 'return', 'c_return'):
            return
        filename = frame.f_code.co_filename
        eligible = self._test_frame_filename_matches.get(filename)
        if eligible is None:
            eligible = self._test_frame_filename_matches[filename] = (
                not filename.startswith('<') and self._resolved_path(filename) == self._source_path)
        if eligible:
            self._profile(frame, event, arg)

    def _observe_profile(self, frame, event, arg, tid):
        if tid not in self._seen_threads:
            self._seen_threads.add(tid)
            self._write("thread_observed", scope="additional Python thread; single-thread coverage is insufficient for worker acceptance")
        if (event == "c_call" and getattr(arg, "__module__", None) == "_thread"
                and getattr(arg, "__name__", None) == "start_new_thread"):
            # Raw _thread workers bypass threading.setprofile; preserve the
            # launch even if that worker finishes before the final inventory.
            self._thread_spawns += 1
            self._write("worker_thread_spawn", scope="thread launch observed; worker scope is not a single-thread trace")
        if event not in ("call", "return", "c_return") or not self._eligible(frame):
            return
        path = self._resolved_path(frame.f_code.co_filename)
        source = str(path)
        source_hash = self._source_hashes.get(source)
        if source_hash is None and path.is_file():
            source_hash = self._source_hashes[source] = _sha(path)
        values = list(frame.f_locals.values())
        if event == "return":
            values.append(arg)
        # Each tensor is written once per profiler event, even if referenced by
        # several locals. Observations across different events are all retained.
        origin = None
        for value in self._walk(values):
            if origin is None:
                origin = {"profile_event": event, "source": source, "source_sha256": source_hash,
                          "function": frame.f_code.co_qualname, "line": frame.f_lineno}
            try:
                tensor = self._tensor(value)
            except _METADATA_ERRORS as error:
                detail = {"error_type": type(error).__name__, "message": str(error), **origin}
                self._errors.append(detail)
                self._write("observation_error", **detail)
                continue
            tensor["source_bound"] = bool(origin["source_sha256"])
            if not tensor["source_bound"]:
                tensor["qualifies_for_requested_placement"] = False
                tensor["placement_state"] = "unbound_observation_source"
            self._observations += 1
            self._devices[tensor["device"]] += 1
            self._physical[tensor["physical_location"]] += 1
            self._qualifying += int(tensor["qualifies_for_requested_placement"])
            self._write("tensor_observation", observation_index=self._observations, **origin, **tensor)

    def record_lifecycle(self, nodeid, when, outcome, wasxfail=None):
        if nodeid != self._node:
            raise ValueError("Lifecycle report does not belong to the active node")
        if when not in ("setup", "call", "teardown") or outcome not in ("passed", "failed", "skipped"):
            raise ValueError("Invalid pytest lifecycle report")
        row = {"when": when, "outcome": outcome, "wasxfail": wasxfail}
        self._lifecycle.append(row)
        self._write("lifecycle", **row)

    def finish(self, nodeid, reports=None):
        if nodeid != self._node or os.getpid() != self._owner_pid:
            raise ValueError("Only the owning process can finish the active node")
        profile_replaced = not self._lifecycle_only and sys.getprofile() is not self._active_callback
        thread_profile_replaced = not self._lifecycle_only and threading.getprofile() is not self._active_callback
        if profile_replaced:
            self._errors.append({"error_type": "ProfilerReplaced", "message": "Test replaced the node profiler"})
        if thread_profile_replaced:
            self._errors.append({"error_type": "ThreadProfilerReplaced", "message": "Test replaced the new-thread profiler"})
        with self._lock:
            self._capturing = False
        if not self._lifecycle_only:
            sys.setprofile(self._previous_profile)
            threading.setprofile(self._previous_thread_profile)
        _ACTIVE.discard(self)
        try:
            if self._trace_error is not None:
                raise RuntimeError("Node trace previously failed") from self._trace_error
            record = self._finish_record(nodeid, reports, profile_replaced, thread_profile_replaced)
        finally:
            try:
                self._close_trace()
            finally:
                self._node = None
        # Publish only after every row, explicit flush, close and hash succeeds.
        record["trace_sha256"] = _sha(self._trace_path)
        record["trace_events"] = self._events
        self.placements[nodeid] = record
        return record

    def _finish_record(self, nodeid, reports, profile_replaced, thread_profile_replaced):
        if reports is not None:
            for report in reports:
                if report.get("nodeid", nodeid) == nodeid:
                    self.record_lifecycle(nodeid, report["when"], report["outcome"], report.get("wasxfail"))
        changed = [path for path, digest in self._source_hashes.items() if not Path(path).is_file() or _sha(path) != digest]
        if changed:
            self._errors.append({"error_type": "SourceChanged", "paths": changed})
        rebound = [filename for filename, path in self._resolved_paths.items()
                   if str(path) in self._source_hashes and Path(filename).resolve() != path]
        if rebound:
            self._errors.append({"error_type": "SourcePathChanged", "paths": rebound})
        threads = self._initial_threads | self._seen_threads | {t.ident for t in threading.enumerate() if t.ident is not None}
        children = self._initial_children | _children()
        configured_worlds = {}
        for name in ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS"):
            raw = os.environ.get(name)
            if raw is not None:
                configured_worlds[name] = raw
        distributed = any(value != "1" for value in configured_worlds.values())
        workers = bool(children or self._spawn_events or self._thread_spawns or distributed
                       or profile_replaced or thread_profile_replaced or threads != {self._owner_thread})
        worker_scope = "unobserved_workers" if workers else "single_process"
        lifecycle_complete = ({r["when"] for r in self._lifecycle} == {"setup", "call", "teardown"}
                              and all(r["outcome"] == "passed" and not r["wasxfail"] for r in self._lifecycle))
        observed = (self._qualifying if not self._errors and not self._foreign_accelerators
                    and not self._tensor_trace_scope else 0)
        eligible = bool(observed and not workers)
        record = {"device": self.device, "tensors_observed": observed,
                  "qualifying_tensor_observations": self._qualifying,
                  "tensor_observations": self._observations,
                  "counting": "qualifying tensor observations, not unique allocations",
                  "worker_scope": worker_scope, "pid": self._owner_pid,
                  "threads": sorted(threads), "child_pids": sorted(children),
                  "spawn_events": list(self._spawn_events), "configured_world_sizes": configured_worlds,
                  "thread_spawn_events": self._thread_spawns,
                  "observed_devices": dict(self._devices), "physical_locations": dict(self._physical),
                  "unexpected_accelerator_devices": sorted(self._foreign_accelerators),
                  "observation_errors": list(self._errors), "source_sha256": dict(self._source_hashes),
                  "lifecycle": list(self._lifecycle), "lifecycle_complete": lifecycle_complete,
                  "placement_eligible": eligible, "device_pass_eligible": bool(eligible and lifecycle_complete),
                  "host_only_or_no_qualifying_tensor": not bool(self._qualifying),
                  "synchronization": "none; no tensor evaluation or synchronization added by observation",
                  "trace_path": str(self._trace_path)}
        if self._tensor_trace_scope:
            record["tensor_trace_scope"] = self._tensor_trace_scope
        self._write("node_finish", placement=record)
        return record
