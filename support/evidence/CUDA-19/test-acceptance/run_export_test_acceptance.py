#!/usr/bin/env python3
import contextlib, hashlib, importlib.metadata as md, importlib.util, json, os, pathlib, subprocess, sys, traceback
from pathlib import Path

TEST = Path(os.environ["CUDA19_TEST_FILE"])
LOG = Path(os.environ["CUDA19_TEST_LOG"])
RECEIPT = Path(os.environ["CUDA19_TEST_RECEIPT"])
OUTPUT = Path(os.environ["CUDA19_TEST_OUTPUT"])
EXPECTED = {
    "pipelines/export/cached_dataset.py": "53bc638483ccbabdceede2b712c65733171c5c28854009045cb675c58709c44e",
    "pipelines/train/sft.py": "024ff2ff4e6755a07c30bcc3dd081106816b31fbb30169d9e27125f0b67be7d0",
    "pipelines/utils.py": "3094be26e265bdd672c3e5f4c44a69c5cd6e42d5fa7ccc2a42a39a29aa77fdc5",
}
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def main():
    receipt={
      "schema_version":1,
      "classification":"local-input-adapted execution of the pinned official test node; not an unmodified official-input pass",
      "new_repository_commit":"f5c8e713d59e63499fdac6d5bab0bb50813a7f00",
      "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
      "input_adapter_path":os.environ["CUDA19_TEST_ADAPTER"],
      "input_adapter_sha256":sha(os.environ["CUDA19_TEST_ADAPTER"]),
      "core_source_commit":"0a23c2410cf3571e15200466b4caf4019f90d8cf",
      "swift_source_commit":"ff5128777dd3dc5538f1a95fbcc29442c327d7d2",
      "official_test_path":"tests/train/test_export_cached_dataset.py",
      "official_nodeid":"tests/train/test_export_cached_dataset.py::test_export_cached_dataset",
      "official_test_sha256":os.environ["CUDA19_OFFICIAL_TEST_SHA256"],
      "test_source_unchanged":True,
      "executed_test_file":str(TEST),
      "executed_test_sha256":sha(TEST),
      "pytest_nodeid":"test_export_cached_dataset.py::test_export_cached_dataset",
      "test_command":os.environ["CUDA19_EXACT_TEST_COMMAND"],
      "pytest_exit_code":None,
      "device":None,
      "exit_code":None,
      "passed":0,"failed":0,"skipped":0,
      "reports":[],"collection_errors":[],
      "fallback_before":None,"fallback_after":None,
      "installed_swift_source_sha256":{},
      "input_adaptation":{
        "original_model":"Qwen/Qwen2.5-7B-Instruct",
        "actual_model":os.environ["CUDA19_TEST_MODEL"],
        "original_dataset":"swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT",
        "actual_dataset":os.environ["CUDA19_TEST_DATASET"],
        "local_dataset_rows":4,
        "network_downloads":"disabled",
        "output_dir":str(OUTPUT),
        "algorithm_and_test_function":"unchanged; ExportArguments and export_main are imported and called by the original test function"
      },
      "export_postcondition":{"passed":False,"detail":"not run"},
      "raw_log":str(LOG),"raw_log_sha256":None,
    }
    LOG.parent.mkdir(parents=True,exist_ok=True)
    RETCEIPT=RECEIPT
    RETCEIPT.parent.mkdir(parents=True,exist_ok=True)
    status=1
    with LOG.open('w') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
      try:
        import torch
        import jittor as jt
        import json as _json
        fallback_initial=int(jt.core.backend_fallback_count())
        receipt["fallback_initial"]=fallback_initial
        if fallback_initial != 0: raise RuntimeError(f"nonzero initial fallback counter: {fallback_initial}")
        from urllib.parse import unquote
        dist=md.distribution('jittor')
        direct=_json.loads(dist.read_text('direct_url.json'))
        actual_core=direct.get('vcs_info',{}).get('commit_id')
        if actual_core != receipt['core_source_commit']:
            raise RuntimeError(f'installed jittor commit mismatch: {actual_core}')
        compat=md.distribution('jittor-compat')
        compat_direct=_json.loads(compat.read_text('direct_url.json'))
        actual_compat=compat_direct.get('vcs_info',{}).get('commit_id')
        if actual_compat != receipt['core_source_commit']:
            raise RuntimeError(f'installed compat commit mismatch: {actual_compat}')
        swift_dist=md.distribution('ms-swift')
        if swift_dist.version != '4.5.2': raise RuntimeError('ms-swift version mismatch')
        origin=pathlib.Path(importlib.util.find_spec('swift').origin).resolve().parent
        for rel,want in EXPECTED.items():
          got=sha(origin/rel)
          receipt['installed_swift_source_sha256'][rel]=got
          if got != want: raise RuntimeError(f'installed Swift source mismatch: {rel} {got}')
        tensor=torch.ones(2,device='cuda').sum()
        if not isinstance(tensor,jt.Var) or str(tensor.device).split(':')[0] != 'cuda' or float(tensor.item()) != 2.0:
            raise RuntimeError('Jittor CUDA shim probe failed')
        jt.sync_all()
        receipt['device']=str(tensor.device)
        receipt['node']=os.environ.get('SLURMD_NODENAME')
        receipt['gpu']=torch.cuda.get_device_name()
        receipt['runtime']={
          'python':sys.version,
          'jittor_version':md.version('jittor'),
          'compat_version':md.version('jittor-compat'),
          'ms_swift_version':swift_dist.version,
          'jittor_vcs_commit':actual_core,
          'compat_vcs_commit':actual_compat,
          'torch_version':torch.__version__,
          'torch_tensor_owner':torch.Tensor.__module__,
          'jittor_tensor_probe':str(tensor.device)
        }
        downstream=md.distribution('jittor-ms-swift')
        du=downstream.read_text('direct_url.json')
        downstream_url=_json.loads(du) if du else None
        downstream_path=pathlib.Path(__import__('urllib.parse',fromlist=['urlparse']).urlparse(downstream_url['url']).path) if downstream_url and downstream_url.get('url','').startswith('file:') else None
        downstream_git={}
        if downstream_path and (downstream_path/'.git').exists():
          downstream_git['head']=subprocess.check_output(['git','-C',str(downstream_path),'rev-parse','HEAD'],text=True).strip()
          downstream_git['status']=subprocess.check_output(['git','-C',str(downstream_path),'status','--short'],text=True).splitlines()
        receipt['installed_downstream']={'version':downstream.version,'direct_url':downstream_url,'git':downstream_git}
        if downstream_git.get('head') != receipt['new_repository_commit']:
          raise RuntimeError(f"installed downstream checkout mismatch: {downstream_git.get('head')}")
        fallback=int(jt.core.backend_fallback_count())
        receipt['fallback_before']=fallback
        print('RUNTIME_IDENTITY',_json.dumps(receipt['runtime'],sort_keys=True))
        print('SWIFT_SOURCE_HASHES',_json.dumps(receipt['installed_swift_source_sha256'],sort_keys=True))
        import pytest
        class Reporter:
          def __init__(self): self.collected=[]; self.reports=[]; self.collection_errors=[]
          def pytest_collection_finish(self,session): self.collected=[x.nodeid for x in session.items]
          def pytest_collectreport(self,report):
            if report.failed: self.collection_errors.append({'nodeid':report.nodeid,'detail':str(report.longrepr)})
          def pytest_runtest_logreport(self,report):
            self.reports.append({'nodeid':report.nodeid,'when':report.when,'outcome':report.outcome,'wasxfail':getattr(report,'wasxfail',None),'detail':str(report.longrepr) if report.longrepr else None})
        reporter=Reporter()
        from cuda19_test_input_adapter import InputAdapter
        adapted_test=InputAdapter()
        expected_node='test_export_cached_dataset.py::test_export_cached_dataset'
        status=int(pytest.main(['-q','-p','no:cacheprovider','--junitxml',str(RECEIPT.with_name('pytest-results.xml')),str(TEST)+'::test_export_cached_dataset'],plugins=[adapted_test,reporter]))
        receipt['pytest_exit_code']=status
        receipt['collected_nodeids']=reporter.collected
        receipt['pytest_nodeid']=reporter.collected[0] if len(reporter.collected)==1 else None
        receipt['reports']=reporter.reports
        receipt['collection_errors']=reporter.collection_errors
        call=[x for x in reporter.reports if x['when']=='call']
        receipt['passed']=sum(x['outcome']=='passed' and not x['wasxfail'] for x in call)
        receipt['failed']=sum(x['outcome']=='failed' for x in call)
        receipt['skipped']=sum(x['outcome']=='skipped' for x in call)
        matched=(len(reporter.collected)==1 and reporter.collected[0].endswith(expected_node))
        receipt['nodeid_matches_official_test_function']=matched
        if not matched:
          raise RuntimeError('unexpected collected nodeids: '+repr(reporter.collected))
        if receipt['passed'] != 1 or receipt['failed'] or receipt['skipped']:
          raise RuntimeError('expected exactly one passed test call')
        if status: raise RuntimeError(f'pytest exited {status}')
        jt.sync_all()
        after=int(jt.core.backend_fallback_count())
        receipt['fallback_after']=after
        if after != fallback: raise RuntimeError(f'fallback counter changed {fallback}->{after}')
        from datasets import load_from_disk
        cache=OUTPUT/'train'
        ds=load_from_disk(str(cache))
        cols=list(ds.column_names)
        if len(ds)!=4 or not {'messages','dataset','lengths'}.issubset(cols):
          raise RuntimeError(f'exported cache postcondition failed: rows={len(ds)} columns={cols}')
        receipt['export_postcondition']={'passed':True,'cache_path':str(cache),'rows':len(ds),'columns':cols}
        status=0
      except BaseException as exc:
        traceback.print_exc()
        receipt['error']=repr(exc)
        receipt['error_type']=type(exc).__name__
        if receipt['exit_code'] is None: status=1
    receipt['exit_code']=status
    receipt['raw_log_sha256']=sha(LOG)
    RECEIPT.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    return status
if __name__=='__main__': raise SystemExit(main())
