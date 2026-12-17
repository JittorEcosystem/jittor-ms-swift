"""Retain a new D export on qh00 scratch through its existing Slurm allocation."""
import argparse,hashlib,json,os,subprocess,tarfile,tempfile,time
from pathlib import Path
ROOT=Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d/evidence/reward-gptq-original')
DEST=Path('/tmp/support-unit-sol-d-reward-exports-20261212')
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(path,value):
 tmp=path.with_name('.'+path.name+'.tmp-'+str(os.getpid()));tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,path)
def validate(archive,files):
 seen={}
 with tarfile.open(archive,'r:') as t:
  for member in t:
   name=member.name;path=Path(name)
   assert member.isfile() and not path.is_absolute() and '..' not in path.parts and name in files and name not in seen,name
   expected=files[name];assert member.size==expected['bytes'],name
   h=hashlib.sha256()
   with t.extractfile(member) as f:
    for b in iter(lambda:f.read(8<<20),b''):h.update(b)
   assert h.hexdigest()==expected['sha256'],name
   seen[name]=dict(bytes=member.size,sha256=h.hexdigest())
 assert set(seen)==set(files),(set(seen),set(files))
 return seen
p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--self-test',action='store_true');a=p.parse_args()
if a.self_test:
 with tempfile.TemporaryDirectory(prefix='d-reward-collector-selftest-') as tmp:
  d=Path(tmp);(d/'weights.bin').write_bytes(bytes(range(256))*8192);(d/'config.json').write_text('{"fixture":true}\n');files={n:dict(bytes=(d/n).stat().st_size,sha256=digest(d/n)) for n in ['weights.bin','config.json']};archive=d/'fixture.tar';subprocess.run(['tar','-cf',str(archive),'-C',str(d),'--',*files],check=True);validate(archive,files)
  bad={k:dict(v) for k,v in files.items()};bad['weights.bin']['sha256']='0'*64
  try:validate(archive,bad)
  except AssertionError:pass
  else:raise AssertionError('corruption check failed open')
  restored=d/'restored';restored.mkdir()
  with tarfile.open(archive) as t:
   for member in t:
    with (restored/member.name).open('xb') as out,t.extractfile(member) as source:
     for block in iter(lambda:source.read(8<<20),b''):out.write(block)
  assert all(digest(restored/n)==v['sha256'] for n,v in files.items())
 print(json.dumps(dict(collector_roundtrip_passed=True,mismatch_rejected=True,gpu_used=0,fixture_only=True)));raise SystemExit(0)
assert a.job and a.job.isdigit();export=ROOT/('candidate-sdpa-full-'+a.job);request=export/'scratch-transfer-request.json';verified=export/'scratch-collector-verified.json';failed=export/'scratch-collector-failed.json'
DEST.mkdir(mode=0o700,exist_ok=True);assert not DEST.is_symlink() and DEST.stat().st_uid==os.getuid()
if verified.exists():print('already verified');raise SystemExit(0)
try:
 check_at=0
 while not request.exists():
  if time.monotonic()>=check_at:
   active=subprocess.check_output(['squeue','-h','-j',a.job,'-o','%T'],text=True).strip()
   if not active:print('job ended without a transfer request; preserve its existing evidence');raise SystemExit(0)
   check_at=time.monotonic()+60
  time.sleep(5)
 r=json.loads(request.read_text());assert r['job']==a.job
 source='/tmp/support-unit-sol-d-reward-export-'+a.job+'/internlm2-1_8b-reward-gptq-int4';assert r['artifact_dir']==source
 files=r['files']
 for name in files:
  path=Path(name);assert not path.is_absolute() and '..' not in path.parts and not name.startswith('-')
 allocation=subprocess.check_output(['scontrol','show','job','-o',a.job],text=True);assert 'UserId=xinshen(' in allocation and 'JobName=unit-d-reward-rope-efficient-full500' in allocation
 target=DEST/('reward-export-'+a.job+'.tar');temporary=target.with_suffix('.tar.partial');assert not temporary.exists() and not target.exists()
 command=['srun','--jobid='+a.job,'--overlap','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=8G','--gres=none','--time=00:08:00','tar','-cf','-','-C',source,'--',*sorted(files)]
 with temporary.open('xb') as sink,(export/'scratch-collector-srun.log').open('w') as log:
  subprocess.run(command,stdout=sink,stderr=log,check=True,timeout=420);sink.flush();os.fsync(sink.fileno())
 members=validate(temporary,files);sha=digest(temporary);os.replace(temporary,target)
 atomic(verified,dict(collector_source_sha256=digest(Path(__file__)),verified=True,job=a.job,archive=str(target),archive_sha256=sha,archive_bytes=target.stat().st_size,source_artifact_dir=source,all_members_sha256_verified=True,files=members,storage_class='qh00 node-local scratch; verification evidence retained in home',transfer_gpus=0))
 print(json.dumps(dict(verified=True,archive=str(target),sha256=sha)))
except Exception as exc:
 atomic(failed,dict(job=a.job,error=repr(exc),source_preserved=True));raise
