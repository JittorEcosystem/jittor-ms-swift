from pathlib import Path
import os,sys,subprocess,signal,time
out=Path(os.environ['OUT'])
p=out/'raw.log'
fatal=('Process SpawnProcess','RuntimeError:','EngineCore failed to start','EngineDeadError: EngineCore encountered','No available memory for the cache blocks','Engine core initialization failed','Error while loading shared libraries','Application startup failed','torch.OutOfMemoryError:')
with p.open('wb') as f:
 proc=subprocess.Popen([sys.executable,'-Bu','frame_worker.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 start=time.monotonic()
 try:
  while proc.poll() is None:
   time.sleep(2)
   txt=p.read_text(errors='replace')
   if any(msg in txt for msg in fatal) or time.monotonic()-start>790:
    (out/'stopped.txt').write_text(next((s for s in fatal if s in txt),'time budget'))
    break
 finally:
  if proc.poll() is None:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=12)
   except subprocess.TimeoutExpired:
    os.killpg(proc.pid,signal.SIGKILL)
    proc.wait()
sys.exit(proc.returncode if proc.returncode>=0 else 128-proc.returncode)
