import os,sys,importlib.util,socket
from pathlib import Path
class LocalVision:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        if fullname=='vllm.model_executor.models.qwen2_vl':
            return importlib.util.spec_from_file_location(fullname,Path(__file__).with_name('qwen2_vl.py'))
sys.meta_path.insert(0,LocalVision())
def audit(event,args):
    if event=='socket.connect' and isinstance(args[1],tuple):
        if args[1][0] not in ('localhost','127.0.0.1','::1',socket.gethostname()):
            raise RuntimeError('Offline execution only')
sys.addaudithook(audit)
bind=socket.socket.bind
def local_bind(self,addr):
    if isinstance(addr,tuple) and addr[0]=='0.0.0.0' and addr[1]>=8000:
        addr=('127.0.0.1',addr[1])
    return bind(self,addr)
socket.socket.bind=local_bind
