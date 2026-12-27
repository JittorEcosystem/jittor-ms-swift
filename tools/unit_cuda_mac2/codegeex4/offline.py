import sys,os
from pathlib import Path
def offline(event,args):
    if event=='socket.connect' and isinstance(args[1],tuple):raise RuntimeError('offline only')
sys.addaudithook(offline)
name='ZhipuAI/codegeex4-all-9b'
model=Path(os.environ['BASE'])/'codegeex4-all-9b'
def install():
    import swift.model.model_meta as meta
    import pytest,glm_dtype_fixture
    def snapshot(model_id_or_path,*args,revision=None,**kw):
        assert model_id_or_path==name and revision in (None,'master')
        return str(model)
    meta.safe_snapshot_download=snapshot
    glm_dtype_fixture.legacy_generation.__wrapped__(pytest.MonkeyPatch())
    if os.environ['SIDE']=='candidate':
        import yi_prebuilt
        from jittor.compat.shim.backends import flash_attention as fa
        mod,miss=fa.load_backend_for(128,'bfloat16')
        assert mod is yi_prebuilt and not miss and fa.required()
        import importlib.machinery,hashlib
        loader=importlib.machinery.SourceFileLoader
        prior=loader.get_code
        def annotations(self,fullname):
            if fullname.startswith('transformers_modules.') and fullname.endswith('.tokenization_chatglm'):
                src=Path(self.path).read_bytes()
                assert hashlib.sha256(src).hexdigest()=='8665faf92970e7aab352a6014c22f014df8f243babfd09766da90dee7e5dc39c'
                return compile(src.replace(b'from torch import TensorType',b'from transformers.utils import TensorType'),self.path,'exec',dont_inherit=True)
            return prior(self,fullname)
        loader.get_code=annotations
    else:
        from transformers.models.auto import auto_factory
        import hashlib,inspect
        original=auto_factory.add_generation_mixin_to_remote_model
        def with_cache(cls):
            resolved=original(cls)
            if cls.__name__!='ChatGLMForConditionalGeneration':
                return resolved
            assert hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()=='81af2349aa38eb9be79470a60021494972ef6bc0f769511330ef029859b67f2f'
            if not hasattr(resolved,'_extract_past_from_model_output'):
                resolved._extract_past_from_model_output=glm_dtype_fixture._legacy_past
            resolved._supports_default_dynamic_cache=classmethod(lambda cls:False)
            return resolved
        auto_factory.add_generation_mixin_to_remote_model=with_cache
