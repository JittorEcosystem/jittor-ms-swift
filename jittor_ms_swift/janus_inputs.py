"""Explicit Janus CPU input allocation compatibility for Swift4.5.2/HF4.57.6.

Import is inert: no tensor library, external Janus/timm import or registration.
The opt-in context uses Swift's public registry and genuine installed sources.
Only the two pinned zero-buffer placements change; all generation math remains.
"""
import ast
import base64
import collections
import collections.abc
from contextlib import contextmanager
from copy import copy, deepcopy
from hashlib import sha256
from importlib import metadata
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from threading import RLock
from types import FunctionType

_VERSIONS = {'ms-swift':'4.5.2','transformers':'4.57.6','attrdict':'2.0.1'}
_TEMPLATE_SHA = '907075f50ab1f660dbf7a59d3a0fbd7319948c4c438b39a2a7cf122ea971548a'
_TEMPLATE_BYTES = 38334
_TEMPLATE_TYPES = ('deepseek_janus','deepseek_janus_pro')
# Source-derived constants inserted by the source-only packet builder.
_GENERATE_AST = '754439999a97e4f1220fc025fe00ed216cf5c07ccefec8cb7ee81a1797381e33'
_ATTRDICT_SOURCES = {'attrdict/__init__.py': {'bytes': 267, 'sha256': '7dd25f901de140adad72a724ec54a608a8f2ce68f1dbd67730143201ebf8dc4d'}, 'attrdict/default.py': {'bytes': 3540, 'sha256': '769a254a90b4275f39008006ef91344a6e9fa8e929fbb86cb07fb1d6eeaff1ca'}, 'attrdict/dictionary.py': {'bytes': 1462, 'sha256': '123a257cc77e9339f92b4d3da53c7632bfcee0e0843c483ee7b67febe2ec8b1c'}, 'attrdict/mapping.py': {'bytes': 2464, 'sha256': '406132fb3fb73b73a73d7041f57804ed65e55ad33f9e1790c016aa9927e67d1b'}, 'attrdict/merge.py': {'bytes': 1083, 'sha256': '7df963a884357ca45650e70b46da199c3cd9a7d874e9a626185198cfaebec256'}, 'attrdict/mixins.py': {'bytes': 6624, 'sha256': '2726b972b3bb36c51b6496153149d9bdcd908f1a52583505a0812aef170c77a5'}}
_LOCK = RLock()
_ACTIVE = None
_CLASS = None


def _canonical(node):
    if isinstance(node,ast.AST):
        return [type(node).__name__,[[name,_canonical(value)]for name,value in ast.iter_fields(node)
            if name != 'type_params' or value]]
    if isinstance(node,list): return [_canonical(value)for value in node]
    return node


def _fingerprint(node):
    return sha256(json.dumps(_canonical(node),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def _versions():
    actual = {name:metadata.version(name)for name in _VERSIONS}
    if actual != _VERSIONS: raise ValueError('Janus input adapter requires '+repr(_VERSIONS)+'; got '+repr(actual))
    return actual


def _file(path):
    path = Path(path).resolve(strict=True);raw = path.read_bytes()
    return {'path':str(path),'bytes':len(raw),'sha256':sha256(raw).hexdigest()}


def _sdk_identity():
    """Require this module's exact bytes in a genuine installed SDK RECORD."""
    module = Path(__file__).resolve(strict=True);raw = module.read_bytes();matches = []
    for name in sorted(set(metadata.packages_distributions().get(__package__.split('.')[0],[]))):
        dist = metadata.distribution(name)
        for member in dist.files or []:
            if Path(dist.locate_file(member)).resolve(strict=False) != module: continue
            digest = base64.urlsafe_b64encode(sha256(raw).digest()).decode().rstrip('=')
            if member.hash is None or member.hash.mode != 'sha256' or member.hash.value != digest or member.size != len(raw):
                raise ValueError('Installed Janus SDK adapter differs from its genuine RECORD')
            directory = Path(dist._path).resolve(strict=True)
            matches.append({'distribution':name,'version':dist.version,'module':_file(module),
                'metadata':{filename:_file(directory/filename)for filename in ('METADATA','RECORD','direct_url.json')},
                'PEP610':json.loads((directory/'direct_url.json').read_bytes()),
                'default_dependency_closure_qualified':False})
    if len(matches) != 1: raise ValueError('Janus adapter requires one genuine installed module owner; checkout imports are not admitted')
    return matches[0]


def _installed_sources(distribution, expected):
    dist = metadata.distribution(distribution);observed = {}
    for relative,record in expected.items():
        path = Path(dist.locate_file(relative)).resolve(strict=True)
        actual = _file(path)
        if (actual['bytes'],actual['sha256']) != (record['bytes'],record['sha256']):
            raise ValueError(distribution+' source differs: '+relative)
        observed[relative] = actual
    return observed


def _generate_node(raw):
    if len(raw) != _TEMPLATE_BYTES or sha256(raw).hexdigest() != _TEMPLATE_SHA:
        raise ValueError('Janus template differs from the frozen Swift source')
    module = ast.parse(raw)
    [owner] = [node for node in module.body if isinstance(node,ast.ClassDef)and node.name == 'DeepseekVLTemplate']
    [method] = [node for node in owner.body if isinstance(node,ast.FunctionDef)and node.name == 'generate']
    if _fingerprint(method) != _GENERATE_AST: raise ValueError('Original Janus generate AST changed')
    return method


def _project_generate(raw):
    original = _generate_node(raw);method = deepcopy(original);changed = []
    expected = [
        "torch.zeros((bsz, parallel_size * 2, max_input_token_num), dtype=torch.int).cuda()",
        "torch.zeros((bsz, parallel_size, self.image_token_num_per_image), dtype=torch.int).cuda()",
    ]
    allowed = {_fingerprint(ast.parse(value,mode='eval').body)for value in expected}
    for node in ast.walk(method):
        if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr == 'cuda':
            if _fingerprint(node) not in allowed or node.args or node.keywords:
                raise ValueError('Only the two original zero-buffer allocations may be adapted')
            changed.append(_fingerprint(node));node.func.attr = 'to'
            node.args = [ast.Attribute(value=ast.Name(id='input_ids',ctx=ast.Load()),attr='device',ctx=ast.Load())]
    if len(changed) != 2 or set(changed) != allowed: raise ValueError('Expected exactly two original allocations')
    inverse = deepcopy(method);restored = 0
    for node in ast.walk(inverse):
        if (isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr == 'to'
                and len(node.args) == 1 and not node.keywords
                and ast.dump(node.args[0]) == ast.dump(ast.parse('input_ids.device',mode='eval').body)):
            node.func.attr = 'cuda';node.args = [];restored += 1
    if restored != 2 or _fingerprint(inverse) != _fingerprint(original):
        raise ValueError('Projection changed more than the two zero-buffer placements')
    ast.fix_missing_locations(method)
    return method,{'original_AST':_fingerprint(original),'projected_AST':_fingerprint(method),
        'zero_allocation_placements_changed':2,'inverse_AST_exactly_original':True,
        'model_CFG_cache_sampling_decoder_or_assertions_changed':False}


def _compiled_generate(original,raw):
    method,proof = _project_generate(raw)
    # A class compilation supplies the same __class__ free variable as the
    # original. Reuse its ORIGINAL cell so zero-argument super keeps its meaning.
    shell = ast.ClassDef(name='_ProjectedJanusMethod',bases=[],keywords=[],body=[method],decorator_list=[])
    namespace = {'__name__':__name__}
    filename = '<jittor_ms_swift.janus_inputs:two-zero-allocation-projection>'
    exec(compile(ast.fix_missing_locations(ast.Module(body=[shell],type_ignores=[])),filename,'exec'),namespace)
    code = namespace['_ProjectedJanusMethod'].__dict__['generate'].__code__
    if code.co_freevars != original.__code__.co_freevars or code.co_freevars != ('__class__',):
        raise ValueError('Janus generate closure differs from the original super() contract')
    function = FunctionType(code,original.__globals__,'generate',original.__defaults__,original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__
    proof['original_class_cell_preserved'] = function.__closure__[0] is original.__closure__[0]
    return function,proof


def _template_api():
    from swift.template import TEMPLATE_MAPPING,register_template
    from swift.template.templates.deepseek import DeepseekVLTemplate,DeepseekJanus
    filename = Path(inspect.getsourcefile(DeepseekVLTemplate)).resolve(strict=True)
    expected = Path(metadata.distribution('ms-swift').locate_file('swift/template/templates/deepseek.py')).resolve(strict=True)
    if filename != expected: raise ValueError('Janus template must be the actual installed Swift module')
    raw = filename.read_bytes();node = _generate_node(raw)
    original = DeepseekVLTemplate.__dict__['generate']
    if (DeepseekJanus.generate is not original or original.__code__.co_firstlineno != node.lineno
            or Path(original.__code__.co_filename).resolve(strict=True) != filename):
        raise ValueError('An independent Janus generate override is outside this adapter')
    projected,proof = _compiled_generate(original,raw)
    return TEMPLATE_MAPPING,register_template,DeepseekJanus,original,projected,proof,_file(filename)


@contextmanager
def _imports(record):
    """Borrow only the three original Python3.11 attrdict import aliases.

    No public Torch/JIT API is created, replaced or masked by this SDK scope.
    timm and torchvision remain real external dependencies of the Janus model.
    """
    aliases = {}
    for name in ('Mapping','MutableMapping','Sequence'):
        if not hasattr(collections,name):
            value = getattr(collections.abc,name)
            setattr(collections,name,value);aliases[name] = value
    record['collections_aliases'] = {'temporarily_added':list(aliases),'restored':False}
    try:
        record['attrdict_sources'] = _installed_sources('attrdict',_ATTRDICT_SOURCES)
        for name in ('attrdict.mapping','attrdict.default','attrdict.merge','attrdict.mixins'):
            module = importlib.import_module(name)
            if _file(module.__file__) != record['attrdict_sources'][name.replace('.','/')+'.py']:
                raise ValueError('attrdict import origin differs from its genuine distribution')
        yield
    finally:
        primary = sys.exc_info()[1]
        changed = [name for name,value in aliases.items()if getattr(collections,name,None)is not value]
        for name,value in aliases.items():
            if getattr(collections,name,None)is value: delattr(collections,name)
        record['collections_aliases']['restored'] = not changed
        if changed:
            record['collections_aliases']['restore_error'] = 'Temporary collections alias ownership changed: '+repr(changed)
            if primary is None: raise RuntimeError(record['collections_aliases']['restore_error'])


def _frontend_class(original,generate,projected):
    global _CLASS
    if _CLASS is None:
        def invoke(self,model,*args,**kwargs):
            if not kwargs.get('generate_mode'): return generate(self,model,*args,**kwargs)
            state = _ACTIVE
            if state is None or state['pid'] != os.getpid()or any(
                    state['mapping'].get(key)is not value for key,value in state['replacements'].items()):
                raise RuntimeError('Janus device template requires its active process-local SDK context')
            # Swift Template.__init__ deep-copies its selected metadata. Bind
            # its actual type and class, rather than demanding object identity.
            selected = getattr(getattr(self,'template_meta',None),'template_type',None)
            replacement = state['replacements'].get(selected)
            if (replacement is None or type(self)is not replacement.template_cls
                    or self.template_meta.template_cls is not replacement.template_cls):
                raise RuntimeError('The actual Janus instance is outside its selected SDK registry entry')
            input_ids = kwargs['input_ids']
            if str(input_ids.device) != 'cpu': raise ValueError('This opt-in Janus device bridge is limited to CPU input_ids')
            call = {'input_device':str(input_ids.device),'input_shape':[int(value)for value in input_ids.shape],
                    'selected_template_type':selected,'actual_image_token_limit':int(self.image_token_num_per_image),'completed':False}
            state['record']['calls'].append(call)
            result = projected(self,model,*args,**kwargs)
            call['completed'] = True
            return result
        _CLASS = type('JanusDeviceTemplate',(original,),{'__module__':__name__,'generate':invoke,'_janus_source_generate':generate})
    if _CLASS.__bases__ != (original,)or _CLASS.__dict__['_janus_source_generate']is not generate:
        raise RuntimeError('Janus template class or original method identity changed')
    return _CLASS


def __getattr__(name):
    if name != 'JanusDeviceTemplate': raise AttributeError(name)
    _versions();_sdk_identity()
    _,_,original,generate,projected,_,_ = _template_api()
    return _frontend_class(original,generate,projected)


@contextmanager
def janus_device_allocations(*,device='cpu'):
    """Opt in for one non-overlapping verified Native/Candidate CPU runtime.

    No model/token/image scale is selected here. The original loop, CFG, cache,
    sampling, decoder, warning and assertion implementations remain unchanged.
    """
    global _ACTIVE
    if device != 'cpu': raise ValueError('Janus device allocations currently admit only CPU')
    versions = _versions();identity = _sdk_identity()
    record = {'schema':'janus-CPU-input-device-allocations-v1','pid':os.getpid(),'versions':versions,
        'installed_adapter':identity,'template_source_sha256':_TEMPLATE_SHA,'template_source_bytes':_TEMPLATE_BYTES,
        'device':'cpu','calls':[],'registry_restored':False,'lease_released':False,
        'registered_template_types':list(_TEMPLATE_TYPES),'registry_entries':{},'registry_entry_restored':{},
        'model_or_math_replaced':False,'default_dependency_closure_qualified':False,
        'numerical_or_CPU_or_NPU_qualification_granted':False}
    with _LOCK:
        if _ACTIVE is not None: raise RuntimeError('Janus device contexts must not overlap or nest')
        _ACTIVE = {'pid':os.getpid(),'record':record}
    state = _ACTIVE
    try:
        with _imports(record):
            mapping,register,original_class,generate,projected,proof,source = _template_api()
            originals = {};replacements = {}
            for key in _TEMPLATE_TYPES:
                original = mapping[key]
                if original.template_cls is not original_class or original.template_type != key:
                    raise ValueError('An independently registered Janus template is outside this adapter: '+key)
                replacement = copy(original)
                replacement.template_cls = _frontend_class(original_class,generate,projected)
                if set(vars(original)) != set(vars(replacement))or any(
                        vars(replacement)[name]is not value for name,value in vars(original).items()if name != 'template_cls'):
                    raise RuntimeError('Only template_cls may differ from each original Janus metadata object')
                originals[key],replacements[key] = original,replacement
                record['registry_entries'][key] = {'template_type':key,'metadata_changed_fields':['template_cls'],
                    'all_other_metadata_values_preserved_by_identity':True,'original_metadata_fields':sorted(vars(original))}
            state.update(mapping=mapping,register=register,originals=originals,replacements=replacements)
            record.update(generate_AST=proof,actual_template_source=source)
            try:
                for key in _TEMPLATE_TYPES:register(replacements[key],exist_ok=True)
                yield record
            finally:
                primary = sys.exc_info()[1]
                try:
                    foreign = [];restore_failures = []
                    for key in _TEMPLATE_TYPES:
                        try:
                            if mapping.get(key)is replacements[key]:register(originals[key],exist_ok=True)
                        except Exception as failure:
                            restore_failures.append({'template_type':key,'type':type(failure).__name__,'message':str(failure)})
                        restored = mapping.get(key)is originals[key]
                        record['registry_entry_restored'][key] = restored
                        if not restored:foreign.append(key)
                    record['registry_restored'] = not foreign and not restore_failures
                    if restore_failures:
                        record['registry_restore_errors'] = restore_failures
                        raise RuntimeError('Janus registry restoration failed: '+repr(restore_failures))
                    if foreign:
                        raise RuntimeError('Janus registry ownership changed; refusing to overwrite another registration: '+repr(foreign))
                    if _sdk_identity() != identity or _versions() != versions or _file(source['path']) != source:
                        raise RuntimeError('Janus SDK, recipe or frozen installed template changed within scope')
                except Exception as failure:
                    record['restore_error'] = {'type':type(failure).__name__,'message':str(failure)}
                    if primary is None: raise
    finally:
        with _LOCK:
            if _ACTIVE is not state: raise RuntimeError('Janus context ownership changed')
            _ACTIVE = None;record['lease_released'] = True
