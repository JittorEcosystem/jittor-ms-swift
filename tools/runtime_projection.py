"""Bind the one verified Core-generated Torch runtime metadata projection.

This observer writes no Core manifest or distribution metadata. It retains an
observer-derived source/copy ledger and never treats arbitrary same-name paths
as runtime projections. No tensor evaluation or framework import occurs here.
"""
import hashlib
import base64
import csv
import copy
import io
import json
import os
from pathlib import Path
import re
import sys
import types
from importlib.metadata import PathDistribution

_CODE = ('shim/runtime.py','shim/deploy.py','shim/preflight.py','shim/build.py','torch/context.py')
_RESOURCE = ('shim/resources/torch/__init__.py',
             'shim/resources/torch_dist_info/METADATA',
             'shim/resources/torch_dist_info/top_level.txt')
_KIND = 'observer-derived-Core-runtime-metadata-projection'
_TIMES = ('mtime_ns','ctime_ns')


def _require(condition, message):
    if not condition:
        raise ValueError('Runtime metadata projection: ' + message)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def _stable_file(value):
    _require(type(value) is dict and set(value)=={'path','resolved_path','sha256','device','inode','size',*_TIMES},
             'incomplete generated file facts')
    _require(all(type(value[name]) is int and value[name]>=0 for name in ('device','inode','size',*_TIMES)),
             'invalid generated file identity or time facts')
    return {key:item for key,item in value.items() if key not in _TIMES}


def _stable_distribution(identity):
    result=copy.deepcopy(identity)
    for name in ('METADATA','top_level.txt'):
        result['metadata_files'][name]=_stable_file(result['metadata_files'][name])
    return result


def stable_identity(proof):
    """Only three exact generated copies and their two metadata mirrors omit time.

    All source/resource timestamps, inode/device/bytes, roots and ownership stay
    in this comparison. Complete historical proofs retain their original times.
    """
    result=copy.deepcopy(proof)
    result.pop('manifest_sha256',None)
    result.pop('stable_identity_sha256',None)
    _require(set(result['deployed_files'])==set(_RESOURCE),'unexpected generated copy set')
    result['deployed_files']={name:_stable_file(value) for name,value in result['deployed_files'].items()}
    result['distribution_identity']=_stable_distribution(result['distribution_identity'])
    return result


def timestamp_delta(before, after):
    def changed(old,new):
        return {name:{'before':old[name],'after':new[name]} for name in _TIMES if old[name]!=new[name]}
    files={name:changed(before['deployed_files'][name],after['deployed_files'][name]) for name in _RESOURCE}
    metadata={name:changed(before['distribution_identity']['metadata_files'][name],
                           after['distribution_identity']['metadata_files'][name]) for name in ('METADATA','top_level.txt')}
    return {'deployed_files':{name:value for name,value in files.items() if value},
            'metadata_files':{name:value for name,value in metadata.items() if value}}


def _facts(path):
    from runtime_context import _metadata_file
    result,_ = _metadata_file(path)
    _require(result is not None and not path.is_symlink(),'missing or linked file')
    return result


def _owner(record):
    owner=record.get('framework_identity',{}).get('jittor-compat',{})
    pin=record.get('framework_source_commit')
    _require(record.get('backend')=='jittor' and isinstance(pin,str) and re.fullmatch('[0-9a-f]{40}',pin)
             and owner.get('commit')==pin==record.get('compat_source_commit'),'missing pinned framework ownership')
    directory=Path(owner.get('metadata_directory',''))
    _require(directory.is_absolute() and directory.is_dir(),'missing actual owner metadata')
    _require(_facts(directory/'RECORD')['sha256']==owner.get('record_sha256'),'owner RECORD changed')
    dist=PathDistribution(directory)
    _require((dist.metadata.get('Name') or '').lower().replace('_','-')=='jittor-compat','owner distribution differs')
    module=Path(owner.get('module_file','')).resolve(strict=True)
    _require(module==Path(dist.locate_file('jittor/compat/__init__.py')).resolve(strict=True),'owner import binding differs')
    if 'source_archive' in owner:
        from training.protocol_runtime import _distribution_identity
        from unit_recipe import default_framework_archives
        archive=default_framework_archives(pin).get('jittor-compat')
        _require(archive is not None and owner['source_archive']==archive
                 and record.get('framework_source_profile') is None and record.get('unit_profile') is None,
                 'owner archive is outside the locked default unit recipe')
        _require(_distribution_identity('jittor-compat',module,pin,dist=dist,expected_archive=archive)==owner,
                 'owner archive installation receipt differs')
    else:
        direct=json.loads(dist.read_text('direct_url.json') or '{}')
        _require(direct.get('vcs_info',{}).get('commit_id')==pin,'owner VCS pin differs')
    payload=(directory/'RECORD').read_bytes()
    _require(hashlib.sha256(payload).hexdigest()==owner['record_sha256'],'owner RECORD read changed')
    entries={}
    for row in csv.reader(io.StringIO(payload.decode('utf-8'))):
        _require(len(row)==3 and row[0] not in entries,'malformed/duplicate owner RECORD entry')
        entries[row[0]]=row[1]
    return dict(owner,_record_entries=entries),module.parent


def _source(owner, root, relative):
    path=root/relative
    value=_facts(path)
    _require(Path(value['resolved_path']).is_relative_to(root.resolve()) and
             value['sha256']==owner.get('files_sha256',{}).get('jittor/compat/'+relative),'resource/source is not RECORD-owned')
    encoded=base64.urlsafe_b64encode(bytes.fromhex(value['sha256'])).rstrip(b'=').decode()
    _require(owner['_record_entries'].get('jittor/compat/'+relative)=='sha256='+encoded,
             'source/resource digest differs from actual owner RECORD')
    return value


def _module(name, root, relative):
    module=sys.modules.get(name)
    _require(isinstance(module,types.ModuleType) and
             Path(vars(module).get('__file__','')).resolve()==(root/relative).resolve(),'loaded module ownership differs')
    return module


def capture(record, torch, jt):
    """Read already-loaded activation state after source validation, before tests.

    No exception is available when activation has no independently identifiable
    generated site. Unknown additions remain ordinary installation changes.
    """
    module=sys.modules.get('jittor.compat.shim.runtime')
    if module is None or not record.get('framework_identity'):
        return None
    owner,root=_owner(record)
    code={name:_source(owner,root,name) for name in _CODE}
    module=_module('jittor.compat.shim.runtime',root,'shim/runtime.py')
    reader=vars(module).get('activation_status')
    _require(isinstance(reader,types.FunctionType) and
             Path(reader.__code__.co_filename).resolve()==(root/'shim/runtime.py').resolve(),'activation reader ownership differs')
    status=reader(jt)
    if getattr(status,'phase',None)!='active' or getattr(status,'active',None) is not True:
        return None
    result=getattr(status,'result',None)
    _require(type(result) is dict and result.get('torch') is torch,'activation namespace differs')
    if not result.get('shim_site'):
        return None
    runtime=Path(result.get('runtime_root',''))
    site=Path(result['shim_site'])
    _require(runtime.is_absolute() and site.is_absolute() and
             site==runtime/'site-packages' and site.resolve()==site,'activation site binding differs')
    context_module=_module('jittor.compat.torch.context',root,'torch/context.py')
    context=vars(torch).get('_torch_compat_install_context')
    _require(context is not None and type(context) is vars(context_module).get('InstallContext'),'InstallContext type differs')
    registry=vars(context).get('registry')
    _require(registry is not None and type(registry) is vars(context_module).get('ModuleRegistry')
             and vars(context).get('jittor_module') is torch
             and vars(context).get('native_backend') is jt
             and vars(registry).get('root_module') is torch
             and vars(registry).get('native_backend') is jt
             and vars(torch).get('_torch_compat_install_complete') is True
             and sys.modules.get('torch') is torch and sys.modules.get('jittor') is jt,'InstallContext/registry ownership differs')
    sources={name:_source(owner,root,name) for name in _RESOURCE}
    metadata=(root/_RESOURCE[1]).read_text(encoding='utf-8')
    from email.parser import Parser
    parsed=Parser().parsestr(metadata)
    version=parsed.get('Version','')
    _require(parsed.get('Name','').lower()=='torch' and re.fullmatch('[A-Za-z0-9.!+_-]+',version),'resource distribution identity differs')
    directory=site/('torch-'+version+'.dist-info')
    _require(directory.is_dir() and not directory.is_symlink() and
             set(p.name for p in directory.iterdir())=={'METADATA','top_level.txt'},'generated metadata directory is not the exact deployment')
    targets={_RESOURCE[0]:site/'torch/__init__.py',_RESOURCE[1]:directory/'METADATA',_RESOURCE[2]:directory/'top_level.txt'}
    copies={name:_facts(path) for name,path in targets.items()}
    _require(all(copies[name]['sha256']==sources[name]['sha256'] for name in _RESOURCE),'deployed resources differ')
    entry=Path(vars(torch).get('__file__','')).resolve()
    _require(entry in {(root/_RESOURCE[0]).resolve(),targets[_RESOURCE[0]].resolve()},'published entry origin differs')
    from runtime_context import _directory_binding, _path_installation_identity
    value=dict(schema_version=2,kind=_KIND,source_pin=record['framework_source_commit'],
        owner_metadata_directory=owner['metadata_directory'],owner_record_sha256=owner['record_sha256'],
        runtime_root=_directory_binding(runtime),site_root=_directory_binding(site),
        distribution_identity=_path_installation_identity('torch',PathDistribution(directory)),
        source_files=code,resource_sources=sources,deployed_files=copies,
        process_owner=dict(pid=os.getpid(),torch_id=id(torch),jittor_id=id(jt),context_id=id(context),registry_id=id(registry)),
        entry_origin=str(entry),activation=dict(phase='active',runtime_root=str(runtime),shim_site=str(site)),
        classification='Runtime projection only; original installed distributions remain guarded')
    value['stable_identity_sha256']=_digest(stable_identity(value))
    value['manifest_sha256']=_digest(value)
    validate_manifest(record,value)
    return value


def validate_manifest(record, proof):
    """Reopen source/copies and cross-check real provenance, not a boolean tag."""
    _require(type(proof) is dict and proof.get('kind')==_KIND and proof.get('schema_version')==2,'missing observer ledger')
    unsigned={k:v for k,v in proof.items() if k!='manifest_sha256'}
    _require(_digest(unsigned)==proof.get('manifest_sha256'),'observer ledger changed')
    _require(_digest(stable_identity(proof))==proof.get('stable_identity_sha256'),'stable identity digest differs')
    owner,root=_owner(record)
    _require(proof.get('source_pin')==record.get('framework_source_commit') and
             proof.get('owner_metadata_directory')==owner['metadata_directory'] and
             proof.get('owner_record_sha256')==owner['record_sha256'],'source receipt differs')
    _require(proof.get('source_files')=={name:_source(owner,root,name) for name in _CODE}
             and proof.get('resource_sources')=={name:_source(owner,root,name) for name in _RESOURCE},'source/resource binding changed')
    from runtime_context import _directory_binding, _path_installation_identity
    runtime=Path(proof.get('runtime_root',{}).get('path',''))
    site=Path(proof.get('site_root',{}).get('path',''))
    _require(runtime.is_absolute() and site==runtime/'site-packages' and
             proof['runtime_root']==_directory_binding(runtime) and proof['site_root']==_directory_binding(site),'runtime root binding changed')
    identity=proof.get('distribution_identity',{})
    directory=site/('torch-'+identity.get('version','')+'.dist-info')
    _require(_stable_distribution(identity)==_stable_distribution(_path_installation_identity('torch',PathDistribution(directory))) and
             set(p.name for p in directory.iterdir())=={'METADATA','top_level.txt'},'runtime metadata changed')
    targets={_RESOURCE[0]:site/'torch/__init__.py',_RESOURCE[1]:directory/'METADATA',_RESOURCE[2]:directory/'top_level.txt'}
    _require({name:_stable_file(value) for name,value in proof.get('deployed_files',{}).items()}==
             {name:_stable_file(_facts(path)) for name,path in targets.items()}
             and all(proof['deployed_files'][name]['sha256']==proof['resource_sources'][name]['sha256'] for name in _RESOURCE),'copy binding changed')
    _require(all(identity['metadata_files'][name]==proof['deployed_files']['shim/resources/torch_dist_info/'+name]
                 for name in ('METADATA','top_level.txt')),'historical metadata/copy mirror differs')
    ids=proof.get('process_owner',{})
    _require(set(ids)=={'pid','torch_id','jittor_id','context_id','registry_id'} and
             all(type(value) is int and value>0 for value in ids.values()) and
             len({ids[key] for key in ids if key!='pid'})==4 and
             record.get('pid')==ids['pid'],'missing process ownership binding')
    _require(proof.get('entry_origin') in {str((root/_RESOURCE[0]).resolve()),str(targets[_RESOURCE[0]].resolve())}
             and proof.get('activation')==dict(phase='active',runtime_root=str(runtime),shim_site=str(site)),'missing activation evidence')


def bind_spawn_path_isolation(record, proof, owners):
    """Keep a parent's verified disposable projection out of spawn bootstrap.

    Spawn copies sys.path before the new interpreter enters its own runtime.
    Only the exact already source/RECORD/activation-bound generated site is
    removed from that copy. The parent and all original installations stay
    untouched; the child must establish its own projection through the normal
    installation guard.
    """
    if proof is None:
        return None
    import multiprocessing.spawn as spawn
    validate_manifest(record, proof)
    _require(proof['process_owner']['pid'] == os.getpid(), 'spawn isolation is outside its parent process')
    site = Path(proof['site_root']['resolved_path'])
    original = spawn.get_preparation_data
    _require(isinstance(original, types.FunctionType)
             and original.__module__ == 'multiprocessing.spawn'
             and Path(original.__code__.co_filename).resolve() == Path(spawn.__file__).resolve(),
             'spawn preparation function is not the standard-library owner')
    audit = dict(schema='verified-runtime-projection-spawn-path-isolation-v1',
                 parent_pid=os.getpid(), site_root=copy.deepcopy(proof['site_root']),
                 projection_stable_identity_sha256=proof['stable_identity_sha256'],
                 events=[], restored=False)
    record['runtime_spawn_path_isolation'] = copy.deepcopy(audit)

    def isolated_preparation(name):
        _require(record.get('runtime_spawn_path_isolation') == audit, 'spawn isolation ledger changed')
        validate_manifest(record, proof)
        actual = capture(record, *owners)
        _require(actual is not None and stable_identity(actual) == stable_identity(proof)
                 and record.get('runtime_metadata_projection') == proof,
                 'spawn projection source or activation changed')
        data = original(name)
        paths = data.get('sys_path')
        _require(type(paths) is list and all(type(path) is str for path in paths),
                 'spawn preparation has no exact string path inventory')
        cwd = data.get('dir')
        _require(type(cwd) is str and Path(cwd).is_absolute(), 'spawn preparation has no absolute working directory')
        removed = [index for index, path in enumerate(paths)
                   if (Path(cwd) / path).resolve() == site]
        filtered = [path for index, path in enumerate(paths) if index not in removed]
        event = dict(parent_pid=os.getpid(), process_name=name,
                     parent_cwd=cwd,
                     original_sys_path=copy.deepcopy(paths), child_sys_path=copy.deepcopy(filtered),
                     removed_indices=removed)
        audit['events'].append(event)
        record['runtime_spawn_path_isolation'] = copy.deepcopy(audit)
        return dict(data, sys_path=filtered)

    spawn.get_preparation_data = isolated_preparation
    return dict(original=original, wrapper=isolated_preparation, audit=audit)


def close_spawn_path_isolation(record, binding):
    """Restore the standard-library function on every original runtime exit."""
    if binding is None:
        return
    import multiprocessing.spawn as spawn
    try:
        _require(spawn.get_preparation_data is binding['wrapper'], 'spawn preparation hook changed')
        _require(record.get('runtime_spawn_path_isolation') == binding['audit'], 'spawn isolation ledger changed')
    finally:
        spawn.get_preparation_data = binding['original']
    binding['audit']['restored'] = True
    record['runtime_spawn_path_isolation'] = copy.deepcopy(binding['audit'])


def spawn_path_isolation_valid(record):
    """Recheck the exact removed rows, retaining historical projection receipts."""
    audit = record.get('runtime_spawn_path_isolation')
    if audit is None:
        return True
    proof = record.get('runtime_metadata_projection')
    try:
        _require(audit['schema'] == 'verified-runtime-projection-spawn-path-isolation-v1'
                 and audit['restored'] is True and audit['parent_pid'] == proof['process_owner']['pid']
                 and audit['site_root'] == proof['site_root']
                 and audit['projection_stable_identity_sha256'] == proof['stable_identity_sha256'],
                 'spawn isolation ownership differs')
        site = Path(proof['site_root']['resolved_path'])
        for event in audit['events']:
            paths = event['original_sys_path']
            cwd = event['parent_cwd']
            _require(type(paths) is list and all(type(path) is str for path in paths)
                     and type(cwd) is str and Path(cwd).is_absolute()
                     and event['parent_pid'] == audit['parent_pid'], 'spawn original path inventory differs')
            removed = event['removed_indices']
            _require(removed == sorted(set(removed))
                     and all(type(index) is int and 0 <= index < len(paths) for index in removed)
                     and removed == [index for index, path in enumerate(paths)
                                     if (Path(cwd) / path).resolve() == site]
                     and event['child_sys_path'] == [path for index, path in enumerate(paths) if index not in removed],
                     'spawn path removal is outside the exact verified projection')
        return True
    except (KeyError, TypeError, ValueError, OSError):
        return False


def installed_scope(raw, proof):
    """Remove only the exact fully bound generated Torch candidate."""
    if proof is None:
        return raw
    result=dict(raw)
    identity=raw.get('torch')
    if identity is None:
        return result
    projected=proof['distribution_identity']
    candidates=identity.get('distribution_candidates',[])
    kept=[]
    for candidate in candidates:
        if candidate['metadata_directory']['resolved_path']==projected['metadata_directory']['resolved_path']:
            _require(candidate==projected,'raw projected candidate contradicts bootstrap ledger')
        else:
            kept.append(candidate)
    result['torch']=(dict(kept[0],metadata_discovery=identity['metadata_discovery'],distribution_candidates=kept) if kept else None)
    return result


def validate_original_roots(raw, proof):
    if proof is None:
        return
    site=Path(proof['site_root']['resolved_path'])
    for identity in raw.values():
        for candidate in (identity or {}).get('distribution_candidates',[]):
            root=Path(candidate['installation_root']['resolved_path'])
            _require(site!=root and site not in root.parents and root not in site.parents,
                     'runtime site overlaps an original installation root')


def receipt_valid(record):
    try:
        _require(spawn_path_isolation_valid(record), 'spawn isolation receipt differs')
        raw=record.get('installation_discovery')
        _require(type(raw) is dict and set(raw)=={'before','after'},'missing complete filesystem discovery')
        proof=record.get('runtime_metadata_projection')
        if proof is not None:
            validate_manifest(record,proof)
            validate_original_roots(raw['before'],proof)
            after_proof=record.get('runtime_metadata_projection_after')
            validate_manifest(record,after_proof)
            _require(stable_identity(proof)==stable_identity(after_proof) and
                     record.get('runtime_metadata_projection_timestamp_delta')==timestamp_delta(proof,after_proof) and
                     record.get('installation_bootstrap_identity')==record.get('installation_identity_before'),
                     'missing projection closure or bootstrap comparison')
            bootstrap=record.get('installation_bootstrap_discovery')
            _require(type(bootstrap) is dict and installed_scope(bootstrap,proof)==record['installation_bootstrap_identity'],
                     'missing raw bootstrap observation')
            for discovery,phase_proof in ((bootstrap,proof),(raw['after'],after_proof)):
                _require(sum(candidate==phase_proof['distribution_identity'] for candidate in
                             (discovery.get('torch') or {}).get('distribution_candidates',[]))==1,
                         'missing or ambiguous projected filesystem observation')
            owner=record['installation_identity_before'].get('jittor-compat') or {}
            _require(owner.get('metadata_directory',{}).get('resolved_path')==str(Path(proof['owner_metadata_directory']).resolve())
                     and owner.get('metadata_files',{}).get('RECORD',{}).get('sha256')==proof['owner_record_sha256'],
                     'projection source is not the guarded original installation')
        else:
            _require(record.get('runtime_metadata_projection_after') is None,'unexpected projection closure')
        for phase in ('before','after'):
            phase_proof=record.get('runtime_metadata_projection_after') if proof is not None and phase=='after' else proof
            _require(type(raw[phase]) is dict and installed_scope(raw[phase],phase_proof)==record.get('installation_identity_'+phase),
                     'raw discovery contradicts installed scope')
        return True
    except Exception:
        return False
