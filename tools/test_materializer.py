"""Prepare unchanged official tests and their reviewed, source-bound inputs."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

from upstream_inventory import ROOT, check, inventory

ASSETS = (
    'examples/ray/gkd/rollout_colocate_teacher_colocate.yaml',
    'examples/ray/gkd/rollout_colocate_teacher_standalone.yaml',
    'examples/ray/gkd/rollout_separate_teacher_colocate.yaml',
)
CONSUMERS = {'tests/megatron/test_ray_gkd.py':list(ASSETS)}
MANIFEST = 'upstream/test-assets.json'
PAYLOAD = 'upstream/test-assets'
LICENSE = 'upstream/snapshot/LICENSE'
SOURCE_COMMIT = 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
SOURCE_REPOSITORY = 'https://github.com/modelscope/ms-swift'
# Reviewed Git objects anchor the data manifest; re-signing modified YAML in
# that manifest cannot claim membership in the unchanged upstream source pin.
SOURCE_BLOBS = dict(zip(ASSETS,(
    '7a91006f85f193850395fdc7de6025adda4220ec',
    'd770015cd5b5b1a6ffbef5cf098135df3baf759b',
    'afe47fc44814131da2d8cc679563e0573f4b87c9',
)))
LICENSE_BLOB = '261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64'


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _blob(raw):
    return hashlib.sha1(b'blob '+str(len(raw)).encode('ascii')+b'\0'+raw).hexdigest()


def _unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError('Duplicate source manifest key: '+key)
        result[key]=value
    return result


def _relative(value):
    if (not isinstance(value,str) or '\\' in value or ':' in value
            or PurePosixPath(value).is_absolute() or '..' in PurePosixPath(value).parts
            or str(PurePosixPath(value)) != value):
        raise ValueError('Invalid contained asset path: '+repr(value))
    return value


def _read_source(root,relative):
    relative=_relative(relative)
    path=root
    if root.is_symlink():
        raise ValueError('Symlink asset root')
    for part in PurePosixPath(relative).parts:
        path=path/part
        if path.is_symlink():
            raise ValueError('Symlink asset source/target: '+str(path))
    if not path.is_file():
        raise ValueError('Missing asset source/target: '+str(path))
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Asset escapes its source/target root')
    return path.read_bytes()


def check_sources(root=ROOT):
    root=Path(root)
    raw=_read_source(root,MANIFEST)
    manifest=json.loads(raw.decode('utf-8'),object_pairs_hook=_unique_object)
    lock=json.loads(_read_source(root,'upstream/lock.json').decode('utf-8'))
    if (manifest.get('schema_version') != 1 or type(manifest.get('schema_version')) is not int
            or manifest.get('repository') != lock['repository'] or manifest.get('commit') != lock['commit']
            or manifest.get('repository') != SOURCE_REPOSITORY or manifest.get('commit') != SOURCE_COMMIT
            or manifest.get('consumers') != CONSUMERS):
        raise ValueError('Official test asset source pin/consumer differs')
    files=manifest.get('files')
    if not isinstance(files,dict) or set(files) != set(ASSETS):
        raise ValueError('Official test asset set/path differs')
    expected={}
    sources={MANIFEST:_sha(raw)}
    for relative,item in files.items():
        path=PAYLOAD+'/'+_relative(relative)
        payload=_read_source(root,path)
        if (item != {'sha256':_sha(payload),'git_blob_sha1':_blob(payload),'size_bytes':len(payload)}
                or _blob(payload) != SOURCE_BLOBS[relative]):
            raise ValueError('Official test asset SHA/blob/size differs: '+relative)
        expected[relative]=_sha(payload)
        sources[path]=_sha(payload)
    if inventory(root/PAYLOAD) != expected:
        raise ValueError('Unexpected or missing official test asset payload')
    license_raw=_read_source(root,LICENSE)
    license_info={'spdx':'Apache-2.0','repository_path':LICENSE,'upstream_path':'LICENSE',
                  'sha256':_sha(license_raw),'git_blob_sha1':_blob(license_raw)}
    if (manifest.get('license') != license_info or lock['files_sha256']['LICENSE'] != _sha(license_raw)
            or _blob(license_raw) != LICENSE_BLOB):
        raise ValueError('Official test asset license differs')
    sources[LICENSE]=_sha(license_raw)
    return dict(upstream_commit=lock['commit'],repository=lock['repository'],
                source_sha256=sources,git_blob_sha1={key:value['git_blob_sha1'] for key,value in files.items()},
                license=license_info,files=expected)


def _required(nodes):
    selected=sorted(set(str(node).split('::',1)[0] for node in nodes))
    return selected, sorted({asset for file in selected for asset in CONSUMERS.get(file,[])})


def verify_materialized_assets(destination,nodes,expected=None,root=ROOT):
    """Reopen source and copied bytes; changed/missing input never becomes a pass."""
    destination=Path(destination)
    sources=check_sources(root)
    selected,required=_required(nodes)
    copied={}
    for relative in required:
        raw=_read_source(destination,relative)
        if _sha(raw) != sources['files'][relative] or _blob(raw) != sources['git_blob_sha1'][relative]:
            raise ValueError('Materialized asset differs: '+relative)
        copied[relative]=_sha(raw)
    if required:
        if inventory(destination/'examples/ray/gkd') != {
                PurePosixPath(name).name:sources['files'][name] for name in required}:
            raise ValueError('Materialized asset set differs')
        if _sha(_read_source(destination,'LICENSE')) != sources['license']['sha256']:
            raise ValueError('Materialized asset license differs')
        copied['LICENSE']=sources['license']['sha256']
    receipt={key:value for key,value in sources.items() if key != 'files'}
    receipt.update(selected_test_files=selected,copied_assets_sha256=copied)
    if expected is not None and receipt != expected:
        raise ValueError('Official test materialization changed before/after execution')
    return receipt


def materialize_tests(destination,nodes,root=ROOT):
    """Copy to a new empty external directory, without making a Swift import tree."""
    root=Path(root); destination=Path(destination)
    if (destination.is_symlink() or destination.resolve()==root.resolve()
            or destination.resolve().is_relative_to(root.resolve())
            or (destination.exists() and (not destination.is_dir() or any(destination.iterdir())))):
        raise ValueError('Test materialization requires an empty external directory')
    lock=json.loads(_read_source(root,'upstream/lock.json').decode('utf-8'))
    check(root/'upstream/snapshot',lock)
    check_sources(root)
    selected,required=_required(nodes)
    if not selected or any(not file.startswith('tests/') or file not in lock['files_sha256']
                           or '..' in PurePosixPath(file).parts for file in selected):
        raise ValueError('Only pinned official test files may be materialized')
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copytree(root/'upstream/snapshot/tests',destination/'tests')
    shutil.copy2(root/'upstream/runner.ini',destination/'pytest.ini')
    for relative in required:
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:
            stream.write(_read_source(root,PAYLOAD+'/'+relative))
    if required:
        with (destination/'LICENSE').open('xb') as stream:
            stream.write(_read_source(root,LICENSE))
    return verify_materialized_assets(destination,nodes,root=root)
