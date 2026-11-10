"""Explicit input access policy and external cache identities; no SDK imports.

Online metadata/redirects remain live. A before/after file hash cannot prove
which bytes a remote endpoint supplied between the two inventories.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_FLAGS = ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE', 'MODELSCOPE_OFFLINE')
DIRECTORY_ALIAS_POLICY = 'internal-targets-v1'


def offline_environment(allow):
    if type(allow) is not bool:
        raise ValueError('Asset network selection must be boolean')
    return dict.fromkeys(OFFLINE_FLAGS, '0' if allow else '1')


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def _endpoint(value):
    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.hostname:
        raise ValueError('Asset endpoint must be an absolute URL')
    # Never emit credentials, query parameters or fragments from an endpoint.
    host = parsed.hostname
    if ':' in host:
        host = '[' + host + ']'
    authority = host + (':' + str(parsed.port) if parsed.port else '')
    return {'endpoint':parsed.scheme + '://' + authority + parsed.path,
            'configuration_sha256':hashlib.sha256(value.encode()).hexdigest()}


def policy(allow=False, manifest=None, environ=None):
    env = os.environ if environ is None else environ
    if bool(manifest) != bool(allow):
        raise ValueError('--allow-network-assets requires --asset-manifest; offline mode takes no manifest')
    domain = env.get('MODELSCOPE_DOMAIN') or 'www.modelscope.cn'
    modelscope = domain if '://' in domain else 'https://' + domain
    return {'allow_network_assets':allow,
            'offline_flags':{name:env.get(name) for name in OFFLINE_FLAGS},
            'endpoints':{
                'huggingface':_endpoint(env.get('HF_ENDPOINT') or 'https://huggingface.co'),
                'modelscope':_endpoint(modelscope)},
            'asset_manifest_path':str(Path(manifest).resolve()) if manifest else None,
            'network_scope':'live SDK Hub metadata, redirects and asset requests; no point-in-time remote content guarantee' if allow else 'SDK offline mode; no online input acceptance',
            'device_support_granted':False}


def valid_policy(value):
    try:
        return (type(value) is dict and type(value['allow_network_assets']) is bool
                and value['offline_flags'] == offline_environment(value['allow_network_assets'])
                and value['device_support_granted'] is False
                and bool(value['asset_manifest_path']) == value['allow_network_assets'])
    except (KeyError, TypeError, ValueError):
        return False


def _external(path):
    path = Path(path).expanduser().resolve(strict=True)
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Input manifests and caches must be external to the checkout')
    return path


def _file(path):
    before = path.stat()
    digest = _sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino, before.st_dev) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino, after.st_dev):
        raise ValueError('Input file changed during hashing: ' + str(path))
    return {'bytes':after.st_size, 'sha256':digest, 'resolved_path':str(path.resolve(strict=True))}


def _json_file(path):
    # The digest must identify the very payload parsed, not a separate read.
    before, bound = path.stat(), path.resolve(strict=True)
    payload = path.read_bytes()
    after = path.stat()
    fields = ('st_size','st_mtime_ns','st_ctime_ns','st_ino','st_dev')
    if (tuple(getattr(before,k) for k in fields) != tuple(getattr(after,k) for k in fields)
            or path.resolve(strict=True) != bound):
        raise ValueError('Input JSON changed during reading: ' + str(path))
    return hashlib.sha256(payload).hexdigest(), json.loads(payload.decode('utf-8'))


def _directory_alias(path, root):
    """Bind an existing link; its real target must also be walked normally."""
    before = path.lstat()
    if not stat.S_ISLNK(before.st_mode):
        raise ValueError('Cache directory alias is no longer a symbolic link')
    link = os.readlink(path)
    target = path.resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_dir():
        raise ValueError('Cache directory alias escapes its declared root')
    if target == path.parent or target in path.parent.parents:
        raise ValueError('Cyclic cache directory alias is not allowed')
    target_stat = target.stat()
    fields = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if (tuple(getattr(before, key) for key in fields) !=
            tuple(getattr(path.lstat(), key) for key in fields)
            or os.readlink(path) != link or path.resolve(strict=True) != target):
        raise ValueError('Cache directory alias changed while reading')
    return {'link_target': link, 'resolved_target': str(target),
            'link_identity': {key: getattr(before, key) for key in fields},
            'target_identity': {key: getattr(target_stat, key) for key in fields}}


def _cache_aliases(root):
    aliases = {}
    for folder, directories, _ in os.walk(root, followlinks=False):
        directory = Path(folder)
        if directory.resolve(strict=True) != directory:
            raise ValueError('Cache traversal directory changed to an alias')
        for name in directories:
            alias = directory/name
            if alias.is_symlink():
                aliases[alias] = _directory_alias(alias, root)
    return aliases


def snapshot(manifest, expected=None):
    """Read all declared roots, required file bytes and original input receipts.

    Failures are returned as facts so the caller can persist after evidence even
    when a test or the validation itself fails. Callers must require verified.
    """
    result = {'verified':False, 'errors':[], 'cache_files':{}, 'input_receipts':[],
              'directory_alias_policy':None, 'cache_directory_aliases':{}}
    try:
        path = _external(manifest)
        result['manifest_path'] = str(path)
        result['manifest_sha256'], data = _json_file(path)
        if type(data.get('schema_version')) is not int or data['schema_version'] != 1 or not data.get('cache_roots') or not data.get('immutable_files') or not data.get('input_receipts'):
            raise ValueError('Asset manifest requires schema1, cache_roots, immutable_files and input_receipts')
        if 'directory_alias_policy' in data and data['directory_alias_policy'] != DIRECTORY_ALIAS_POLICY:
            raise ValueError('Unknown cache directory alias policy')
        result['directory_alias_policy'] = data.get('directory_alias_policy')
        roots = [_external(value) for value in data['cache_roots']]
        if (len(set(roots)) != len(roots) or any(not root.is_dir() for root in roots)
                or any(a != b and a in b.parents for a in roots for b in roots)):
            raise ValueError('Cache roots must be unique existing directories')
        result['cache_roots'] = list(map(str,roots))
        for index, root in enumerate(roots):
            visited, aliases = set(), {}
            initial_aliases = (_cache_aliases(root)
                               if result['directory_alias_policy'] == DIRECTORY_ALIAS_POLICY else {})
            for folder, directories, names in os.walk(root, followlinks=False):
                directory = Path(folder)
                if directory.resolve(strict=True) != directory:
                    raise ValueError('Cache traversal directory changed to an alias')
                visited.add(directory)
                for name in directories:
                    alias = directory/name
                    if not alias.is_symlink():
                        continue
                    if result['directory_alias_policy'] != DIRECTORY_ALIAS_POLICY:
                        raise ValueError('Symlink cache directories require a directly declared resolved root')
                    facts = _directory_alias(alias, root)
                    if initial_aliases.get(alias) != facts:
                        raise ValueError('Cache directory alias changed during inventory')
                    aliases[alias] = facts
                for name in sorted(names):
                    candidate = Path(folder)/name
                    resolved = candidate.resolve(strict=True)
                    if not resolved.is_relative_to(root) or not resolved.is_file():
                        raise ValueError('Cache file escapes its declared root')
                    facts = _file(candidate)
                    if not Path(facts['resolved_path']).is_relative_to(root):
                        raise ValueError('Cache file binding changed outside its declared root')
                    result['cache_files'][str(index) + '/' + candidate.relative_to(root).as_posix()] = facts
            if set(aliases) != set(initial_aliases):
                raise ValueError('Cache directory aliases changed during inventory')
            for alias, facts in aliases.items():
                if Path(facts['resolved_target']) not in visited:
                    raise ValueError('Cache directory alias target was not fully traversed')
                if _directory_alias(alias, root) != facts:
                    raise ValueError('Cache directory alias changed during inventory')
                result['cache_directory_aliases'][str(index) + '/' + alias.relative_to(root).as_posix()] = dict(
                    facts, target_fully_traversed=True)
        for item in data['immutable_files']:
            relative = PurePosixPath(item['path'])
            index = item['root']
            if (type(index) is not int or not 0 <= index < len(roots) or relative.is_absolute()
                    or '..' in relative.parts or '\\' in item['path'] or ':' in item['path']):
                raise ValueError('Invalid immutable cache path')
            actual = result['cache_files'].get(str(index) + '/' + relative.as_posix())
            if (actual is None or type(item['bytes']) is not int or item['bytes'] < 0
                    or actual['bytes'] != item['bytes'] or actual['sha256'] != item['sha256']):
                raise ValueError('Immutable input file changed or is missing: ' + relative.as_posix())
        for item in data['input_receipts']:
            kind=item.get('kind','dataset')
            if kind=='processor-only-v1':
                from processor_inputs import validate
                result['input_receipts'].append(validate(item,roots,result['cache_files'],data['immutable_files']))
                continue
            if kind!='dataset':
                raise ValueError('Unknown input preparation receipt kind')
            receipt = _external(item['path'])
            digest, original = _json_file(receipt)
            if digest != item['sha256']:
                raise ValueError('Original input preparation receipt changed')
            if original.get('status') != 'asset_load_completed' or original.get('installation_identity_verified') is not True:
                raise ValueError('Input receipt did not complete its guarded preparation')
            for key in ('dataset','rows','content_sha256'):
                if original.get(key) != item[key]:
                    raise ValueError('Input preparation identity contradicts manifest: ' + key)
            result['input_receipts'].append({'path':str(receipt),'sha256':digest,
                **{key:item[key] for key in ('dataset','rows','content_sha256')}})
        if expected is not None:
            for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts','directory_alias_policy'):
                if result.get(key) != expected.get(key):
                    raise ValueError('Input identity changed: ' + key)
        result['verified'] = True
    except Exception as error:
        result['errors'].append({'error_type':type(error).__name__, 'error':str(error)})
    if expected is not None:
        before, after = expected.get('cache_files',{}), result['cache_files']
        result['changes'] = {'added':sorted(set(after)-set(before)), 'removed':sorted(set(before)-set(after)),
            'modified':sorted(key for key in set(before)&set(after) if before[key] != after[key])}
        before = expected.get('cache_directory_aliases',{})
        after = result['cache_directory_aliases']
        result['directory_alias_changes'] = {'added':sorted(set(after)-set(before)), 'removed':sorted(set(before)-set(after)),
            'modified':sorted(key for key in set(before)&set(after) if before[key] != after[key])}
    result['remote_content_immutability_proven'] = False
    return result


def working_directory_inventory(directory, asset_snapshot, expected=None):
    """Bind every pre-existing working-directory file to one manifest cache root."""
    path = Path(directory).expanduser()
    if path.is_symlink():
        raise ValueError('External test working directory cannot be a symlink')
    requested = path.absolute()
    path = _external(path)
    if requested != path:
        raise ValueError('External test working directory path cannot traverse symlinks or parent aliases')
    if not path.is_dir() or not asset_snapshot.get('verified'):
        raise ValueError('External test working directory requires a verified asset manifest')
    roots = [Path(value) for value in asset_snapshot.get('cache_roots', [])]
    matches = [index for index, root in enumerate(roots) if root == path]
    if len(matches) != 1:
        raise ValueError('External test working directory must be an exact declared cache root')
    index = matches[0]
    bound = {key.split('/', 1)[1]: value for key, value in asset_snapshot.get('cache_files', {}).items()
             if key.startswith(str(index) + '/')}
    manifest_path = Path(asset_snapshot['manifest_path'])
    manifest_digest, manifest = _json_file(manifest_path)
    if manifest_digest != asset_snapshot.get('manifest_sha256'):
        raise ValueError('External test working-directory manifest changed')
    declared = {item['path']: {'bytes':item['bytes'], 'sha256':item['sha256']}
                for item in manifest.get('immutable_files', []) if item.get('root') == index}
    if expected is not None:
        if expected.get('path') != str(path) or expected.get('cache_root_index') != index:
            raise ValueError('External test working directory changed identity')
        files = expected.get('files')
        if type(files) is not dict or not files:
            raise ValueError('External test working-directory input receipt is missing')
        for folder, directories, names in os.walk(path, followlinks=False):
            parent = Path(folder)
            if parent.is_symlink() or parent.resolve(strict=True) != parent:
                raise ValueError('External test working directory contains a symlink')
            if any((parent/name).is_symlink() for name in directories+names):
                raise ValueError('External test working directory contains a symlink')
        for relative, facts in files.items():
            candidate = path/PurePosixPath(relative)
            if (not candidate.is_relative_to(path) or candidate.is_symlink()
                    or not candidate.is_file()):
                raise ValueError('External test working-directory input disappeared or became a symlink')
            current = _file(candidate)
            expected_facts = {'bytes':current['bytes'], 'sha256':current['sha256']}
            manifest_facts = bound.get(relative)
            declared_facts = declared.get(relative)
            if expected_facts != facts or manifest_facts is None or any(
                    manifest_facts[key] != facts[key] for key in ('bytes', 'sha256')) or declared_facts != facts:
                raise ValueError('External test working-directory input changed: '+relative)
        return {'path':str(path), 'cache_root_index':index, 'files':dict(sorted(files.items()))}
    actual = {}
    actual_directories = set()
    for folder, directories, names in os.walk(path, followlinks=False):
        parent = Path(folder)
        if parent.is_symlink() or parent.resolve(strict=True) != parent:
            raise ValueError('External test working directory contains a symlink')
        for name in list(directories):
            child = parent/name
            if child.is_symlink():
                raise ValueError('External test working directory contains a symlink')
            actual_directories.add(child.relative_to(path).as_posix())
        for name in names:
            candidate = parent/name
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError('External test working directory contains a non-regular file')
            relative = candidate.relative_to(path).as_posix()
            facts = _file(candidate)
            actual[relative] = {'bytes':facts['bytes'], 'sha256':facts['sha256']}
    if actual != {relative: {'bytes': facts['bytes'], 'sha256': facts['sha256']}
                  for relative, facts in bound.items()}:
        raise ValueError('External test working directory differs from its manifest-bound files')
    if actual != declared:
        raise ValueError('External test working directory contains files not declared immutable in its manifest')
    required_directories = {parent.as_posix() for relative in actual for parent in PurePosixPath(relative).parents
                            if parent.as_posix() != '.'}
    if actual_directories != required_directories:
        raise ValueError('External test working directory contains empty or unbound directories')
    if not actual:
        raise ValueError('External test working directory must contain manifest-bound files')
    return {'path':str(path), 'cache_root_index':index,
            'files':dict(sorted(actual.items()))}


def verify_working_directory_record(record):
    """Verify parent/worker CWD and complete local-input hash receipts."""
    parent = record.get('launcher_working_directory')
    worker = record.get('working_directory')
    if parent is None and worker is None:
        return None
    if type(parent) is not dict or type(worker) is not dict:
        raise ValueError('External test working-directory receipt is incomplete')
    if not valid_policy(record.get('launcher_asset_access_policy')) or not record['launcher_asset_access_policy']['allow_network_assets']:
        raise ValueError('External test working directory requires explicit live asset policy')
    from pathlib import PurePosixPath
    for value in (parent, worker):
        if (type(value.get('path')) is not str or not Path(value['path']).is_absolute()
                or Path(value['path']).is_symlink() or Path(value['path']).resolve() != Path(value['path'])
                or Path(value['path']) == ROOT or ROOT in Path(value['path']).parents
                or type(value.get('cache_root_index')) is not int or value['cache_root_index'] < 0
                or type(value.get('before')) is not dict or type(value.get('after')) is not dict
                or value['before'] != value['after']):
            raise ValueError('External test working-directory identity is invalid or changed')
        if (value['before'].get('path') != value['path']
                or value['before'].get('cache_root_index') != value['cache_root_index']):
            raise ValueError('External test working-directory before identity differs from its outer receipt')
        files = value['before'].get('files')
        if type(files) is not dict or not files:
            raise ValueError('External test working-directory hash inventory is missing')
        for relative, facts in files.items():
            item = PurePosixPath(relative)
            if (not relative or item.is_absolute() or '..' in item.parts or '\\' in relative
                    or type(facts) is not dict or type(facts.get('bytes')) is not int
                    or facts['bytes'] < 0 or type(facts.get('sha256')) is not str
                    or re.fullmatch('[0-9a-f]{64}', facts['sha256']) is None):
                raise ValueError('External test working-directory file receipt is invalid')
    if parent['path'] != worker['path'] or parent['cache_root_index'] != worker['cache_root_index'] or parent['before'] != worker['before']:
        raise ValueError('Launcher and worker working-directory receipts differ')
    manifest_path = Path(record['launcher_asset_access_policy']['asset_manifest_path'])
    manifest_digest, manifest = _json_file(manifest_path)
    declared = {item['path']: {'bytes':item['bytes'], 'sha256':item['sha256']}
                for item in manifest.get('immutable_files', [])
                if item.get('root') == parent['cache_root_index']}
    if (manifest_digest != record.get('network_assets_before', {}).get('manifest_sha256')
            or declared != parent['before']['files']):
        raise ValueError('External test working-directory receipt differs from immutable manifest bindings')
    inventories = [record.get('network_assets_before', {}), record.get('network_assets_after', {})]
    launcher_assets = record.get('launcher_network_assets', {})
    inventories.extend([launcher_assets.get('before', {}), launcher_assets.get('after', {})])
    for snapshot_record in inventories:
        if snapshot_record.get('verified') is not True:
            raise ValueError('External test working-directory manifest inventory is unverified')
        index = parent['cache_root_index']
        roots = snapshot_record.get('cache_roots', [])
        if not 0 <= index < len(roots) or roots[index] != parent['path']:
            raise ValueError('External test working directory is not bound to the retained manifest')
        expected = {key.split('/', 1)[1]: {'bytes':facts['bytes'], 'sha256':facts['sha256']}
                    for key, facts in snapshot_record.get('cache_files', {}).items()
                    if key.startswith(str(index) + '/')}
        if any(expected.get(relative) != facts for relative, facts in parent['before']['files'].items()):
            raise ValueError('External test working-directory hashes differ from the retained manifest')
    return {'path':parent['path'], 'cache_root_index':parent['cache_root_index'],
            'file_count':len(parent['before']['files']), 'files':parent['before']['files'],
            'device_support_granted':False}


def _alias_receipt_valid(value):
    """Validate historical alias facts without rereading mutable cache contents."""
    policy = value.get('directory_alias_policy')
    aliases = value.get('cache_directory_aliases', {})
    if policy is None:
        return aliases == {}
    if policy != DIRECTORY_ALIAS_POLICY or type(aliases) is not dict:
        return False
    try:
        roots = [Path(name) for name in value['cache_roots']]
        for key, facts in aliases.items():
            index, relative = key.split('/', 1)
            if str(int(index)) != index or not 0 <= int(index) < len(roots):
                return False
            root = roots[int(index)]
            path = PurePosixPath(relative)
            if (path.is_absolute() or not path.parts or '..' in path.parts
                    or '\\' in relative or ':' in relative):
                return False
            target = Path(facts['resolved_target'])
            parent = (root/relative).parent
            if (not target.is_absolute() or not target.is_relative_to(root)
                    or target == parent or target in parent.parents
                    or type(facts['link_target']) is not str or not facts['link_target']
                    or facts['target_fully_traversed'] is not True):
                return False
            for label in ('link_identity', 'target_identity'):
                identity = facts[label]
                fields = {'st_dev','st_ino','st_mode','st_size','st_mtime_ns','st_ctime_ns'}
                if (type(identity) is not dict or set(identity) != fields
                        or any(type(n) is not int or n < 0 for n in identity.values())):
                    return False
            if (not stat.S_ISLNK(facts['link_identity']['st_mode'])
                    or not stat.S_ISDIR(facts['target_identity']['st_mode'])):
                return False
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def receipt_valid(record, expected_policy, expected_inputs=None, expected_after=None):
    if not valid_policy(expected_policy):
        return False
    if record.get('asset_access_policy_before') != expected_policy or record.get('asset_access_policy_after') != expected_policy:
        return False
    if expected_policy['allow_network_assets']:
        before, after = record.get('network_assets_before',{}), record.get('network_assets_after',{})
        return (before.get('verified') is True and after.get('verified') is True
                and _alias_receipt_valid(before) and _alias_receipt_valid(after)
                and all(before.get(key) == after.get(key) for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts','directory_alias_policy'))
                and (expected_inputs is None or all(before.get(key) == expected_inputs.get(key) for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts','directory_alias_policy','cache_directory_aliases')))
                and (expected_after is None or all(after.get(key) == expected_after.get(key) for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts','directory_alias_policy','cache_directory_aliases'))))
    return True


def verify_alias_record(record):
    """Audit explicit alias manifests using retained parent and worker facts."""
    inventories = [record.get(name,{}) for name in ('network_assets_before','network_assets_after')]
    launcher = record.get('launcher_network_assets', {})
    inventories += [launcher.get(name,{}) for name in ('before','after')]
    claimed = any(item.get('directory_alias_policy') is not None or item.get('cache_directory_aliases') for item in inventories)
    policy = record.get('launcher_asset_access_policy')
    if not valid_policy(policy) or policy['allow_network_assets'] is not True:
        if claimed:
            raise ValueError('Cache directory alias evidence requires explicit live input policy')
        return None
    path = _external(policy['asset_manifest_path'])
    digest, manifest = _json_file(path)
    if not claimed and 'directory_alias_policy' not in manifest:
        return None
    if manifest.get('directory_alias_policy') != DIRECTORY_ALIAS_POLICY:
        raise ValueError('Cache directory alias manifest policy differs')
    roots = list(map(str, [_external(name) for name in manifest['cache_roots']]))
    if not receipt_valid(record, policy, launcher.get('before'), launcher.get('after')):
        raise ValueError('Cache directory alias parent/worker receipts contradict one another')
    for value in inventories:
        if (value.get('verified') is not True or not _alias_receipt_valid(value)
                or value.get('directory_alias_policy') != DIRECTORY_ALIAS_POLICY
                or value.get('manifest_path') != str(path) or value.get('manifest_sha256') != digest
                or value.get('cache_roots') != roots):
            raise ValueError('Cache directory alias identity differs from retained manifest')
    if record.get('measurement_source_sha256',{}).get('tools/asset_access.py') != _sha(Path(__file__)):
        raise ValueError('Cache directory alias observer source differs')
    return {'directory_alias_policy': DIRECTORY_ALIAS_POLICY, 'manifest_sha256': digest,
            'before_aliases': inventories[0]['cache_directory_aliases'],
            'after_aliases': inventories[1]['cache_directory_aliases'],
            'device_support_granted': False}
