"""Explicit input access policy and external cache identities; no SDK imports.

Online metadata/redirects remain live. A before/after file hash cannot prove
which bytes a remote endpoint supplied between the two inventories.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_FLAGS = ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE', 'MODELSCOPE_OFFLINE')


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


def snapshot(manifest, expected=None):
    """Read all declared roots, required file bytes and original input receipts.

    Failures are returned as facts so the caller can persist after evidence even
    when a test or the validation itself fails. Callers must require verified.
    """
    result = {'verified':False, 'errors':[], 'cache_files':{}, 'input_receipts':[]}
    try:
        path = _external(manifest)
        result['manifest_path'] = str(path)
        result['manifest_sha256'], data = _json_file(path)
        if type(data.get('schema_version')) is not int or data['schema_version'] != 1 or not data.get('cache_roots') or not data.get('immutable_files') or not data.get('input_receipts'):
            raise ValueError('Asset manifest requires schema1, cache_roots, immutable_files and input_receipts')
        roots = [_external(value) for value in data['cache_roots']]
        if (len(set(roots)) != len(roots) or any(not root.is_dir() for root in roots)
                or any(a != b and a in b.parents for a in roots for b in roots)):
            raise ValueError('Cache roots must be unique existing directories')
        result['cache_roots'] = list(map(str,roots))
        for index, root in enumerate(roots):
            for folder, directories, names in os.walk(root, followlinks=False):
                # A link to an unvisited subtree is not a complete inventory.
                if any((Path(folder)/name).is_symlink() for name in directories):
                    raise ValueError('Symlink cache directories require a directly declared resolved root')
                for name in sorted(names):
                    candidate = Path(folder)/name
                    resolved = candidate.resolve(strict=True)
                    if not resolved.is_relative_to(root) or not resolved.is_file():
                        raise ValueError('Cache file escapes its declared root')
                    facts = _file(candidate)
                    if not Path(facts['resolved_path']).is_relative_to(root):
                        raise ValueError('Cache file binding changed outside its declared root')
                    result['cache_files'][str(index) + '/' + candidate.relative_to(root).as_posix()] = facts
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
            for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts'):
                if result.get(key) != expected.get(key):
                    raise ValueError('Input identity changed: ' + key)
        result['verified'] = True
    except Exception as error:
        result['errors'].append({'error_type':type(error).__name__, 'error':str(error)})
    if expected is not None:
        before, after = expected.get('cache_files',{}), result['cache_files']
        result['changes'] = {'added':sorted(set(after)-set(before)), 'removed':sorted(set(before)-set(after)),
            'modified':sorted(key for key in set(before)&set(after) if before[key] != after[key])}
    result['remote_content_immutability_proven'] = False
    return result


def receipt_valid(record, expected_policy, expected_inputs=None):
    if not valid_policy(expected_policy):
        return False
    if record.get('asset_access_policy_before') != expected_policy or record.get('asset_access_policy_after') != expected_policy:
        return False
    if expected_policy['allow_network_assets']:
        before, after = record.get('network_assets_before',{}), record.get('network_assets_after',{})
        return (before.get('verified') is True and after.get('verified') is True
                and all(before.get(key) == after.get(key) for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts'))
                and (expected_inputs is None or all(before.get(key) == expected_inputs.get(key) for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts'))))
    return True
