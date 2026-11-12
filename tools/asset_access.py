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


def policy(allow=False, manifest=None, environ=None, sealed_input_manifest=None):
    env = os.environ if environ is None else environ
    if sealed_input_manifest is not None and (allow or manifest is not None):
        raise ValueError('Sealed local inputs require offline mode and cannot share a live asset manifest')
    if bool(manifest) != bool(allow):
        raise ValueError('--allow-network-assets requires --asset-manifest; offline mode uses only a sealed input manifest')
    domain = env.get('MODELSCOPE_DOMAIN') or 'www.modelscope.cn'
    modelscope = domain if '://' in domain else 'https://' + domain
    result = {'allow_network_assets':allow,
            'offline_flags':{name:env.get(name) for name in OFFLINE_FLAGS},
            'endpoints':{
                'huggingface':_endpoint(env.get('HF_ENDPOINT') or 'https://huggingface.co'),
                'modelscope':_endpoint(modelscope)},
            'asset_manifest_path':str(Path(manifest).resolve()) if manifest else None,
            'network_scope':'live SDK Hub metadata, redirects and asset requests; no point-in-time remote content guarantee' if allow else 'SDK offline mode; no online input acceptance',
            'device_support_granted':False}
    if sealed_input_manifest is not None:
        result['sealed_input_manifest_path'] = str(Path(sealed_input_manifest).resolve())
        result['sealed_input_scope'] = 'offline receipt-bound model snapshots copied as regular files under original model IDs'
    return result


def valid_policy(value):
    try:
        if type(value) is not dict:
            return False
        sealed = value.get('sealed_input_manifest_path')
        if sealed is not None and (value['allow_network_assets'] is not False
                                   or value.get('asset_manifest_path') is not None
                                   or value.get('sealed_input_scope') != 'offline receipt-bound model snapshots copied as regular files under original model IDs'):
            return False
        if 'sealed_input_scope' in value and sealed is None:
            return False
        return (type(value['allow_network_assets']) is bool
                and value['offline_flags'] == offline_environment(value['allow_network_assets'])
                and value['device_support_granted'] is False
                and bool(value['asset_manifest_path']) == value['allow_network_assets']
                and (sealed is None or type(sealed) is str and bool(sealed)))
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


def _model_snapshot_receipt(item, roots, cache_files, immutable_files):
    """Bind an official full snapshot receipt to cache bytes and its literal ID."""
    if type(item.get('model')) is not str or '/' not in item['model']:
        raise ValueError('Model snapshot receipt requires an exact model ID')
    model_path = PurePosixPath(item['model'])
    if (model_path.is_absolute() or any(part in ('', '.', '..') for part in model_path.parts)
            or '\\' in item['model'] or ':' in item['model']):
        raise ValueError('Unsafe original ModelScope ID')
    revision = item.get('requested_revision')
    if type(revision) is not str or not revision or revision.startswith('/') or '\\' in revision or ':' in revision:
        raise ValueError('Model snapshot revision must be an explicit relative revision')
    index = item.get('root')
    relative_text = item.get('snapshot_relative_path', '')
    relative = PurePosixPath(relative_text)
    root_snapshot = relative_text == '.'
    if (type(index) is not int or not 0 <= index < len(roots) or (not relative.parts and not root_snapshot)
            or relative.is_absolute() or '..' in relative.parts or '\\' in relative_text
            or ':' in item['snapshot_relative_path']):
        raise ValueError('Model snapshot must bind one exact root-relative snapshot path')
    snapshot_path = roots[index] if root_snapshot else roots[index]/relative
    if snapshot_path.resolve(strict=True) != snapshot_path or not snapshot_path.is_dir():
        raise ValueError('Model snapshot path must be a physical directory under its declared cache root')
    receipt = _external(item['receipt_path'])
    digest, original = _json_file(receipt)
    if digest != item.get('receipt_sha256'):
        raise ValueError('Original ModelScope snapshot receipt changed')
    if (original.get('model') != item['model']
            or original.get('requested_revision') != revision
            or 'ModelScope official snapshot_download' not in original.get('source', '')
            or Path(original.get('resolved_snapshot_path', '')).resolve(strict=True) != snapshot_path):
        raise ValueError('Official ModelScope snapshot receipt identity differs from manifest')
    source_files = original.get('files')
    if type(source_files) is not dict or not source_files:
        raise ValueError('Official ModelScope receipt has no complete file inventory')
    expected_immutable = {}
    for name, facts in source_files.items():
        suffix = PurePosixPath(name)
        if (not name or suffix.is_absolute() or '..' in suffix.parts or '\\' in name or ':' in name
                or type(facts) is not dict or type(facts.get('bytes')) is not int or facts['bytes'] < 0
                or type(facts.get('sha256')) is not str or re.fullmatch('[0-9a-f]{64}', facts['sha256']) is None):
            raise ValueError('Official ModelScope file receipt is invalid: ' + str(name))
        cache_name = suffix.as_posix() if root_snapshot else (relative/suffix).as_posix()
        cache_facts = cache_files.get(str(index)+'/'+cache_name)
        identity = {'bytes':facts['bytes'], 'sha256':facts['sha256']}
        if (cache_facts is None or cache_facts['bytes'] != identity['bytes']
                or cache_facts['sha256'] != identity['sha256']):
            raise ValueError('Cached model bytes do not match official receipt: '+cache_name)
        expected_immutable[cache_name] = identity
    declared = {entry['path']:{'bytes':entry.get('bytes'),'sha256':entry.get('sha256')}
                for entry in immutable_files if entry.get('root') == index
                and (root_snapshot or PurePosixPath(entry.get('path','')).is_relative_to(relative))}
    if declared != expected_immutable:
        raise ValueError('Model snapshot immutable file map must exactly equal its full official receipt')
    if item.get('file_count') != len(expected_immutable):
        raise ValueError('Model snapshot file count differs from official receipt')
    return {'kind':'model-snapshot-v1', 'model':item['model'], 'requested_revision':revision,
            'receipt_path':str(receipt), 'receipt_sha256':digest, 'root':index,
            'snapshot_relative_path':relative.as_posix(), 'snapshot_path':str(snapshot_path),
            'file_count':len(expected_immutable), 'files':dict(sorted(source_files.items()))}


def _swift_safe_snapshot_receipt(item, roots, cache_files, immutable_files):
    """Bind the retained legacy Swift safe_snapshot_download progress record.

    This is deliberately distinct from the newer standalone ModelScope receipt:
    it preserves the actual producer API/source fields and never rewrites them.
    """
    model = item.get('model')
    if type(model) is not str or '/' not in model:
        raise ValueError('Swift snapshot receipt requires an exact model ID')
    model_path = PurePosixPath(model)
    if (model_path.is_absolute() or any(part in ('', '.', '..') for part in model_path.parts)
            or '\\' in model or ':' in model):
        raise ValueError('Unsafe original ModelScope ID')
    index = item.get('root')
    relative_text = item.get('snapshot_relative_path', '')
    relative = PurePosixPath(relative_text)
    root_snapshot = relative_text == '.'
    if (type(index) is not int or not 0 <= index < len(roots) or (not relative.parts and not root_snapshot)
            or relative.is_absolute() or '..' in relative.parts or '\\' in relative_text
            or ':' in relative_text):
        raise ValueError('Swift snapshot must bind one exact root-relative snapshot path')
    snapshot_path = roots[index] if root_snapshot else roots[index]/relative
    if snapshot_path.resolve(strict=True) != snapshot_path or not snapshot_path.is_dir():
        raise ValueError('Swift model snapshot path must be a physical directory under its declared cache root')
    receipt_path = _external(item['receipt_path'])
    receipt_sha, original = _json_file(receipt_path)
    if receipt_sha != item.get('receipt_sha256'):
        raise ValueError('Original Swift processor acquisition record changed')
    if type(original.get('models')) is not list:
        raise ValueError('Historical Swift acquisition record has no models list')
    matches = [row for row in original['models'] if type(row) is dict and row.get('model') == model]
    if len(matches) != 1:
        raise ValueError('Historical Swift acquisition record must contain exactly one requested model')
    row = matches[0]
    expected_api = 'Unchanged swift.utils.safe_snapshot_download(model,download_model=False)'
    if (row.get('status') != 'downloaded' or row.get('download_model') is not False
            or row.get('requested_revision') is not None
            or row.get('sdk_api') != expected_api
            or row.get('candidate_device_support') is not False
            or type(row.get('source')) is not str
            or re.fullmatch('[0-9a-f]{40}', row['source']) is None
            or not row.get('started_at') or not row.get('finished_at')
            or row.get('snapshot_path') != str(snapshot_path)):
        raise ValueError('Historical Swift acquisition identity or processor-only scope differs')
    if original.get('device_support_granted') is not False:
        raise ValueError('Historical Swift acquisition record grants device support')
    files = row.get('files')
    if type(files) is not dict or not files:
        raise ValueError('Historical Swift acquisition has no complete file inventory')
    expected_immutable = {}
    forbidden_suffixes = {'.bin','.safetensors','.pt','.pth','.ckpt','.onnx','.gguf'}
    for name, facts in files.items():
        suffix = PurePosixPath(name)
        if (not name or suffix.as_posix() != name or suffix.is_absolute()
                or any(part in ('', '.', '..') for part in suffix.parts)
                or '\\' in name or ':' in name or suffix.suffix.lower() in forbidden_suffixes
                or type(facts) is not dict or set(facts) != {'bytes','sha256'}
                or type(facts.get('bytes')) is not int or facts['bytes'] < 0
                or type(facts.get('sha256')) is not str
                or re.fullmatch('[0-9a-f]{64}', facts['sha256']) is None):
            raise ValueError('Historical Swift processor file inventory is invalid or contains weights: '+str(name))
        cache_name = suffix.as_posix() if root_snapshot else (relative/suffix).as_posix()
        cache_facts = cache_files.get(str(index)+'/'+cache_name)
        if (cache_facts is None or cache_facts['bytes'] != facts['bytes']
                or cache_facts['sha256'] != facts['sha256']):
            raise ValueError('Cached Swift processor bytes do not match historical acquisition: '+cache_name)
        expected_immutable[cache_name] = {'bytes':facts['bytes'],'sha256':facts['sha256']}
    declared = {entry['path']:{'bytes':entry.get('bytes'),'sha256':entry.get('sha256')}
                for entry in immutable_files if entry.get('root') == index
                and (root_snapshot or PurePosixPath(entry.get('path','')).is_relative_to(relative))}
    if declared != expected_immutable:
        raise ValueError('Swift snapshot immutable file map must exactly equal its historical acquisition')
    if item.get('file_count') != len(expected_immutable):
        raise ValueError('Swift snapshot file count differs from historical acquisition')
    if original.get('status') not in (None, 'passed'):
        raise ValueError('Historical Swift processor acquisition did not complete successfully')
    return {'kind':'swift-safe-snapshot-v1', 'model':model, 'requested_revision':None,
            'receipt_path':str(receipt_path), 'receipt_sha256':receipt_sha, 'root':index,
            'snapshot_relative_path':relative.as_posix(), 'snapshot_path':str(snapshot_path),
            'source_commit':row['source'], 'sdk_api':row['sdk_api'],
            'file_count':len(expected_immutable), 'files':dict(sorted(files.items()))}


def _local_model_alias_receipt(item, roots, cache_files, immutable_files):
    """Bind a local alias copy to a historical file-only donor inventory.

    This receipt makes no download claim. It verifies the original donor
    manifest, its selected root/path entries, the donor bytes, and the private
    exact-ID copy independently.
    """
    model = item.get('model')
    if (type(model) is not str or model.endswith('//') or '\\' in model or ':' in model
            or model.startswith('/')):
        raise ValueError('Local model alias requires one exact relative literal model ID')
    model_text = model[:-1] if model.endswith('/') else model
    model_path = PurePosixPath(model_text)
    if (len(model_path.parts) < 2 or model_path.as_posix() != model_text
            or '..' in model_path.parts):
        raise ValueError('Unsafe local model alias')
    if item.get('resolution') != 'preexisting-local-directory' or item.get('downloaded') is not False:
        raise ValueError('Local model alias must explicitly record local resolution without download')

    target_root = item.get('root')
    if (type(target_root) is not int or not 0 <= target_root < len(roots)
            or item.get('snapshot_relative_path') != model_text):
        raise ValueError('Local model alias path must equal its literal model ID')
    target_snapshot = roots[target_root]/model_path
    if target_snapshot.resolve(strict=True) != target_snapshot or not target_snapshot.is_dir():
        raise ValueError('Local model alias directory must be a physical path under its declared root')

    donor_manifest_path = _external(item.get('donor_manifest_path', ''))
    donor_digest, donor_manifest = _json_file(donor_manifest_path)
    if donor_digest != item.get('donor_manifest_sha256'):
        raise ValueError('Historical donor manifest changed')
    if type(donor_manifest.get('schema_version')) is not int or donor_manifest['schema_version'] != 1:
        raise ValueError('Historical donor manifest must use schema1')
    donor_roots = donor_manifest.get('cache_roots')
    donor_root_index = item.get('donor_root')
    if (type(donor_roots) is not list or type(donor_root_index) is not int
            or not 0 <= donor_root_index < len(donor_roots)
            or item.get('donor_relative_path') != model_text):
        raise ValueError('Donor root/path must bind the same exact model alias')
    donor_root = _external(donor_roots[donor_root_index])
    donor_snapshot = donor_root/model_path
    if donor_snapshot.resolve(strict=True) != donor_snapshot or not donor_snapshot.is_dir():
        raise ValueError('Historical donor alias must be a physical directory under its declared root')

    source_rows = [entry for entry in donor_manifest.get('immutable_files', [])
                   if type(entry) is dict and entry.get('root') == donor_root_index
                   and type(entry.get('path')) is str
                   and PurePosixPath(entry['path']).is_relative_to(model_path)]
    donor_files = {}
    for entry in source_rows:
        source_name = entry['path']
        source_path = PurePosixPath(source_name)
        if (source_path.is_absolute() or source_path.as_posix() != source_name
                or any(part in ('', '.', '..') for part in source_path.parts)
                or '\\' in source_name or ':' in source_name):
            raise ValueError('Donor manifest alias file path is unsafe')
        relative = source_path.relative_to(model_path).as_posix()
        facts = {'bytes':entry.get('bytes'), 'sha256':entry.get('sha256')}
        if (not relative or relative == '.' or type(facts['bytes']) is not int or facts['bytes'] < 0
                or type(facts['sha256']) is not str
                or re.fullmatch('[0-9a-f]{64}', facts['sha256']) is None or relative in donor_files):
            raise ValueError('Donor manifest has an invalid or duplicate alias file entry')
        donor_files[relative] = facts
    if (not donor_files or type(item.get('file_count')) is not int
            or len(donor_files) != item['file_count']):
        raise ValueError('Donor manifest does not bind the declared alias file count')

    expected_directories = {parent.as_posix() for name in donor_files
                            for parent in PurePosixPath(name).parents if parent.as_posix() != '.'}

    def check_directory(directory, target_index=None):
        found, found_directories = set(), set()
        for folder, directories, names in os.walk(directory, followlinks=False):
            parent = Path(folder)
            if parent.resolve(strict=True) != parent:
                raise ValueError('Local model alias contains an aliased directory')
            if any((parent/name).is_symlink() for name in directories+names):
                raise ValueError('Local model alias contains a symlink')
            found_directories.update((parent/name).relative_to(directory).as_posix()
                                     for name in directories)
            for name in names:
                candidate = parent/name
                file_stat = candidate.stat(follow_symlinks=False)
                if not stat.S_ISREG(file_stat.st_mode):
                    raise ValueError('Local model alias contains a non-file entry')
                relative = candidate.relative_to(directory).as_posix()
                if target_index is None:
                    actual = _file(candidate)
                else:
                    if file_stat.st_nlink != 1:
                        raise ValueError('Private local model alias file must be an independent regular copy')
                    cache_name = (model_path/relative).as_posix()
                    actual = cache_files.get(f'{target_index}/{cache_name}', {})
                expected = donor_files.get(relative)
                if expected is None or any(actual.get(key) != value for key, value in expected.items()):
                    raise ValueError('Local model alias bytes differ from its donor inventory: '+relative)
                found.add(relative)
        if found != donor_files.keys() or found_directories != expected_directories:
            raise ValueError('Local model alias layout differs from its donor inventory')

    check_directory(donor_snapshot)
    check_directory(target_snapshot, target_root)
    target_immutable = {(model_path/name).as_posix():facts for name, facts in donor_files.items()}
    declared = {entry['path']:{'bytes':entry.get('bytes'),'sha256':entry.get('sha256')}
                for entry in immutable_files if entry.get('root') == target_root
                and PurePosixPath(entry.get('path','')).is_relative_to(model_path)}
    if declared != target_immutable:
        raise ValueError('Private alias immutable map must exactly equal the donor file map')

    return {'kind':'local-model-alias-v1', 'model':model, 'requested_revision':None,
            'resolution':'preexisting-local-directory', 'downloaded':False,
            'receipt_path':str(donor_manifest_path), 'receipt_sha256':donor_digest,
            'root':target_root, 'snapshot_relative_path':model_text,
            'snapshot_path':str(target_snapshot), 'source_snapshot_path':str(donor_snapshot),
            'donor_root':donor_root_index, 'donor_relative_path':model_text,
            'file_count':len(donor_files), 'files':dict(sorted(donor_files.items()))}


def snapshot(manifest, expected=None):
    """Read all declared roots, required file bytes and original input receipts.

    Failures are returned as facts so the caller can persist after evidence even
    when a test or the validation itself fails. Callers must require verified.
    """
    result = {'verified':False, 'errors':[], 'cache_files':{}, 'input_receipts':[],
              'directory_alias_policy':None, 'cache_directory_aliases':{},
              'changes':{'added':[],'removed':[],'modified':[]},
              'directory_alias_changes':{'added':[],'removed':[],'modified':[]}}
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
        model_receipts = []
        swift_safe_snapshot_seen = False
        for item in data['input_receipts']:
            kind=item.get('kind','dataset')
            if kind=='processor-only-v1':
                from processor_inputs import validate
                result['input_receipts'].append(validate(item,roots,result['cache_files'],data['immutable_files']))
                continue
            if kind == 'model-snapshot-v1':
                if swift_safe_snapshot_seen:
                    raise ValueError('Sealed model manifest cannot mix historical Swift and official snapshot receipt categories')
                model_receipt = _model_snapshot_receipt(item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','receipt_path','receipt_sha256','root',
                     'snapshot_relative_path','snapshot_path','file_count')})
                continue
            if kind == 'swift-safe-snapshot-v1':
                if len(data['input_receipts']) != 1:
                    raise ValueError('Historical Swift snapshot manifest cannot mix receipt categories')
                swift_safe_snapshot_seen = True
                model_receipt = _swift_safe_snapshot_receipt(item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','receipt_path','receipt_sha256','root',
                     'snapshot_relative_path','snapshot_path','source_commit','sdk_api','file_count')})
                continue
            if kind == 'local-model-alias-v1':
                if len(data['input_receipts']) != 1:
                    raise ValueError('Local model alias manifest cannot mix receipt categories')
                model_receipt = _local_model_alias_receipt(
                    item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','resolution','downloaded','receipt_path',
                     'receipt_sha256','root','snapshot_relative_path','snapshot_path',
                     'source_snapshot_path','donor_root','donor_relative_path','file_count')})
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
        result['model_snapshots'] = model_receipts
        if expected is not None:
            for key in ('manifest_path','manifest_sha256','cache_roots','input_receipts','directory_alias_policy','model_snapshots'):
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


def model_working_directory_inventory(directory, sealed_snapshot, expected=None):
    """Verify regular-file copies of sealed snapshots at their unchanged IDs."""
    requested = Path(directory).expanduser().absolute()
    if requested.is_symlink():
        raise ValueError('Sealed model working directory cannot be a symlink')
    path = _external(directory)
    if requested != path or not path.is_dir() or sealed_snapshot.get('verified') is not True:
        raise ValueError('Sealed model working directory requires a physical directory and verified manifest')
    models = sealed_snapshot.get('model_snapshots')
    if type(models) is not list or not models:
        raise ValueError('Sealed manifest has no verified model snapshots')
    bound = {}
    source_paths = {}
    prefixes = []
    for model in models:
        prefix = PurePosixPath(model['model'])
        if any(prefix == prior or prior in prefix.parents or prefix in prior.parents for prior in prefixes):
            raise ValueError('Model ID working-directory prefixes overlap')
        prefixes.append(prefix)
        for relative, facts in model['files'].items():
            name = (prefix/PurePosixPath(relative)).as_posix()
            if name in bound:
                raise ValueError('Model IDs produce a duplicate working-directory path')
            bound[name] = {'bytes':facts['bytes'], 'sha256':facts['sha256']}
            source_root = model.get('source_snapshot_path', model['snapshot_path'])
            source_paths[name] = Path(source_root)/PurePosixPath(relative)

    def regular_file(relative, facts):
        candidate = path/PurePosixPath(relative)
        if (not candidate.is_relative_to(path) or candidate.is_symlink() or not candidate.is_file()
                or candidate.resolve(strict=True) != candidate):
            raise ValueError('Sealed model working-directory file is missing or not a regular file: '+relative)
        actual = _file(candidate)
        found = {'bytes':actual['bytes'], 'sha256':actual['sha256']}
        if found != facts:
            raise ValueError('Sealed model working-directory bytes differ from receipt: '+relative)
        source = source_paths[relative]
        source_stat, staged_stat = source.stat(), candidate.stat()
        if (source.resolve(strict=True) != source or not source.is_file()
                or (source_stat.st_dev,source_stat.st_ino) == (staged_stat.st_dev,staged_stat.st_ino)):
            raise ValueError('Sealed model file must be an independent regular copy, not a hardlink: '+relative)
        return found

    for folder, directories, names in os.walk(path, followlinks=False):
        parent = Path(folder)
        if parent.is_symlink() or parent.resolve(strict=True) != parent:
            raise ValueError('Sealed model working directory contains a symlink')
        if any((parent/name).is_symlink() for name in directories+names):
            raise ValueError('Sealed model working directory contains a symlink')

    def check_model_subtrees():
        for prefix in prefixes:
            base = path.joinpath(*prefix.parts)
            if not base.is_dir() or base.is_symlink():
                raise ValueError('Original ModelScope ID directory is not materialized: '+prefix.as_posix())
            found, found_dirs = set(), set()
            for folder, directories, names in os.walk(base, followlinks=False):
                parent = Path(folder)
                found_dirs.update((parent/name).relative_to(path).as_posix() for name in directories)
                for name in names:
                    item = parent/name
                    if item.is_symlink() or not item.is_file():
                        raise ValueError('Model ID subtree contains a non-regular file')
                    found.add(item.relative_to(path).as_posix())
            wanted = {name for name in bound if PurePosixPath(name).is_relative_to(prefix)}
            wanted_dirs = {parent.as_posix() for name in wanted for parent in PurePosixPath(name).parents
                           if parent != prefix and parent.is_relative_to(prefix)}
            if found != wanted or found_dirs != wanted_dirs:
                raise ValueError('Model ID subtree differs from its complete snapshot receipt: '+prefix.as_posix())

    if expected is None:
        actual = {}
        all_files, all_directories = set(), set()
        for folder, directories, names in os.walk(path, followlinks=False):
            parent = Path(folder)
            all_directories.update((parent/name).relative_to(path).as_posix() for name in directories)
            for name in names:
                item = parent/name
                if item.is_symlink() or not item.is_file():
                    raise ValueError('Sealed model working directory contains a non-regular file')
                all_files.add(item.relative_to(path).as_posix())
        for relative, facts in bound.items():
            actual[relative] = regular_file(relative, facts)
        if all_files != set(bound):
            raise ValueError('Sealed model working directory contains files outside receipt-bound model IDs')
        required_directories = {parent.as_posix() for name in bound for parent in PurePosixPath(name).parents
                                if parent.as_posix() != '.'}
        if all_directories != required_directories:
            raise ValueError('Sealed model working directory contains empty or unbound directories')
        if actual != bound:
            raise ValueError('Materialized model files differ from the complete sealed snapshot map')
    else:
        if (expected.get('path') != str(path) or expected.get('models') != sorted(model['model'] for model in models)
                or expected.get('files') != bound):
            raise ValueError('Sealed model working-directory identity differs from its initial receipt')
        for relative, facts in bound.items():
            regular_file(relative, facts)
    check_model_subtrees()
    return {'path':str(path), 'models':sorted(model['model'] for model in models),
            'files':dict(sorted(bound.items()))}


def verify_working_directory_record(record):
    """Verify parent/worker CWD and complete local-input hash receipts."""
    if record.get('launcher_sealed_inputs') is not None:
        return verify_model_working_directory_record(record)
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


def verify_model_working_directory_record(record):
    """Reopen offline model receipts and independently audit the staged CWD files."""
    policy = record.get('launcher_asset_access_policy')
    if not valid_policy(policy) or policy.get('allow_network_assets') is not False:
        raise ValueError('Sealed model working directory requires strict offline asset policy')
    manifest_path = _external(policy['sealed_input_manifest_path'])
    parent = record.get('launcher_working_directory')
    worker = record.get('working_directory')
    launcher_assets = record.get('launcher_sealed_inputs')
    if (type(parent) is not dict or type(worker) is not dict or type(launcher_assets) is not dict
            or type(launcher_assets.get('before')) is not dict or type(launcher_assets.get('after')) is not dict):
        raise ValueError('Sealed model working-directory evidence is incomplete')
    before, after = launcher_assets['before'], launcher_assets['after']
    worker_before, worker_after = record.get('sealed_inputs_before'), record.get('sealed_inputs_after')
    if (type(worker_before) is not dict or type(worker_after) is not dict
            or not valid_policy(record.get('asset_access_policy_before'))
            or record.get('asset_access_policy_before') != policy
            or record.get('asset_access_policy_after') != policy):
        raise ValueError('Worker sealed-input policy evidence differs from launcher')
    stable = ('manifest_path','manifest_sha256','cache_roots','input_receipts',
              'directory_alias_policy','cache_directory_aliases','model_snapshots')
    for value in (before, after, worker_before, worker_after):
        if value.get('verified') is not True or value.get('manifest_path') != str(manifest_path):
            raise ValueError('Sealed model input inventory is not verified')
    for left, right in ((before, after), (worker_before, worker_after),
                        (before, worker_before), (after, worker_after)):
        if any(left.get(key) != right.get(key) for key in stable):
            raise ValueError('Sealed model input identity changed across launcher and worker')
    if before.get('changes') != {'added':[],'removed':[],'modified':[]} or after.get('changes') != {'added':[],'removed':[],'modified':[]}:
        raise ValueError('Sealed model cache changed during the official test')
    if (parent.get('path') != worker.get('path') or parent.get('before') != worker.get('before')
            or parent.get('after') != worker.get('after') or parent.get('before') != parent.get('after')):
        raise ValueError('Launcher and worker sealed model CWD receipts differ')
    if parent['before'].get('path') != parent.get('path'):
        raise ValueError('Sealed model working-directory identity differs from its outer receipt')
    current = snapshot(manifest_path, before)
    if current.get('verified') is not True or any(current.get(key) != before.get(key) for key in stable):
        raise ValueError('Sealed model cache no longer matches its launcher receipt')
    audited = model_working_directory_inventory(parent['path'], current, expected=parent['before'])
    if audited != parent['before']:
        raise ValueError('Sealed model working-directory files no longer match their receipt')
    return {'path':parent['path'], 'models':parent['before']['models'],
            'file_count':len(parent['before']['files']), 'files':parent['before']['files'],
            'source_manifest_sha256':current['manifest_sha256'], 'device_support_granted':False}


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


def receipt_valid(record, expected_policy, expected_inputs=None, expected_after=None,
                  expected_sealed_before=None, expected_sealed_after=None):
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
    if expected_policy.get('sealed_input_manifest_path') is not None:
        before, after = record.get('sealed_inputs_before',{}), record.get('sealed_inputs_after',{})
        stable = ('manifest_path','manifest_sha256','cache_roots','input_receipts',
                  'directory_alias_policy','cache_directory_aliases','model_snapshots')
        if (before.get('verified') is not True or after.get('verified') is not True
                or before.get('changes') != {'added':[],'removed':[],'modified':[]}
                or after.get('changes') != {'added':[],'removed':[],'modified':[]}
                or any(before.get(key) != after.get(key) for key in stable)
                or before.get('manifest_path') != expected_policy['sealed_input_manifest_path']
                or (expected_sealed_before is not None and any(before.get(key) != expected_sealed_before.get(key) for key in stable))
                or (expected_sealed_after is not None and any(after.get(key) != expected_sealed_after.get(key) for key in stable))):
            return False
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
