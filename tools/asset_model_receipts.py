"""Reopen declared model, Swift safe-snapshot and donor alias receipts."""
import os
from pathlib import Path, PurePosixPath
import re
import stat

from asset_files import json_file


def model_snapshot_receipt(reader, item, roots, cache_files, immutable_files):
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
    receipt = reader.external(item['receipt_path'])
    digest, original = json_file(receipt)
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


def swift_safe_snapshot_receipt(reader, item, roots, cache_files, immutable_files):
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
    receipt_path = reader.external(item['receipt_path'])
    receipt_sha, original = json_file(receipt_path)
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


def local_model_alias_receipt(reader, item, roots, cache_files, immutable_files):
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

    donor_manifest_path = reader.external(item.get('donor_manifest_path', ''))
    donor_digest, donor_manifest = json_file(donor_manifest_path)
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
    donor_root = reader.external(donor_roots[donor_root_index])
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
                    actual = reader.inspect_file(candidate)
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
