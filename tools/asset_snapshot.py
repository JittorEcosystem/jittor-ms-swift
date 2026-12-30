"""Capture cache files, alias boundaries, model receipts and observed changes."""
import os
from pathlib import Path, PurePosixPath
import stat

from asset_files import json_file
from asset_model_receipts import local_model_alias_receipt, model_snapshot_receipt, swift_safe_snapshot_receipt
from asset_policy import DIRECTORY_ALIAS_POLICY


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


def snapshot(reader, manifest, expected=None):
    """Read all declared roots, required file bytes and original input receipts.

    Failures are returned as facts so the caller can persist after evidence even
    when a test or the validation itself fails. Callers must require verified.
    """
    result = {'verified':False, 'errors':[], 'cache_files':{}, 'input_receipts':[],
              'directory_alias_policy':None, 'cache_directory_aliases':{},
              'changes':{'added':[],'removed':[],'modified':[]},
              'directory_alias_changes':{'added':[],'removed':[],'modified':[]}}
    try:
        path = reader.external(manifest)
        result['manifest_path'] = str(path)
        result['manifest_sha256'], data = json_file(path)
        if type(data.get('schema_version')) is not int or data['schema_version'] != 1 or not data.get('cache_roots') or not data.get('immutable_files') or not data.get('input_receipts'):
            raise ValueError('Asset manifest requires schema1, cache_roots, immutable_files and input_receipts')
        if 'directory_alias_policy' in data and data['directory_alias_policy'] != DIRECTORY_ALIAS_POLICY:
            raise ValueError('Unknown cache directory alias policy')
        result['directory_alias_policy'] = data.get('directory_alias_policy')
        roots = [reader.external(value) for value in data['cache_roots']]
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
                    facts = reader.inspect_file(candidate)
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
                model_receipt = model_snapshot_receipt(reader, item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','receipt_path','receipt_sha256','root',
                     'snapshot_relative_path','snapshot_path','file_count')})
                continue
            if kind == 'swift-safe-snapshot-v1':
                if len(data['input_receipts']) != 1:
                    raise ValueError('Historical Swift snapshot manifest cannot mix receipt categories')
                swift_safe_snapshot_seen = True
                model_receipt = swift_safe_snapshot_receipt(reader, item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','receipt_path','receipt_sha256','root',
                     'snapshot_relative_path','snapshot_path','source_commit','sdk_api','file_count')})
                continue
            if kind == 'local-model-alias-v1':
                kinds = [row.get('kind', 'dataset') for row in data['input_receipts']]
                if kinds.count(kind) != 1 or set(kinds) - {kind, 'dataset'}:
                    raise ValueError('Local model alias manifest accepts one model and optional dataset receipts')
                model_receipt = local_model_alias_receipt(
                    reader, item, roots, result['cache_files'], data['immutable_files'])
                model_receipts.append(model_receipt)
                result['input_receipts'].append({key:model_receipt[key] for key in
                    ('kind','model','requested_revision','resolution','downloaded','receipt_path',
                     'receipt_sha256','root','snapshot_relative_path','snapshot_path',
                     'source_snapshot_path','donor_root','donor_relative_path','file_count')})
                continue
            if kind!='dataset':
                raise ValueError('Unknown input preparation receipt kind')
            receipt = reader.external(item['path'])
            digest, original = json_file(receipt)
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
