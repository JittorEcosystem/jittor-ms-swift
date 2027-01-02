"""Audit retained launcher/worker receipts and reopen their original files."""
from pathlib import Path, PurePosixPath
import re
import stat

from asset_files import json_file
from asset_policy import DIRECTORY_ALIAS_POLICY, valid_policy
from asset_snapshot import snapshot
from asset_working_directory import model_working_directory_inventory
from evidence_io import file_sha256

# The original single observer in the published workflow. It cannot vouch
# for a split implementation or any newly generated component identities.
_LEGACY_OBSERVER = '68ebf25efa6450061ee8830e9958ff5e3dd3222f3d79375e2eff9794dc1b7e93'
ASSET_SOURCES = (
    'tools/asset_access.py', 'tools/asset_files.py', 'tools/asset_model_receipts.py',
    'tools/asset_policy.py', 'tools/asset_snapshot.py', 'tools/asset_verification.py',
    'tools/asset_working_directory.py', 'tools/evidence_io.py',
)


def verify_working_directory_record(reader, record):
    """Verify parent/worker CWD and complete local-input hash receipts."""
    if record.get('launcher_sealed_inputs') is not None:
        return verify_model_working_directory_record(reader, record)
    parent = record.get('launcher_working_directory')
    worker = record.get('working_directory')
    if parent is None and worker is None:
        return None
    if type(parent) is not dict or type(worker) is not dict:
        raise ValueError('External test working-directory receipt is incomplete')
    if not valid_policy(record.get('launcher_asset_access_policy')) or not record['launcher_asset_access_policy']['allow_network_assets']:
        raise ValueError('External test working directory requires explicit live asset policy')
    for value in (parent, worker):
        if (type(value.get('path')) is not str or not Path(value['path']).is_absolute()
                or Path(value['path']).is_symlink() or Path(value['path']).resolve() != Path(value['path'])
                or Path(value['path']) == reader.checkout or reader.checkout in Path(value['path']).parents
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
    manifest_digest, manifest = json_file(manifest_path)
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


def verify_model_working_directory_record(reader, record):
    """Reopen offline model receipts and independently audit the staged CWD files."""
    policy = record.get('launcher_asset_access_policy')
    if not valid_policy(policy) or policy.get('allow_network_assets') is not False:
        raise ValueError('Sealed model working directory requires strict offline asset policy')
    manifest_path = reader.external(policy['sealed_input_manifest_path'])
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
    current = snapshot(reader, manifest_path, before)
    if current.get('verified') is not True or any(current.get(key) != before.get(key) for key in stable):
        raise ValueError('Sealed model cache no longer matches its launcher receipt')
    audited = model_working_directory_inventory(reader, parent['path'], current, expected=parent['before'])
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


def verify_alias_record(reader, record):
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
    path = reader.external(policy['asset_manifest_path'])
    digest, manifest = json_file(path)
    if not claimed and 'directory_alias_policy' not in manifest:
        return None
    if manifest.get('directory_alias_policy') != DIRECTORY_ALIAS_POLICY:
        raise ValueError('Cache directory alias manifest policy differs')
    roots = list(map(str, [reader.external(name) for name in manifest['cache_roots']]))
    if not receipt_valid(record, policy, launcher.get('before'), launcher.get('after')):
        raise ValueError('Cache directory alias parent/worker receipts contradict one another')
    for value in inventories:
        if (value.get('verified') is not True or not _alias_receipt_valid(value)
                or value.get('directory_alias_policy') != DIRECTORY_ALIAS_POLICY
                or value.get('manifest_path') != str(path) or value.get('manifest_sha256') != digest
                or value.get('cache_roots') != roots):
            raise ValueError('Cache directory alias identity differs from retained manifest')
    observed = record.get('measurement_source_sha256', {})
    if not isinstance(observed, dict):
        raise ValueError('Cache directory alias observer source differs')
    legacy = observed.get('tools/asset_access.py') == _LEGACY_OBSERVER
    if legacy:
        if any(name in observed for name in ASSET_SOURCES[1:]):
            raise ValueError('Cache directory alias observer source differs across generations')
    elif any(observed.get(path) != file_sha256(reader.checkout / path) for path in ASSET_SOURCES):
        raise ValueError('Cache directory alias observer source differs')
    return {'directory_alias_policy': DIRECTORY_ALIAS_POLICY, 'manifest_sha256': digest,
            'before_aliases': inventories[0]['cache_directory_aliases'],
            'after_aliases': inventories[1]['cache_directory_aliases'],
            'device_support_granted': False}
