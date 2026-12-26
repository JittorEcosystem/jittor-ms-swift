"""Explicit companion recipes for complete pinned official test files only."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = 'support/unit-profiles.json'
SOURCE = 'tools/unit_profiles.py'
_UNSET = object()


def _require(condition, message):
    if not condition:
        raise ValueError('Unit profile: ' + message)


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _profiles(config):
    """Read the single source-guarded declaration, never runtime packages."""
    payload = (ROOT/DECLARATION).read_bytes()
    guard = json.loads((ROOT/'support/results.json').read_bytes())['workflow_tool_sha256']
    _require(guard.get(DECLARATION) == _sha(payload), 'declaration differs from source guard')
    _require(guard.get(SOURCE) == _sha((ROOT/SOURCE).read_bytes()), 'profile tool differs from source guard')
    data = json.loads(payload)
    _require(type(data.get('schema_version')) is int and data['schema_version'] == 2
             and set(data) == {'schema_version', 'profiles'}, 'invalid declaration schema')
    profiles = data['profiles']
    _require(type(profiles) is dict and profiles, 'invalid profile inventory')
    from packaging.version import InvalidVersion, Version
    for profile in profiles.values():
        _require(type(profile) is dict and set(profile) == {'recipe_versions', 'extra_versions', 'files', 'purpose', 'integration', 'allowed_backends'}
                 and type(profile['recipe_versions']) is dict
                 and set(profile['recipe_versions']) == set(config['recipe_versions'])
                 and profile['recipe_versions'].get('trl') == '0.26.2'
                 and type(profile['extra_versions']) is dict
                 and not set(profile['extra_versions']).intersection(config['recipe_versions'])
                 and all(type(n) is str and re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', n)
                         for n in profile['extra_versions'])
                 and type(profile['files']) is dict and profile['files']
                 and type(profile['purpose']) is str and profile['purpose'], 'invalid locked recipe or TRL')
        versions = dict(profile['recipe_versions'], **profile['extra_versions'])
        _require(all(type(v) is str and v for v in versions.values()), 'invalid exact version')
        try:
            for version in versions.values():
                Version(version)
        except InvalidVersion:
            raise ValueError('Unit profile: invalid exact version') from None
        backends = profile['allowed_backends']
        _require(type(backends) is list and backends and all(type(b) is str and b in ('torch', 'jittor') for b in backends)
                 and len(backends) == len(set(backends)), 'invalid allowed backends')
        _require((profile['integration'] is None and 'jittor' not in backends)
                 or type(profile['integration']) is dict, 'candidate requires a real integration')
    return payload, profiles


def _static_nodes(file, source):
    """Reviewed direct functions/methods only; this does not emulate pytest."""
    result = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
            _require(isinstance(node, ast.FunctionDef) and not node.decorator_list,
                     'unsupported dynamic or parametrized collection')
            result.append(file+'::'+node.name)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and n.name.startswith('test_')]
            if methods:
                _require(not node.decorator_list and len(node.bases) == 1
                         and ast.unparse(node.bases[0]) == 'unittest.TestCase',
                         'unsupported inherited or dynamic class collection')
                for method in methods:
                    _require(isinstance(method, ast.FunctionDef) and not method.decorator_list,
                             'unsupported dynamic or parametrized collection')
                    result.append(file+'::'+node.name+'::'+method.name)
    return result


def resolve(config, name=None, nodes=None, *, backend=None):
    """Bind complete files and an explicit backend before any framework import."""
    result = copy.deepcopy(config)
    if name is None:
        return result, None
    payload, profiles = _profiles(config)
    _require(type(name) is str and name in profiles, 'unknown selection')
    profile = profiles[name]
    _require(type(backend) is str and backend in profile['allowed_backends'], 'backend is not allowed by selection')
    _require(type(nodes) is list and nodes and all(type(n) is str and n in profile['files'] for n in nodes)
             and len(nodes) == len(set(nodes)), 'select unique complete allowed files; no node subsets')
    lock = json.loads((ROOT/'upstream/lock.json').read_bytes())
    for file, entry in profile['files'].items():
        _require(type(entry) is dict and set(entry) == {'sha256', 'nodes'}
                 and lock['files_sha256'].get(file) == entry['sha256']
                 and type(entry['nodes']) is list and entry['nodes']
                 and len(entry['nodes']) == len(set(entry['nodes']))
                 and all(type(n) is str and n.startswith(file+'::') for n in entry['nodes']),
                 'official file/source declaration differs')
        source = (ROOT/'upstream/snapshot'/file).read_bytes()
        _require(_sha(source) == entry['sha256'] and entry['nodes'] == _static_nodes(file, source),
                 'incomplete original node declaration')
    result['recipe_versions'] = copy.deepcopy(profile['recipe_versions'])
    result['_unit_extra_versions'] = copy.deepcopy(profile['extra_versions'])
    sources = {}
    if profile['integration'] is not None:
        from unit_integration import validate_declaration
        sources = validate_declaration(profile['integration'], result)
        result.update({key:profile['integration'][key] for key in ('package', 'module', 'version')})
    result['_unit_integration'] = copy.deepcopy(profile['integration'])
    return result, {'name':name, 'path':DECLARATION, 'sha256':_sha(payload), 'upstream_commit':lock['commit'],
                    'declaration':copy.deepcopy(profile), 'integration_source_sha256':sources}


def verify_record(record, expected=_UNSET, measurement=True):
    """Legacy receipts retain their rules; named/current receipts bind exact scope."""
    config = json.loads((ROOT/'compatibility.json').read_bytes())
    value = record.get('unit_profile')
    versions = record.get('recipe_versions', {})
    _require(type(versions) is dict and type(record.get('measurement_source_sha256', {})) is dict,
             'invalid recipe or measurement inventory')
    # A modern recipe cannot erase its selector and masquerade as legacy evidence.
    modern = (str(versions.get('transformers', '')).split('.')[0].isdigit()
              and int(str(versions.get('transformers')).split('.')[0]) >= 5)
    # TF4 profiles are overrides too. Erasing their selectors/measurements must
    # not turn a declared NumPy1.26.0 recipe into an unrelated legacy receipt.
    _, declarations = _profiles(config)
    observed = [versions, record.get('recipe_versions_before'), record.get('recipe_versions_after')]
    for phase in ('before', 'after'):
        identities = record.get('installation_identity_'+phase)
        if type(identities) is dict:
            observed.append({n:identities[n].get('version') for n in config['recipe_versions']
                             if type(identities.get(n)) is dict})
    override = any(p['recipe_versions'] != config['recipe_versions'] and p['recipe_versions'] in observed
                   for p in declarations.values())
    current = ('unit_profile' in record or 'unit_profile_after' in record
               or SOURCE in record.get('measurement_source_sha256', {}) or modern or override)
    if expected is _UNSET and not current:
        return None
    if expected is None and not current:
        _require(versions == config['recipe_versions'], 'unbound worker recipe override')
        return None
    _require('unit_profile' in record, 'missing bound selection')
    name = value.get('name') if type(value) is dict else None
    selected_config, bound = resolve(config, name, record.get('selected_nodes'), backend=record.get('backend'))
    _require(value == bound and record.get('unit_profile_after') == bound,
             'missing, changed or contradictory declaration receipt')
    if expected is not _UNSET:
        _require(bound == expected, 'worker selection differs from launcher')
    _require(versions == selected_config['recipe_versions'], 'reported recipe differs from selection')
    if bound is None:
        for phase in ('before', 'after'):
            identities = record.get('installation_identity_'+phase, {})
            _require(type(identities) is dict and all(not isinstance(identities.get(name), dict)
                     or identities[name].get('version') == version for name, version in versions.items()),
                     'unbound actual installation differs from default recipe')
        return None
    if record.get('backend') == 'jittor':
        actual = {'installation_identity_before':record.get('installation_identity_before', {})}
        check_candidate_requirements(selected_config, actual)
        _require(record.get('unit_profile_dependency_check') == actual['unit_profile_dependency_check'],
                 'candidate dependency proof differs from actual distribution metadata')
        from unit_integration import capture
        for phase in ('before', 'after'):
            _require(record.get('unit_profile_integration_'+phase) == capture(selected_config, record, phase),
                     'actual integration distribution/source proof differs')
        _require(record.get('integration_version') == selected_config['version']
                 and record.get('runtime_source_sha256') == record['unit_profile_integration_before']['module_source_sha256'],
                 'main integration version/source contradicts its actual owner proof')
    if bound['declaration']['integration'] is None:
        _require(bound['integration_source_sha256'] == {} and all(record.get(name) is None for name in
                 ('unit_profile_integration_before', 'unit_profile_integration_after', 'unit_profile_dependency_check',
                  'integration_version', 'runtime_source_sha256', 'framework_identity', 'framework_source_profile',
                  'compat_version')), 'Native selection contains candidate integration proof')
    _require(type(record.get('execution_configuration')) is dict
             and record['execution_configuration'].get('unit_profile') == bound,
             'execution configuration omits selection')
    if 'upstream_commit' in record:
        _require(record['upstream_commit'] == bound['upstream_commit'], 'official source commit differs')
    if 'launcher_exit_code' in record:
        _require(record.get('launcher_unit_profile') == bound, 'launcher selection differs')
    all_versions = dict(versions, **selected_config['_unit_extra_versions'])
    for phase in ('before', 'after'):
        identities = record.get('installation_identity_'+phase, {})
        _require(type(identities) is dict and type(record.get('installation_identity_required')) is list
                 and all(name in record['installation_identity_required']
                     and type(identities.get(name)) is dict and identities[name].get('version') == version
                     for name, version in all_versions.items()), 'actual installed recipe or extra identity differs')
    if record.get('exit_code') == 0:
        complete = {node for file in record['selected_nodes'] for node in bound['declaration']['files'][file]['nodes']}
        _require(type(record.get('collected')) is list and set(record['collected']) == complete
                 and len(record['collected']) == len(complete), 'successful collection is not the complete selected files')
    if measurement:
        sources = record.get('measurement_source_sha256', {})
        _require(sources.get(DECLARATION) == bound['sha256']
                 and sources.get(SOURCE) == _sha((ROOT/SOURCE).read_bytes()),
                 'missing or changed profile measurement source')
        from unit_integration import SOURCE as integration_tool
        _require(sources.get(integration_tool) == _sha((ROOT/integration_tool).read_bytes())
                 and all(sources.get(name) == digest for name, digest in bound['integration_source_sha256'].items()),
                 'missing or changed integration source measurement')
    return bound


def check_candidate_requirements(config, record):
    """Check the real downstream Requires-Dist before importing any framework."""
    from email.parser import BytesParser
    from packaging.requirements import InvalidRequirement, Requirement
    before = record['installation_identity_before']
    owner = config['package']
    metadata = Path(before[owner]['metadata_directory']['path'])/'METADATA'
    payload = metadata.read_bytes()
    _require(_sha(payload) == before[owner]['metadata_files']['METADATA']['sha256'],
             'candidate metadata changed before dependency check')
    errors = []
    for text in BytesParser().parsebytes(payload).get_all('Requires-Dist', []):
        try:
            requirement = Requirement(text)
        except InvalidRequirement:
            record['unit_profile_dependency_check'] = {'owner':owner, 'verified':False,
                'errors':[{'error_type':'InvalidRequirement'}]}
            raise ValueError('Unit profile: invalid candidate dependency metadata') from None
        if requirement.marker is not None and not requirement.marker.evaluate({'extra':''}):
            continue
        name = requirement.name.lower().replace('_', '-')
        value = before.get(name)
        if value is None or not requirement.specifier.contains(value['version'], prereleases=True):
            errors.append({'dependency':name, 'required':str(requirement.specifier),
                           'installed':value.get('version') if value else None})
    record['unit_profile_dependency_check'] = {'owner':owner, 'verified':not errors, 'errors':errors}
    _require(not errors, 'candidate installed Requires-Dist conflicts with selected recipe')
