"""Bind an explicit dependency recipe to real metadata, RECORD and source bytes."""
import base64
import csv
import hashlib
from email.parser import BytesParser
import importlib
import importlib.util
from importlib.metadata import PathDistribution
import io
import json
from pathlib import Path, PurePosixPath
import re
import tomllib

from evidence_io import file_sha256 as _sha
from support_history import matches_results

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'tools/unit_integration.py'


def _require(condition, message):
    if not condition:
        raise ValueError('Unit integration: ' + message)


def _root(integration):
    _require(type(integration) is dict and set(integration) == {'package', 'module', 'version', 'source_root'},
             'invalid distribution declaration')
    _require(all(type(value) is str and value for value in integration.values()), 'empty declaration field')
    _require(re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*', integration['package'])
             and re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]*', integration['module']), 'invalid distribution or module')
    relative = integration['source_root']
    parts = PurePosixPath(relative).parts
    _require(parts and parts[0] == 'recipes' and '\\' not in relative and ':' not in relative
             and not PurePosixPath(relative).is_absolute() and '..' not in parts,
             'source root must be a contained recipe directory')
    root = ROOT / relative
    _require(root.is_dir() and root.resolve().is_relative_to(ROOT.resolve()), 'missing contained source root')
    _require(not any((ROOT.joinpath(*parts[:index])).is_symlink() for index in range(1, len(parts)+1)),
             'symlink recipe source root')
    return root


def source_inventory(integration):
    root = _root(integration)
    result = {}
    for path in sorted(root.rglob('*')):
        _require(not path.is_symlink(), 'symlink in recipe source')
        if path.is_file():
            _require('__pycache__' not in path.parts and path.suffix != '.pyc', 'cache payload in recipe source')
            result[path.relative_to(ROOT).as_posix()] = _sha(path)
    return result


def _requirements(values):
    from packaging.requirements import InvalidRequirement, Requirement
    result = set()
    for value in values:
        try:
            requirement = Requirement(value)
        except InvalidRequirement:
            raise ValueError('Unit integration: invalid dependency declaration') from None
        _require(not requirement.extras and requirement.marker is None, 'conditional recipe dependency')
        normalized = str(requirement)
        _require(normalized not in result, 'duplicate recipe dependency')
        result.add(normalized)
    return result


def _validate_observers(marker, historical, guard):
    # Check the current observers without changing the historical recipe hashes.
    _require(marker.get('schema') in ('jittor-ms-swift-source-qualification-v1',
                                       'jittor-ms-swift-source-qualification-v2')
             and marker.get('status') == 'pending'
             and marker.get('historical_evidence_reused_for_new_source') is False
             and matches_results(marker, historical),
             'observer source bridge differs from historical result')
    current = hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest()
    expected = {'historical_sha256': guard[SOURCE], 'current_sha256': current}
    _require(marker.get('workflow_source_updates', {}).get(SOURCE) == expected,
             'integration tool differs from source guard')
    for helper in ('tools/evidence_io.py', 'tools/support_history.py'):
        _require(marker.get('workflow_source_additions', {}).get(helper)
                 == hashlib.sha256((ROOT / helper).read_bytes()).hexdigest(),
                 'integration hash helper differs from source guard')


def validate_declaration(integration, config):
    root = _root(integration)
    files = source_inventory(integration)
    historical = (ROOT / 'support/results.json').read_bytes()
    guard = json.loads(historical)['workflow_tool_sha256']
    observers = (SOURCE, 'tools/evidence_io.py')
    if not all(guard.get(name) == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
               for name in observers):
        marker = json.loads((ROOT / 'support/source-qualification.json').read_bytes())
        _validate_observers(marker, historical, guard)
    _require(files and all(guard.get(name) == digest for name, digest in files.items()),
             'recipe source differs from source guard')
    project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    _require(project['name'] == integration['package'] and project['version'] == integration['version']
             and not project.get('entry-points') and not project.get('scripts')
             and not project.get('optional-dependencies'), 'recipe identity or inert boundary differs')
    expected = [name + '==' + version for name, version in
                dict(config['recipe_versions'], **config['_unit_extra_versions']).items() if name != 'ms-swift']
    expected += ['jittor==' + config['framework_version'], 'jittor-compat==' + config['compat_version'],
                 'ms-swift @ https://codeload.github.com/modelscope/ms-swift/tar.gz/' + config['upstream_commit']]
    _require(_requirements(project['dependencies']) == _requirements(expected), 'recipe project dependencies differ')
    module = root / integration['module'] / '__init__.py'
    _require(module.is_file(), 'missing declared recipe module')
    return files


def capture(config, record, phase='before'):
    """Reopen physical files only; an auditor never imports the recipe or an SDK."""
    integration = config['_unit_integration']
    sources = validate_declaration(integration, config)
    _require('jittor-ms-swift' in record['installation_identity_' + phase]
             and record['installation_identity_' + phase]['jittor-ms-swift'] is None,
             'modern prefix must not inherit the old integration distribution')
    identity = record['installation_identity_' + phase].get(integration['package'])
    _require(type(identity) is dict and identity.get('version') == integration['version'],
             'missing actual recipe distribution or version')
    directory = Path(identity['metadata_directory']['path'])
    distribution = PathDistribution(directory)
    metadata, record_path = directory / 'METADATA', directory / 'RECORD'
    for name, path in [('METADATA', metadata), ('RECORD', record_path)]:
        _require(path.is_file() and not path.is_symlink()
                 and _sha(path) == identity['metadata_files'][name]['sha256'], 'recipe metadata changed')
    message = BytesParser().parsebytes(metadata.read_bytes())
    project = tomllib.loads((_root(integration) / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    _require(message['Name'] == integration['package'] and message['Version'] == integration['version'],
             'actual recipe name/version differs')
    _require(_requirements(message.get_all('Requires-Dist', [])) == _requirements(project['dependencies']),
             'actual Requires-Dist differs from recipe source')
    site = Path(identity['installation_root']['path']).resolve()
    module = Path(distribution.locate_file(integration['module']))
    _require(module.resolve().is_relative_to(site) and module.is_dir() and not module.is_symlink(),
             'recipe module is outside its distribution owner')
    from check_support import runtime_inventory
    actual = runtime_inventory(module.parent, integration['module'])
    expected = runtime_inventory(_root(integration), integration['module'])
    _require(actual == expected and actual, 'installed recipe payload differs from source')
    owned = {}
    for row in csv.reader(io.StringIO(record_path.read_text(encoding='utf-8'))):
        _require(len(row) == 3 and row[0] not in owned, 'invalid or duplicate RECORD row')
        name, digest, size = row
        parts = PurePosixPath(name).parts
        _require(parts and not PurePosixPath(name).is_absolute() and '..' not in parts
                 and '\\' not in name and ':' not in name, 'recipe RECORD escapes its owner')
        _require(parts[0] in (integration['module'], directory.name), 'recipe RECORD owns an unrelated package')
        path = Path(distribution.locate_file(name))
        _require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(site),
                 'missing or unowned recipe RECORD file')
        if not digest:
            bytecode = (path.suffix == '.pyc' and path.parent.name == '__pycache__'
                        and path.parent.parent.joinpath(path.name.split('.')[0] + '.py').is_file()
                        and path.resolve().is_relative_to(module.resolve()))
            _require(not size and (path.resolve() == record_path.resolve() or bytecode), 'unhashed recipe payload')
        else:
            _require(digest.startswith('sha256=') and size.isdecimal()
                     and path.stat().st_size == int(size), 'recipe RECORD size/hash algorithm differs')
            expected_digest = base64.urlsafe_b64encode(bytes.fromhex(_sha(path))).decode().rstrip('=')
            _require(digest == 'sha256=' + expected_digest, 'recipe RECORD bytes differ')
        owned[name] = _sha(path)
    _require(set(actual) <= set(owned) and metadata.resolve().relative_to(site).as_posix() in owned,
             'recipe module or METADATA absent from RECORD')
    return dict(distribution=integration['package'], module=integration['module'], version=integration['version'],
                source_root=integration['source_root'], source_sha256=sources,
                module_file=str((module / '__init__.py').resolve()), module_source_sha256=actual,
                record_files_sha256=owned)


def bind_import(config, proof):
    """Only the source-verified inert recipe module may satisfy this selection."""
    name = config['module']
    spec = importlib.util.find_spec(name)
    _require(spec is not None and spec.origin and str(Path(spec.origin).resolve()) == proof['module_file'],
             'selected import is not owned by its recipe distribution')
    module = importlib.import_module(name)
    _require(str(Path(module.__file__).resolve()) == proof['module_file']
             and module.__version__ == config['version'], 'imported recipe identity differs')
    expected = dict(config['recipe_versions'], **config['_unit_extra_versions'],
                    **{'jittor': config['framework_version'], 'jittor-compat': config['compat_version']})
    _require(module.check_versions() == expected, 'imported recipe version contract differs')
