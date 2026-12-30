"""Inventory staged input files inside a test working directory."""
import os
from pathlib import Path, PurePosixPath

from asset_files import json_file


def working_directory_inventory(reader, directory, asset_snapshot, expected=None):
    """Bind every pre-existing working-directory file to one manifest cache root."""
    path = Path(directory).expanduser()
    if path.is_symlink():
        raise ValueError('External test working directory cannot be a symlink')
    requested = path.absolute()
    path = reader.external(path)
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
    manifest_digest, manifest = json_file(manifest_path)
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
            current = reader.inspect_file(candidate)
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
            facts = reader.inspect_file(candidate)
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


def model_working_directory_inventory(reader, directory, sealed_snapshot, expected=None):
    """Verify regular-file copies of sealed snapshots at their unchanged IDs."""
    requested = Path(directory).expanduser().absolute()
    if requested.is_symlink():
        raise ValueError('Sealed model working directory cannot be a symlink')
    path = reader.external(directory)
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
        actual = reader.inspect_file(candidate)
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
