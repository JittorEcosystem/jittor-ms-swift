"""Derive downstream coverage denominators from clean, pinned upstream Git sources.

No downstream or tensor package is imported. A new upstream registry layout must
be taught explicitly; an empty or unresolvable registry is an error, not zero
coverage. Registry members describe registered APIs, never verified support.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
REPOS = ('ms-swift',)
ROOT = Path(__file__).resolve().parents[2]

def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root)] + list(args), text=True).strip()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, value):
    path = Path(path).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Raw inventories and scorecards must be outside the Jittor checkout')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

class SourceRegistry:

    def __init__(self, root, paths):
        self.root = root
        self.trees = {}
        self.constants = {}
        self.members = {}
        for relative in sorted(paths):
            path = root / relative
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=relative)
            self.trees[relative] = tree
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, ast.Assign):
                            for target in item.targets:
                                if isinstance(target, ast.Name):
                                    try:
                                        value = ast.literal_eval(item.value)
                                    except (ValueError, TypeError):
                                        continue
                                    if isinstance(value, str):
                                        self.constants[node.name + '.' + target.id] = value
                                        self.members.setdefault(target.id, set()).add(value)

    def value(self, node):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                key = node.value.id + '.' + node.attr
                if key in self.constants:
                    return self.constants[key]
            values = self.members.get(node.attr, set())
            if len(values) == 1:
                return next(iter(values))
            raise ValueError('Unresolved registry member: ' + node.attr)
        return ast.literal_eval(node)

    def mapping_keys(self, node):
        if isinstance(node, ast.Dict):
            if any((key is None for key in node.keys)):
                raise ValueError('Registry dictionary unpacking needs an explicit extractor')
            return [self.value(key) for key in node.keys]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id in ('OrderedDict', 'dict')) and (len(node.args) == 1) and isinstance(node.args[0], (ast.List, ast.Tuple)):
            return [self.value(pair.elts[0]) for pair in node.args[0].elts]
        raise ValueError('Unsupported registry construction at line %s' % getattr(node, 'lineno', '?'))

    def assignments(self, pattern):
        found = []
        for (relative, tree) in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and re.fullmatch(pattern, target.id):
                            found.append((relative, target.id, node.value))
        return found

def inventory(repo, checkout):
    if repo not in REPOS:
        raise ValueError('Unknown downstream repo: ' + repo)
    checkout = Path(checkout).expanduser().resolve()
    lock = json.loads((ROOT / 'support/training-protocol.json').read_text())
    actual_remote = git(checkout, 'remote', 'get-url', 'origin').removesuffix('.git').replace('git@github.com:', 'https://github.com/')
    if git(checkout, 'rev-parse', 'HEAD') != lock['upstream_commit'] or actual_remote != lock['upstream_repository']:
        raise ValueError('Training protocol requires its exact official upstream commit and remote')
    commit = git(checkout, 'rev-parse', 'HEAD')
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Expected a full upstream commit SHA')
    if git(checkout, 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Upstream checkout is dirty; denominator must match its commit')
    remote = git(checkout, 'remote', 'get-url', 'origin')
    files = git(checkout, 'ls-files', '--', '*.py').splitlines()
    prefix = {'transformers': 'src/transformers/', 'peft': 'src/peft/', 'diffusers': 'src/diffusers/', 'ms-swift': 'swift/', 'verl': 'verl/', 'mmengine': 'mmengine/', 'mmcv': 'mmcv/', 'flash-attention': 'flash_attn/', 'trellis': 'trellis2/', 'vllm': 'vllm/', 'vllm-omni': 'vllm_omni/', 'torchmetrics': 'src/torchmetrics/', 'tensordict': 'tensordict/'}[repo]
    files = [path for path in files if path.startswith(prefix)]
    selected = [path for path in files if '/model/' in path or '/tuners/' in path or path.endswith('model_type.py') or any((part in path for part in ('/cli/', '/arguments/', '/trainers/', '/pipelines/train/')))]
    source = SourceRegistry(checkout, selected)
    axes = []
    used = set()
    declaration_details = None

    def add(axis, name, members, sources):
        if any((row['axis'] == axis for row in axes)):
            raise ValueError('Ambiguous registry axis %s for %s' % (axis, repo))
        members = list(members)
        if not members or not all((isinstance(member, str) and member for member in members)):
            raise ValueError('Empty or invalid %s registry %s' % (repo, name))
        members = sorted(set(members))
        axes.append({'axis': axis, 'registry': name, 'count': len(members), 'members': members, 'sources': sorted(set(sources))})
        used.update(sources)
    (models, model_paths) = ([], [])
    for (path, tree) in source.trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'register_model') and node.args:
                meta = node.args[0]
                if not isinstance(meta, ast.Call):
                    raise ValueError('Dynamic ms-swift model registration in ' + path)
                model = meta.args[0] if meta.args else next((item.value for item in meta.keywords if item.arg == 'model_type'), None)
                if model is None:
                    raise ValueError('Missing model_type in ' + path)
                models.append(source.value(model))
                model_paths.append(path)
    add('model_family', 'register_model(ModelMeta)', models, model_paths)
    mappings = source.assignments('SWIFT_MAPPING')
    add('method', 'SWIFT_MAPPING', [member for (_, _, node) in mappings for member in source.mapping_keys(node)], [path for (path, _, _) in mappings])
    for (symbol, axis) in (('TRAINER_MAPPING', 'trainer'), ('trainer_mapping', 'megatron_trainer'), ('ROUTE_MAPPING', 'entrypoint')):
        mappings = source.assignments(symbol)
        if not mappings:
            raise ValueError('Missing ms-swift training registry: ' + symbol)
        identities = [(path, name) for (path, name, _) in mappings]
        if len(set(identities)) != len(identities):
            raise ValueError('Ambiguous ms-swift training registry: ' + symbol)
        for (path, name, node) in mappings:
            qualified_axis = 'megatron_entrypoint' if symbol == 'ROUTE_MAPPING' and any((part in ('megatron', '_megatron') for part in Path(path).parts)) else axis
            add(qualified_axis, path + ':' + name, source.mapping_keys(node), [path])
    for (field, axis) in (('task_type', 'task'), ('rlhf_type', 'rlhf_method')):
        (members, paths) = ([], [])
        for (path, tree) in source.trees.items():
            if '/arguments/' not in path:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and (node.target.id == field)):
                    continue
                annotation = node.annotation
                if not (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name) and (annotation.value.id == 'Literal')):
                    raise ValueError('Unsupported ms-swift Literal field %s in %s' % (field, path))
                values = annotation.slice
                if hasattr(ast, 'Index') and isinstance(values, ast.Index):
                    values = values.value
                values = values.elts if isinstance(values, ast.Tuple) else [values]
                members.extend((source.value(value) for value in values))
                paths.append(path)
        add(axis, 'arguments Literal ' + field, members, paths)
    version = None
    for relative in files:
        if repo in ('vllm', 'vllm-omni', 'torchmetrics', 'tensordict') and relative not in (prefix + '__init__.py', prefix + 'version.py', prefix + '_version.py', prefix + '__about__.py'):
            continue
        if relative.endswith(('/__init__.py', '/version.py', '/_version.py')) or (repo == 'torchmetrics' and relative == prefix + '__about__.py'):
            tree = ast.parse((checkout / relative).read_text(encoding='utf-8'))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any((isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets)):
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(value, str):
                        version = value
                        used.add(relative)
                        break
            if version:
                break
    if repo == 'verl' and (checkout / 'verl/version/version').is_file():
        version = (checkout / 'verl/version/version').read_text(encoding='utf-8').strip()
        used.add('verl/version/version')
    if repo == 'trellis' and version is None:
        version = 'source@' + commit
    version_source = None
    if repo in ('vllm', 'vllm-omni', 'torchmetrics', 'tensordict') and version is None:
        tags = git(checkout, 'tag', '--points-at', commit).splitlines()
        releases = {tag.lstrip('v') for tag in tags if re.fullmatch('v?\\d+\\.\\d+\\.\\d+', tag)}
        if len(releases) > 1:
            raise ValueError('Ambiguous exact upstream release tags')
        version = next(iter(releases)) if releases else 'source@' + commit
        version_source = {'kind': 'exact-release-tag' if releases else 'source-commit', 'tags': sorted(tags), 'commit': commit}
    result = {'schema_version': 1, 'repo': repo, 'upstream': {'commit': commit, 'remote': remote, 'version': version}, 'scope': 'Source-declared registry members; no member is verified by enumeration.', 'axes': axes, 'sources': [{'path': path, 'sha256': digest(checkout / path)} for path in sorted(used)]}
    if repo in ('mmengine', 'mmcv') and declaration_details is not None:
        result['declaration_details'] = declaration_details
        result['scope'] = 'Bounded source-declared OpenMMLab registry axes; all branches and optional/compiled modules are retained. Other registries are listed separately and have no denominator. Not whole-library coverage or installed runtime availability.'
    result['package_sources'] = [{'path': path, 'sha256': digest(checkout / path)} for path in sorted(files)]
    package_files = git(checkout, 'ls-files', '--', prefix).splitlines()
    result['package_files'] = [{'path': path, 'sha256': digest(checkout / path)} for path in sorted(package_files)]
    if version_source is not None:
        result['upstream']['version_source'] = version_source
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, choices=REPOS)
    parser.add_argument('--checkout', required=True)
    parser.add_argument('--output')
    options = parser.parse_args()
    result = inventory(options.repo, options.checkout)
    if options.output:
        write_json(options.output, result)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
if __name__ == '__main__':
    main()
