"""Static Swift registry extraction; adapted from Jittor registry_inventory.py.

Original Jittor helper is Apache-2.0 licensed (repository LICENSE.txt).
No downstream package is imported. Unknown/dynamic registry layouts fail closed.
"""
import ast
import re
from pathlib import Path

class SourceRegistry:
    def __init__(self, root, paths):
        self.root = root
        self.trees = {}
        self.constants = {}
        self.members = {}
        for relative in sorted(paths):
            path = root / relative
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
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
                                        self.constants[node.name + "." + target.id] = value
                                        self.members.setdefault(target.id, set()).add(value)

    def value(self, node):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                key = node.value.id + "." + node.attr
                if key in self.constants:
                    return self.constants[key]
            # ModelType aggregates constants through multiple inheritance.
            # Resolve inherited enum members only when the value is unambiguous.
            values = self.members.get(node.attr, set())
            if len(values) == 1:
                return next(iter(values))
            raise ValueError("Unresolved registry member: " + node.attr)
        return ast.literal_eval(node)

    def mapping_keys(self, node):
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise ValueError("Registry dictionary unpacking needs an explicit extractor")
            return [self.value(key) for key in node.keys]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("OrderedDict", "dict") and len(node.args) == 1
                and isinstance(node.args[0], (ast.List, ast.Tuple))):
            return [self.value(pair.elts[0]) for pair in node.args[0].elts]
        raise ValueError("Unsupported registry construction at line %s" % getattr(node, "lineno", "?"))

    def assignments(self, pattern):
        found = []
        for relative, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and re.fullmatch(pattern, target.id):
                            found.append((relative, target.id, node.value))
        return found



def extract(root, paths):
    selected = [path for path in paths if path.startswith('swift/') and path.endswith('.py')
                and ('/model/' in path or '/tuners/' in path or path.endswith('model_type.py')
                     or any(part in path for part in ('/cli/','/arguments/','/trainers/','/pipelines/train/')))]
    source=SourceRegistry(root,selected)
    axes={}
    def add(axis,member,path):
        if not isinstance(member,str) or not member:raise ValueError('Invalid registry member')
        axes.setdefault(axis,{}).setdefault(member,set()).add(path)
    for path,tree in source.trees.items():
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='register_model' and node.args:
                meta=node.args[0]
                if not isinstance(meta,ast.Call):raise ValueError('Dynamic model registration')
                model=meta.args[0] if meta.args else next((item.value for item in meta.keywords if item.arg=='model_type'),None)
                if model is None:raise ValueError('Missing model type')
                add('model_family',source.value(model),path)
    for symbol,axis in [('SWIFT_MAPPING','tuner'),('TRAINER_MAPPING','trainer'),('trainer_mapping','megatron_trainer'),('ROUTE_MAPPING','cli')]:
        mappings=source.assignments(symbol)
        if not mappings:raise ValueError('Missing registry '+symbol)
        for path,name,node in mappings:
            actual='megatron_cli' if symbol=='ROUTE_MAPPING' and any(part in ('megatron','_megatron') for part in Path(path).parts) else axis
            for member in source.mapping_keys(node):add(actual,member,path)
    for field,axis in [('task_type','task'),('rlhf_type','rlhf')]:
        for path,tree in source.trees.items():
            if '/arguments/' not in path:continue
            for node in ast.walk(tree):
                if not isinstance(node,ast.AnnAssign) or not isinstance(node.target,ast.Name) or node.target.id!=field:continue
                annotation=node.annotation
                if not isinstance(annotation,ast.Subscript) or not isinstance(annotation.value,ast.Name) or annotation.value.id!='Literal':
                    raise ValueError('Unsupported Literal field '+field)
                values=annotation.slice.elts if isinstance(annotation.slice,ast.Tuple) else [annotation.slice]
                for value in values:add(axis,source.value(value),path)
    required={'model_family','tuner','trainer','megatron_trainer','cli','megatron_cli','task','rlhf'}
    if set(axes)!=required:raise ValueError('Missing/unknown registry axes: '+repr(set(axes)))
    return [{'axis':axis,'count':len(members),'members':[{'name':name,'sources':sorted(origins)} for name,origins in sorted(members.items())]}
            for axis,members in sorted(axes.items())]
