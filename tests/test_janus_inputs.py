"""Source/host contracts only; no tensor library, model or actual Swift import."""

import ast
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import collections
import collections.abc
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'upstream/snapshot/source/swift/template/templates/deepseek.py'


def frozen_routes():
    """Join actual frozen ModelMeta -> TemplateType -> separate registrations."""
    template_tree = ast.parse(FROZEN.read_bytes())
    constants = ast.parse((ROOT / 'upstream/snapshot/source/swift/template/constant.py').read_bytes())
    values = {}
    for node in ast.walk(constants):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('deepseek_janus', 'deepseek_janus_pro'):
                    values[target.id] = node.value.value
    assert len(values) == 2 and len(set(values.values())) == 2
    owner = next(
        n for n in template_tree.body if isinstance(n, ast.ClassDef) and n.name == 'DeepseekTemplateMeta'
    )
    default = next(n for n in owner.body if isinstance(n, ast.AnnAssign) and n.target.id == 'prompt')
    default_prompt = ast.literal_eval(
        next(k.value.body for k in default.value.keywords if k.arg == 'default_factory')
    )
    routes = {}
    for node in template_tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        if not isinstance(node.value.func, ast.Name) or node.value.func.id != 'register_template':
            continue
        call = node.value.args[0]
        if not isinstance(call, ast.Call) or not call.args or not isinstance(call.args[0], ast.Attribute):
            continue
        name = call.args[0].attr
        if name not in values:
            continue
        cls = next(k.value for k in call.keywords if k.arg == 'template_cls')
        assert isinstance(cls, ast.Name) and cls.id == 'DeepseekJanus'
        prompt = next((ast.literal_eval(k.value) for k in call.keywords if k.arg == 'prompt'), default_prompt)
        routes[values[name]] = {
            'prompt': prompt,
            'frozen_template_cls': 'DeepseekJanus',
            'registration_AST': ast.dump(call, include_attributes=False),
        }
    assert set(routes) == set(values.values())
    models = ast.parse((ROOT / 'upstream/snapshot/source/swift/model/models/deepseek.py').read_bytes())
    pro = [
        n
        for n in ast.walk(models)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == 'ModelMeta'
        and any(isinstance(x, ast.Constant) and x.value == 'deepseek-ai/Janus-Pro-1B' for x in ast.walk(n))
    ]
    assert len(pro) == 1
    selected = next(k.value for k in pro[0].keywords if k.arg == 'template')
    assert isinstance(selected, ast.Attribute) and selected.attr == 'deepseek_janus_pro'
    assert values[selected.attr] in routes
    return routes, values[selected.attr]


def adapter():
    name = '_janus_input_host_contract_fixture'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / 'jittor_ms_swift/janus_inputs.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ordinary_original(module):
    # Compile the actual frozen method in an ordinary Python class. Only its
    # original non-generate super() branch is invoked; no tensor op is executed.
    namespace = {
        '__name__': __name__,
        'HostBase': type(
            'HostBase',
            (),
            {'generate': lambda self, model, *a, **kw: ('ordinary original super delegate', model)},
        ),
    }
    owner = ast.ClassDef(
        name='HostOriginal',
        bases=[ast.Name(id='HostBase', ctx=ast.Load())],
        keywords=[],
        body=[module._generate_node(FROZEN.read_bytes())],
        decorator_list=[],
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[owner], type_ignores=[])),
            '<host-only-original-super-contract>',
            'exec',
        ),
        namespace,
    )
    return namespace['HostOriginal']


class JanusSourceContracts(unittest.TestCase):
    def setUp(self):
        self.api = adapter()

    def test_import_is_inert(self):
        self.assertIsNone(self.api._ACTIVE)
        self.assertFalse({'torch', 'jittor', 'swift', 'timm', 'transformers'} & sys.modules.keys())

    def test_exact_original_source_and_two_allocation_inverse(self):
        raw = FROZEN.read_bytes()
        self.assertEqual(len(raw), 38334)
        self.assertEqual(sha256(raw).hexdigest(), self.api._TEMPLATE_SHA)
        method, proof = self.api._project_generate(raw)
        self.assertTrue(proof['inverse_AST_exactly_original'])
        self.assertEqual(proof['zero_allocation_placements_changed'], 2)
        self.assertFalse(proof['model_CFG_cache_sampling_decoder_or_assertions_changed'])
        cuda = [
            n
            for n in ast.walk(method)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'cuda'
        ]
        self.assertEqual(cuda, [])

    def test_frozen_Pro1B_model_routes_to_its_distinct_original_prompt(self):
        routes, selected = frozen_routes()
        self.assertEqual(set(routes), set(self.api._TEMPLATE_TYPES))
        self.assertEqual(selected, 'deepseek_janus_pro')
        self.assertNotEqual(routes['deepseek_janus']['prompt'], routes[selected]['prompt'])
        self.assertIn('<|User|>', routes[selected]['prompt'][0])

    def test_frozen_registry_selection_and_metadata_copy_contract(self):
        base = ast.parse((ROOT / 'upstream/snapshot/source/swift/template/base.py').read_bytes())
        copied = [
            n
            for n in ast.walk(base)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'template_meta' for t in n.targets)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == 'deepcopy'
        ]
        self.assertTrue(copied)
        register = ast.parse((ROOT / 'upstream/snapshot/source/swift/template/register.py').read_bytes())
        self.assertTrue(
            any(
                isinstance(n, ast.Subscript)
                and isinstance(n.value, ast.Name)
                and n.value.id == 'TEMPLATE_MAPPING'
                for n in ast.walk(register)
            )
        )

    def test_any_other_frozen_source_change_is_rejected(self):
        raw = FROZEN.read_bytes().replace(
            b'cfg_weight * (logit_cond - logit_uncond)', b'cfg_weight * (logit_cond + logit_uncond)'
        )
        with self.assertRaisesRegex(ValueError, 'frozen Swift'):
            self.api._project_generate(raw)

    def test_actual_zero_argument_super_cell_is_preserved(self):
        original = ordinary_original(self.api)
        function, proof = self.api._compiled_generate(original.generate, FROZEN.read_bytes())
        obj = original()
        self.assertEqual(
            function(obj, 'sentinel model'), ('ordinary original super delegate', 'sentinel model')
        )
        self.assertIs(function.__closure__[0], original.generate.__closure__[0])
        self.assertTrue(proof['original_class_cell_preserved'])

    def test_wrong_recipe_rejected_before_import_or_registry(self):
        with patch.object(self.api.metadata, 'version', return_value='unmatched'):
            with self.assertRaisesRegex(ValueError, 'requires'):
                self.api._versions()

    def test_raw_checkout_module_cannot_be_genuine_installed_adapter(self):
        with patch.object(self.api.metadata, 'packages_distributions', return_value={}):
            with self.assertRaisesRegex(ValueError, 'genuine installed'):
                self.api._sdk_identity()

    def test_original_import_scope_restores_only_its_missing_aliases(self):
        names = ('Mapping', 'MutableMapping', 'Sequence')
        sentinel = object()
        before = {name: getattr(collections, name, sentinel) for name in names}
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'fixture.py'
            source.write_text('# explicit host import fixture; no provider or tensor\n')
            evidence = self.api._file(source)
            refs = {
                'attrdict/' + name + '.py': evidence for name in ('mapping', 'default', 'merge', 'mixins')
            }

            def imported(name):
                self.assertTrue(all(hasattr(collections, key) for key in names))
                return SimpleNamespace(__file__=str(source))

            record = {}
            with (
                patch.object(self.api, '_installed_sources', return_value=refs),
                patch.object(self.api.importlib, 'import_module', side_effect=imported),
            ):
                with self.api._imports(record):
                    self.assertTrue(all(hasattr(collections, name) for name in names))
            self.assertTrue(record['collections_aliases']['restored'])
            self.assertTrue(
                all(getattr(collections, name, sentinel) is value for name, value in before.items())
            )

    def test_import_failure_keeps_primary_and_restores_aliases(self):
        names = ('Mapping', 'MutableMapping', 'Sequence')
        sentinel = object()
        before = {name: getattr(collections, name, sentinel) for name in names}
        record = {}
        with patch.object(
            self.api, '_installed_sources', side_effect=RuntimeError('actual dependency failure fixture')
        ):
            with self.assertRaisesRegex(RuntimeError, 'actual dependency failure fixture'):
                with self.api._imports(record):
                    self.fail('Import guard unexpectedly entered body')
        self.assertTrue(record['collections_aliases']['restored'])
        self.assertTrue(all(getattr(collections, name, sentinel) is value for name, value in before.items()))

    def fixture(self):
        # Explicit fixture registry only: it is never inserted into sys.modules
        # as Swift or used for a model/device or a runtime qualification claim.
        original = ordinary_original(self.api)
        function, proof = self.api._compiled_generate(original.generate, FROZEN.read_bytes())
        routes, _ = frozen_routes()
        originals = {
            key: SimpleNamespace(
                template_cls=original, template_type=key, prompt=value['prompt'], other=object()
            )
            for key, value in routes.items()
        }
        mapping = dict(originals)

        def register(value, exist_ok=False):
            self.assertTrue(exist_ok)
            mapping[value.template_type] = value

        @contextmanager
        def imports(record):
            record['host_fixture_only_no_actual_dependency_import'] = True
            yield

        identity = {'fixture_only': True}

        def projected_fixture(self, model, *args, **kwargs):
            return {'sequences': 'explicit host fixture; no tensor or numerical claim'}

        return (
            original,
            mapping,
            originals,
            imports,
            identity,
            (
                mapping,
                register,
                original,
                original.generate,
                projected_fixture,
                proof,
                self.api._file(FROZEN),
            ),
        )

    @contextmanager
    def lease_fixture(self):
        original, mapping, meta, imports, identity, api = self.fixture()
        with (
            patch.object(self.api, '_versions', return_value=dict(self.api._VERSIONS)),
            patch.object(self.api, '_sdk_identity', return_value=identity),
            patch.object(self.api, '_template_api', return_value=api),
            patch.object(self.api, '_imports', imports),
            patch.object(self.api, '_CLASS', None),
        ):
            yield original, mapping, meta

    def test_registry_lease_restore_and_original_non_generate_path(self):
        with self.lease_fixture() as (original, mapping, originals):
            with self.api.janus_device_allocations() as record:
                for key, meta in originals.items():
                    self.assertIsNot(mapping[key], meta)
                    self.assertIs(mapping[key].prompt, meta.prompt)
                    instance = mapping[key].template_cls()
                    self.assertEqual(
                        instance.generate('sentinel'), ('ordinary original super delegate', 'sentinel')
                    )
                self.assertFalse(record['registry_restored'])
            self.assertTrue(all(mapping[key] is value for key, value in originals.items()))
            self.assertEqual(record['registry_entry_restored'], dict.fromkeys(originals, True))
            self.assertTrue(record['registry_restored'] and record['lease_released'])

    def test_both_actual_template_types_select_their_owned_replacement(self):
        with self.lease_fixture() as (_, mapping, originals):
            with self.api.janus_device_allocations() as record:
                for key in originals:
                    instance = mapping[key].template_cls()
                    instance.template_meta = deepcopy(mapping[key])
                    self.assertIsNot(instance.template_meta, mapping[key])
                    self.assertEqual(instance.template_meta.prompt, originals[key].prompt)
                    instance.image_token_num_per_image = 36
                    result = instance.generate(
                        None, generate_mode=True, input_ids=SimpleNamespace(device='cpu', shape=(1, 3))
                    )
                    self.assertIn('host fixture', result['sequences'])
            self.assertEqual([c['selected_template_type'] for c in record['calls']], list(originals))
            self.assertTrue(all(c['completed'] for c in record['calls']))

    def test_body_exception_keeps_primary_and_restores_registry(self):
        with self.lease_fixture() as (_, mapping, originals):
            with self.assertRaisesRegex(RuntimeError, 'original body'):
                with self.api.janus_device_allocations() as record:
                    raise RuntimeError('original body')
            self.assertTrue(all(mapping[key] is value for key, value in originals.items()))
            self.assertTrue(record['registry_restored'] and record['lease_released'])

    def test_overlapping_context_rejected_and_outer_restores(self):
        with self.lease_fixture() as (_, mapping, originals):
            with self.api.janus_device_allocations():
                with self.assertRaisesRegex(RuntimeError, 'overlap or nest'):
                    with self.api.janus_device_allocations():
                        self.fail('Nested lease unexpectedly entered')
            self.assertTrue(all(mapping[key] is value for key, value in originals.items()))

    def test_other_registration_is_not_overwritten(self):
        for changed in self.api._TEMPLATE_TYPES:
            with self.lease_fixture() as (_, mapping, originals):
                foreign = SimpleNamespace(template_cls=object)
                with self.assertRaisesRegex(RuntimeError, 'refusing to overwrite'):
                    with self.api.janus_device_allocations() as record:
                        mapping[changed] = foreign
                self.assertIs(mapping[changed], foreign)
                self.assertFalse(record['registry_entry_restored'][changed])
                for key in originals:
                    if key != changed:
                        self.assertIs(mapping[key], originals[key])
                self.assertFalse(record['registry_restored'])
                self.assertTrue(record['lease_released'])

    def test_second_registration_failure_restores_both_original_objects(self):
        with self.lease_fixture() as (_, mapping, originals):
            api = self.api._template_api.return_value
            register = api[1]
            holder = {}

            def fail_second(value, exist_ok=False):
                if (
                    value.template_type == 'deepseek_janus_pro'
                    and value is not originals['deepseek_janus_pro']
                ):
                    holder['record'] = self.api._ACTIVE['record']
                    raise RuntimeError('second registry entry failure fixture')
                return register(value, exist_ok=exist_ok)

            self.api._template_api.return_value = (api[0], fail_second, *api[2:])
            with self.assertRaisesRegex(RuntimeError, 'second registry entry failure fixture'):
                with self.api.janus_device_allocations():
                    self.fail('Partial registration entered body')
            self.assertTrue(all(mapping[key] is value for key, value in originals.items()))
            self.assertEqual(holder['record']['registry_entry_restored'], dict.fromkeys(originals, True))
            self.assertTrue(holder['record']['registry_restored'] and holder['record']['lease_released'])

    def test_foreign_key_does_not_mask_original_body_exception(self):
        with self.lease_fixture() as (_, mapping, originals):
            foreign = SimpleNamespace(template_cls=object)
            with self.assertRaisesRegex(RuntimeError, 'original body remains primary'):
                with self.api.janus_device_allocations() as record:
                    mapping['deepseek_janus_pro'] = foreign
                    raise RuntimeError('original body remains primary')
            self.assertIs(mapping['deepseek_janus_pro'], foreign)
            self.assertIs(mapping['deepseek_janus'], originals['deepseek_janus'])
            self.assertEqual(
                record['registry_entry_restored'], {'deepseek_janus': True, 'deepseek_janus_pro': False}
            )

    def test_no_public_Torch_API_assignment_in_SDK_module(self):
        tree = ast.parse((ROOT / 'jittor_ms_swift/janus_inputs.py').read_bytes())
        assignments = [
            node for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        ]
        for node in assignments:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            self.assertFalse(
                any(
                    isinstance(value, ast.Name) and value.id == 'torch'
                    for target in targets
                    for value in ast.walk(target)
                )
            )


if __name__ == '__main__':
    unittest.main()
