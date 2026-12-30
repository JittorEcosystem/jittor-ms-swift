"""Focused contracts for a local, provenance-bound literal model alias."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import asset_access as access


MODEL = 'Qwen/Qwen2___5-Math-1___5B-Instruct/'
FILES = {'config.json': b'{"model_type":"fixture"}\n',
         'tokenizer.json': b'{"version":"1.0"}\n'}


def facts(path):
    raw = Path(path).read_bytes()
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def json_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write('\n')


def make_case(tmp_path):
    donor_root = tmp_path/'donor-root'
    donor_dir = donor_root/MODEL.rstrip('/')
    donor_dir.mkdir(parents=True)
    donor_files = {}
    for name, payload in FILES.items():
        path = donor_dir/name
        path.write_bytes(payload)
        donor_files[name] = facts(path)
    donor_manifest = tmp_path/'historical-donor-manifest.json'
    json_new(donor_manifest, {
        'schema_version': 1,
        'cache_roots': [str(donor_root.resolve())],
        'immutable_files': [
            {'root': 0, 'path': (Path(MODEL.rstrip('/'))/name).as_posix(), **file_facts}
            for name, file_facts in sorted(donor_files.items())],
        'input_receipts': [],
        'scope': 'historical local donor inventory; no download claim',
    })
    donor_sha = hashlib.sha256(donor_manifest.read_bytes()).hexdigest()

    target_root = tmp_path/'private-job-cwd'
    target_dir = target_root/MODEL.rstrip('/')
    target_dir.mkdir(parents=True)
    for name in FILES:
        (target_dir/name).write_bytes((donor_dir/name).read_bytes())
    entries = [
        {'root': 0, 'path': (Path(MODEL.rstrip('/'))/name).as_posix(), **file_facts}
        for name, file_facts in sorted(donor_files.items())]
    receipt = {
        'kind': 'local-model-alias-v1', 'model': MODEL,
        'resolution': 'preexisting-local-directory', 'downloaded': False,
        'root': 0, 'snapshot_relative_path': MODEL.rstrip('/'),
        'donor_manifest_path': str(donor_manifest.resolve()),
        'donor_manifest_sha256': donor_sha, 'donor_root': 0,
        'donor_relative_path': MODEL.rstrip('/'), 'file_count': len(FILES),
    }
    manifest = tmp_path/'local-model-inputs.json'
    json_new(manifest, {'schema_version': 1, 'cache_roots': [str(target_root.resolve())],
                        'immutable_files': entries, 'input_receipts': [receipt]})
    return manifest, target_root, target_dir, donor_manifest, donor_dir, donor_sha


class LocalAliasReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp_path = Path(self.temp.name)

    def test_local_alias_receipt_binds_exact_donor_and_independent_working_copy(self):
        manifest, target_root, target_dir, donor_manifest, donor_dir, donor_sha = make_case(self.tmp_path)
        sealed = access.snapshot(manifest)
        self.assertIs(sealed['verified'], True, sealed['errors'])
        model = sealed['model_snapshots'][0]
        self.assertEqual(model['kind'], 'local-model-alias-v1')
        self.assertEqual(model['model'], MODEL)
        self.assertEqual(model['resolution'], 'preexisting-local-directory')
        self.assertIs(model['downloaded'], False)
        self.assertEqual(model['receipt_sha256'], donor_sha)
        self.assertEqual(model['source_snapshot_path'], str(donor_dir.resolve()))
        inventory = access.model_working_directory_inventory(target_root.resolve(), sealed)
        self.assertEqual(inventory['models'], [MODEL])
        self.assertEqual(set(inventory['files']), {
            MODEL.rstrip('/') + '/config.json', MODEL.rstrip('/') + '/tokenizer.json'})
        self.assertTrue(donor_manifest.is_file())
        for name in FILES:
            self.assertNotEqual(os.stat(donor_dir/name).st_ino, os.stat(target_dir/name).st_ino)
        after = access.snapshot(manifest, sealed)
        audited_working_copy = access.model_working_directory_inventory(
            target_root.resolve(), after, expected=inventory)
        policy = access.policy(False, sealed_input_manifest=manifest,
                               environ=access.offline_environment(False))
        record = {
            'launcher_asset_access_policy': policy,
            'asset_access_policy_before': policy,
            'asset_access_policy_after': policy,
            'launcher_sealed_inputs': {'before': sealed, 'after': after},
            'sealed_inputs_before': sealed,
            'sealed_inputs_after': after,
            'launcher_working_directory': {
                'path': inventory['path'], 'before': inventory, 'after': audited_working_copy},
            'working_directory': {
                'path': inventory['path'], 'before': inventory, 'after': audited_working_copy},
        }
        audit = access.verify_model_working_directory_record(record)
        self.assertEqual(audit['models'], [MODEL])
        self.assertEqual(audit['file_count'], len(FILES))

    def test_local_alias_can_be_bound_with_an_independent_dataset(self):
        manifest, _, _, _, _, _ = make_case(self.tmp_path)
        data = json.loads(manifest.read_bytes())
        dataset = self.tmp_path/'dataset'
        dataset.mkdir()
        arrow = dataset/'original.arrow'
        arrow.write_bytes(b'original dataset payload')
        receipt = self.tmp_path/'dataset-receipt.json'
        identifiers = dict(dataset='example/rows', rows=3, content_sha256=facts(arrow)['sha256'])
        json_new(receipt, dict(**identifiers, status='asset_load_completed',
                               installation_identity_verified=True))
        data['cache_roots'].append(str(dataset))
        data['immutable_files'].append(dict(root=1, path=arrow.name, **facts(arrow)))
        data['input_receipts'].append(dict(**identifiers, kind='dataset', path=str(receipt),
                                           sha256=facts(receipt)['sha256']))
        mixed = self.tmp_path/'mixed-inputs.json'
        json_new(mixed, data)
        result = access.snapshot(mixed)
        self.assertIs(result['verified'], True, result['errors'])
        self.assertEqual([r['model'] for r in result['model_snapshots']], [MODEL])
        self.assertEqual(result['input_receipts'][1]['dataset'], identifiers['dataset'])

        data['input_receipts'].append(data['input_receipts'][0])
        duplicate = self.tmp_path/'duplicate-model.json'
        json_new(duplicate, data)
        rejected = access.snapshot(duplicate)
        self.assertIs(rejected['verified'], False)
        self.assertIn('one model', rejected['errors'][0]['error'])

        receipt.write_bytes(b'{}')
        changed = access.snapshot(mixed, expected=result)
        self.assertIs(changed['verified'], False)
        self.assertIn('preparation receipt changed', changed['errors'][0]['error'])

    def test_local_alias_rejects_download_claim_and_wrong_literal_alias(self):
        manifest, _, _, _, _, _ = make_case(self.tmp_path)
        data = json.loads(manifest.read_text(encoding='utf-8'))
        data['input_receipts'][0]['downloaded'] = True
        bad = self.tmp_path/'download-claim.json'
        json_new(bad, data)
        self.assertIs(access.snapshot(bad)['verified'], False)

        data['input_receipts'][0]['downloaded'] = False
        data['input_receipts'][0]['model'] = 'Qwen/renamed-alias/'
        bad_alias = self.tmp_path/'wrong-alias.json'
        json_new(bad_alias, data)
        self.assertIs(access.snapshot(bad_alias)['verified'], False)

    def test_local_alias_rejects_changed_donor_manifest_and_donor_bytes(self):
        manifest, _, _, donor_manifest, donor_dir, _ = make_case(self.tmp_path)
        original = donor_manifest.read_bytes()
        donor_manifest.write_bytes(original + b' ')
        self.assertIs(access.snapshot(manifest)['verified'], False)
        donor_manifest.write_bytes(original)

        (donor_dir/'unbound.txt').write_text('extra donor file', encoding='utf-8')
        self.assertIs(access.snapshot(manifest)['verified'], False)
        (donor_dir/'unbound.txt').unlink()

        (donor_dir/'config.json').write_bytes(b'changed donor')
        self.assertIs(access.snapshot(manifest)['verified'], False)

    def test_local_alias_rejects_extra_unbound_file_and_target_mutation(self):
        manifest, _, target_dir, _, _, _ = make_case(self.tmp_path)
        (target_dir/'extra.txt').write_text('unbound', encoding='utf-8')
        self.assertIs(access.snapshot(manifest)['verified'], False)

        manifest, _, target_dir, _, _, _ = make_case(self.tmp_path/'second')
        (target_dir/'config.json').write_bytes(b'changed target')
        self.assertIs(access.snapshot(manifest)['verified'], False)

        manifest, _, target_dir, _, _, _ = make_case(self.tmp_path/'third')
        (target_dir/'empty').mkdir()
        self.assertIs(access.snapshot(manifest)['verified'], False)

    def test_local_alias_rejects_hardlink_copy(self):
        manifest, _, target_dir, _, donor_dir, _ = make_case(self.tmp_path)
        try:
            (target_dir/'config.json').unlink()
            os.link(donor_dir/'config.json', target_dir/'config.json')
        except OSError as error:
            self.skipTest('Hard links unavailable: ' + str(error))
        sealed = access.snapshot(manifest)
        self.assertIs(sealed['verified'], False)
        self.assertIn('independent regular copy', sealed['errors'][0]['error'])

    def test_local_alias_rejects_symlink_content(self):
        manifest, _, target_dir, _, donor_dir, _ = make_case(self.tmp_path)
        (target_dir/'tokenizer.json').unlink()
        try:
            (target_dir/'tokenizer.json').symlink_to(donor_dir/'tokenizer.json')
        except OSError as error:
            self.skipTest('Symlinks unavailable: ' + str(error))
        self.assertIs(access.snapshot(manifest)['verified'], False)
