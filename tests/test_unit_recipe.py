"""Local core sources must stay explicit rather than claiming a public URL."""
import copy
import hashlib
import json

import pytest

from unit_recipe import candidate_recipe, validate_installed_changes


@pytest.fixture
def local_profile(tmp_path):
    config={'framework_source_commit':'a'*40,'recipe_versions':{'trl':'0.26.2'}}
    profile={'schema_version':1,'id':'ascend-local-unit-tests','device':'ascend',
        'scope':'official-unit-tests','local_source_required':True,
        'base_framework_source_commit':'a'*40,'framework_source_commit':'b'*40,
        'source_bundle':{'distribution':'local-git-delta-bundle','prerequisite_commit':'a'*40,'sha256':'c'*64},
        'changed_files_sha256':{'compat/torch/installers/core.py':'d'*64}}
    path=tmp_path/'support/ascend-unit-recipe.json'
    path.parent.mkdir()
    path.write_text(json.dumps(profile))
    return config,profile,path,tmp_path


def test_local_ascend_profile_changes_only_the_expected_framework_source(local_profile):
    config,profile,path,root=local_profile
    original=copy.deepcopy(config)
    selected,receipt=candidate_recipe(config,'ascend',root)
    assert selected['framework_source_commit']=='b'*40
    assert selected['recipe_versions']==config['recipe_versions']
    assert config==original
    assert receipt['profile']==profile
    assert receipt['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert candidate_recipe(config,'cpu',root)==(config,None)
    assert candidate_recipe(config,'cuda',root)==(config,None)


@pytest.mark.parametrize('change', [
    {'local_source_required':False},{'base_framework_source_commit':'f'*40},
    {'framework_source_commit':'a'*40},{'framework_source_commit':'https://example.invalid/core'},
    {'source_bundle':{}},{'changed_files_sha256':{}},{'changed_files_sha256':{'/private/core.py':'d'*64}},
])
def test_unproven_or_mislabeled_local_core_cannot_enter_the_device_runner(local_profile,change):
    config,profile,path,root=local_profile
    profile.update(change)
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        candidate_recipe(config,'ascend',root)


def test_every_declared_core_and_compat_runtime_change_is_installed(local_profile):
    _,profile,_,_=local_profile
    profile['changed_files_sha256'].update({'backends/acl/kernels/neural.py':'e'*64,
        'compat/tests/torch/test_contract.py':'f'*64})
    identities={'jittor':{'files_sha256':{'jittor/backends/acl/kernels/neural.py':'e'*64}},
        'jittor-compat':{'files_sha256':{'jittor/compat/torch/installers/core.py':'d'*64}}}
    validate_installed_changes({'profile':profile},identities)
    identities['jittor']['files_sha256']['jittor/backends/acl/kernels/neural.py']='0'*64
    with pytest.raises(ValueError,match='neural.py'):
        validate_installed_changes({'profile':profile},identities)


def test_missing_installed_math_change_cannot_hide_behind_correct_compat_metadata(local_profile):
    _,profile,_,_=local_profile
    profile['changed_files_sha256']['backends/acl/kernels/neural.py']='e'*64
    identities={'jittor-compat':{'files_sha256':{'jittor/compat/torch/installers/core.py':'d'*64}}}
    with pytest.raises(ValueError,match='neural.py'):
        validate_installed_changes({'profile':profile},identities)


def test_unknown_runtime_source_mapping_requires_explicit_review(local_profile):
    _,profile,_,_=local_profile
    profile['changed_files_sha256']['unreviewed/runtime.py']='e'*64
    identities={'jittor-compat':{'files_sha256':{'jittor/compat/torch/installers/core.py':'d'*64}}}
    with pytest.raises(ValueError,match='requires review'):
        validate_installed_changes({'profile':profile},identities)


@pytest.mark.parametrize('source', ['MANIFEST.in', 'compat/MANIFEST.in'])
def test_source_manifests_remain_hash_bound_without_a_fictitious_runtime_file(local_profile,source):
    config,profile,path,root=local_profile
    profile['changed_files_sha256'][source]='e'*64
    path.write_text(json.dumps(profile))
    _,receipt=candidate_recipe(config,'ascend',root)
    assert receipt['profile']['changed_files_sha256'][source]=='e'*64
    assert receipt['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    identities={'jittor-compat':{'files_sha256':{'jittor/compat/torch/installers/core.py':'d'*64}}}
    validate_installed_changes(receipt,identities)
    identities['jittor-compat']['files_sha256'].clear()
    with pytest.raises(ValueError,match='installers/core.py'):
        validate_installed_changes(receipt,identities)


def test_nested_manifest_name_cannot_bypass_runtime_ownership(local_profile):
    _,profile,_,_=local_profile
    profile['changed_files_sha256']['compat/torch/MANIFEST.in']='e'*64
    identities={'jittor-compat':{'files_sha256':{'jittor/compat/torch/installers/core.py':'d'*64}}}
    with pytest.raises(ValueError,match='compat/torch/MANIFEST.in'):
        validate_installed_changes({'profile':profile},identities)
