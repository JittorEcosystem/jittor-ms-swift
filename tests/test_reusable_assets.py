"""Keep imported historical sources complete, inert and byte-for-byte traceable."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'examples/legacy/reusable'


def test_retained_source_inventory_has_exact_hashes_and_no_executable_payloads():
    manifest = json.loads((ASSETS / 'scripts.json').read_text())
    assert manifest['total'] == len(manifest['scripts']) == 475
    assert manifest['counts_by_origin'] == {'cuda': 394, 'ascend': 81}
    expected = set()
    for source in manifest['scripts']:
        path = ASSETS / source['path']
        assert path.resolve().is_relative_to(ASSETS.resolve())
        assert path.suffix == '.source' and not path.is_symlink()
        payload = path.read_bytes()
        assert len(payload) == source['bytes']
        assert hashlib.sha256(payload).hexdigest() == source['sha256']
        assert not path.stat().st_mode & 0o111
        expected.add(path)
    assert set((ASSETS / 'scripts').rglob('*.source')) == expected


def test_every_asset_group_links_retained_sources_and_preserves_boundaries():
    catalog = json.loads((ASSETS / 'catalog.json').read_text())
    manifest = json.loads((ASSETS / 'scripts.json').read_text())
    sources = {source['id']: source for source in manifest['scripts']}
    groups = {group['id']: group for group in catalog['asset_groups']}
    assert catalog['group_count'] == len(groups) == 46
    for group in groups.values():
        assert group['existing_result'] and group['limitations']
        for identity in group['scripts']:
            assert group['id'] in sources[identity]['asset_groups']
    for source in sources.values():
        assert source['asset_groups']
        assert all(source['id'] in groups[group]['scripts'] for group in source['asset_groups'])
