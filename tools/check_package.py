"""Validate the inert integration package and wheel/sdist boundaries."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tomllib
import zipfile
ROOT=Path(__file__).resolve().parents[1]
def check_recipe(artifacts):
    from unit_profiles import resolve
    from unit_integration import _requirements, source_inventory
    compat=json.loads((ROOT/'compatibility.json').read_bytes())
    declaration=json.loads((ROOT/'support/unit-profiles.json').read_bytes())['profiles']['modern-processor-only']
    config,_=resolve(compat,'modern-processor-only',list(declaration['files']),backend='jittor')
    selection=config['_unit_integration'];root=ROOT/selection['source_root']
    project=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))['project']
    if artifacts is None:return
    wheels=list(artifacts.glob('*.whl'));sdists=list(artifacts.glob('*.tar.gz'));assert len(wheels)==len(sdists)==1
    expected={path.relative_to(root).as_posix():path.read_bytes() for path in root.rglob('*') if path.is_file()}
    def metadata(payload):
        message=BytesParser().parsebytes(payload)
        assert message['Name']==selection['package'] and message['Version']==selection['version']
        assert _requirements(message.get_all('Requires-Dist',[]))==_requirements(project['dependencies'])
    with zipfile.ZipFile(wheels[0]) as archive:
        names=archive.namelist();assert len(names)==len(set(names))
        assert {name for name in names if name.endswith('.py')}=={name for name in expected if name.endswith('.py')}
        assert not any('__pycache__' in name or name.endswith(('.pyc','.so','.pyd')) for name in names)
        for name,data in expected.items():
            if name.endswith('.py'):assert archive.read(name)==data
        meta,=[name for name in names if name.endswith('.dist-info/METADATA')];metadata(archive.read(meta))
        assert all(name.split('/',1)[0] in (selection['module'],meta.split('/',1)[0]) for name in names)
        record,=[name for name in names if name.endswith('.dist-info/RECORD')]
        rows=list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert len(rows)==len(names) and {row[0] for row in rows}==set(names)
        for name,digest,size in rows:
            if name==record:assert digest==size=='';continue
            data=archive.read(name)
            assert int(size)==len(data)
            assert digest=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    with tarfile.open(sdists[0]) as archive:
        rows=archive.getmembers()
        assert len(rows)==len({member.name for member in rows})
        assert all((member.isdir() or member.isfile()) and not PurePosixPath(member.name).is_absolute()
                   and '..' not in PurePosixPath(member.name).parts for member in rows)
        members={member.name.split('/',1)[1]:member for member in rows if member.isfile() and '/' in member.name}
        assert not any('__pycache__' in name or name.endswith(('.pyc','.so','.pyd')) for name in members)
        assert {name for name in members if name.endswith('.py')}=={name for name in expected if name.endswith('.py')}
        egg=selection['package'].replace('-','_')+'.egg-info'
        assert all(name in expected or name in ('PKG-INFO','setup.cfg') or name.startswith(egg+'/') for name in members)
        for name,data in expected.items():assert archive.extractfile(members[name]).read()==data,name
        metadata(archive.extractfile(members['PKG-INFO']).read())
    assert source_inventory(selection)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path)
    p.add_argument('--recipe',choices=['modern-processor']);a=p.parse_args()
    if a.recipe:
        check_recipe(a.artifacts)
        print('Independent dependency recipe metadata, RECORD, source bytes and artifact boundaries verified')
        return
    config=tomllib.loads((ROOT/'pyproject.toml').read_text());compat=json.loads((ROOT/'compatibility.json').read_text())
    assert config['project']['name']==compat['package']=='jittor-ms-swift'
    assert config['project']['version']==compat['version']
    assert not config['project'].get('entry-points'),'No placeholder patch entry point is permitted'
    assert compat['private_adapter_required'] is False
    if a.artifacts:
        wheels=list(a.artifacts.glob('*.whl'));sdists=list(a.artifacts.glob('*.tar.gz'));assert len(wheels)==len(sdists)==1
        expected={p.relative_to(ROOT).as_posix() for p in (ROOT/'jittor_ms_swift').rglob('*.py')}
        with zipfile.ZipFile(wheels[0]) as archive:assert {name for name in archive.namelist() if name.endswith('.py')}==expected
        with tarfile.open(sdists[0]) as archive:
            names={name.split('/',1)[1] for name in archive.getnames() if '/' in name}
            for folder in ('tests','tools','docs','support','examples','upstream','recipes'):
                for path in (ROOT/folder).rglob('*'):
                    if path.is_file() and '__pycache__' not in path.parts:assert path.relative_to(ROOT).as_posix() in names,path
    print('Inert package, no-patch ownership and artifact contents verified')
if __name__=='__main__':main()
