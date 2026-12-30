"""Process-local template ownership shared by the opt-in Swift adapters."""
import base64
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path


def _facts(path, payload):
    return {'path': str(path), 'bytes': len(payload), 'sha256': sha256(payload).hexdigest()}


def installed_adapter_identity(filename):
    """Bind both the adapter and its registry helper to the same installed RECORD."""
    module = Path(filename).resolve(strict=True)
    helper = Path(__file__).resolve(strict=True)
    sources = {path: path.read_bytes() for path in (module, helper)}
    owners = set(metadata.packages_distributions().get(__package__.split('.')[0], []))
    matches = []
    for name in sorted(owners):
        dist = metadata.distribution(name)
        found = set()
        for member in dist.files or ():
            path = Path(dist.locate_file(member)).resolve(strict=False)
            if path not in sources:
                continue
            data = sources[path]
            expected = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip('=')
            if (path in found or member.hash is None or member.hash.mode != 'sha256'
                    or member.hash.value != expected or member.size != len(data)):
                raise ValueError(f'Installed {path.name} differs from its genuine RECORD')
            found.add(path)
        if not found:
            continue
        if found != sources.keys():
            raise ValueError('Adapter and template registry must have the same installed owner')
        directory = Path(dist._path).resolve(strict=True)
        files = {entry: (directory / entry).read_bytes()
                 for entry in ('METADATA', 'RECORD', 'direct_url.json')}
        matches.append({
            'distribution': name, 'version': dist.version,
            'module': _facts(module, sources[module]), 'registry_helper': _facts(helper, sources[helper]),
            'metadata': {entry: _facts(directory / entry, data) for entry, data in files.items()},
            'PEP610': json.loads(files['direct_url.json']),
            'default_dependency_closure_qualified': False,
        })
    if len(matches) != 1:
        raise ValueError('Adapter requires one genuine installed module owner; checkout imports are not admitted')
    return matches[0]


@contextmanager
def record_cleanup(record, *, completed):
    """Keep a registration or body error primary if cleanup also fails."""
    try:
        yield
    except Exception as error:
        record['restore_error'] = {'type': type(error).__name__, 'message': str(error)}
        if completed:
            raise


class TemplateRegistration:
    """One group of replacements. Callers own lifetime, locking and admission policy."""

    def __init__(self, mapping, register, originals, frontend):
        self.mapping = mapping
        self.register = register
        self.originals = originals
        self.replacements = {}
        for key, original in originals.items():
            replacement = copy(original)
            if replacement is original:
                raise ValueError('Template metadata must be independently copyable')
            replacement.template_cls = frontend
            if (replacement.template_cls is not frontend or vars(original).keys() != vars(replacement).keys()
                    or any(vars(replacement)[k] is not v for k, v in vars(original).items() if k != 'template_cls')):
                raise RuntimeError('Only template_cls may differ from the original metadata')
            self.replacements[key] = replacement

    def owns_all(self):
        return all(self.mapping.get(key) is value for key, value in self.replacements.items())

    def install(self, record):
        try:
            for key, value in self.replacements.items():
                if self.mapping.get(key) is not self.originals[key]:
                    raise RuntimeError(f'Template registry changed before registration of {key}')
                self.register(value, exist_ok=True)
                if self.mapping.get(key) is not value:
                    raise RuntimeError(f'Template registry did not retain {key}')
            if not self.owns_all():
                raise RuntimeError('Template registry changed during registration')
        except BaseException:
            # A callback may have installed its last value before raising.
            with record_cleanup(record, completed=False):
                self.restore(record)
            raise

    def restore(self, record):
        restored, failures = {}, []
        for key in reversed(self.originals):
            original = self.originals[key]
            try:
                if self.mapping.get(key) is self.replacements[key]:
                    self.register(original, exist_ok=True)
            except Exception as error:
                failures.append({'template_type': key, 'type': type(error).__name__, 'message': str(error)})
            restored[key] = self.mapping.get(key) is original
        if 'registry_entry_restored' in record:
            record['registry_entry_restored'].update(restored)
        changed = [key for key, ok in restored.items() if not ok]
        record['registry_restored'] = not changed and not failures
        if failures:
            record['registry_restore_errors'] = failures
            raise RuntimeError(f'Template registry restoration failed: {failures!r}')
        if changed:
            raise RuntimeError(f'Template ownership changed; refusing to overwrite another registration: {changed!r}')

    def drop_in_child(self):
        # Swift's registry is a process-local dict. Do not call inherited hooks or locks after fork.
        for key, replacement in self.replacements.items():
            if self.mapping.get(key) is replacement:
                self.mapping[key] = self.originals[key]
