"""Explicit launcher and worker SDK access policies."""
import hashlib
import os
from pathlib import Path
from urllib.parse import urlsplit

OFFLINE_FLAGS = ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE', 'MODELSCOPE_OFFLINE')
DIRECTORY_ALIAS_POLICY = 'internal-targets-v1'


def offline_environment(allow):
    if type(allow) is not bool:
        raise ValueError('Asset network selection must be boolean')
    return dict.fromkeys(OFFLINE_FLAGS, '0' if allow else '1')


def _endpoint(value):
    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.hostname:
        raise ValueError('Asset endpoint must be an absolute URL')
    # Never emit credentials, query parameters or fragments from an endpoint.
    host = parsed.hostname
    if ':' in host:
        host = '[' + host + ']'
    authority = host + (':' + str(parsed.port) if parsed.port else '')
    return {'endpoint':parsed.scheme + '://' + authority + parsed.path,
            'configuration_sha256':hashlib.sha256(value.encode()).hexdigest()}


def policy(allow=False, manifest=None, environ=None, sealed_input_manifest=None):
    env = os.environ if environ is None else environ
    if sealed_input_manifest is not None and (allow or manifest is not None):
        raise ValueError('Sealed local inputs require offline mode and cannot share a live asset manifest')
    if bool(manifest) != bool(allow):
        raise ValueError('--allow-network-assets requires --asset-manifest; offline mode uses only a sealed input manifest')
    domain = env.get('MODELSCOPE_DOMAIN') or 'www.modelscope.cn'
    modelscope = domain if '://' in domain else 'https://' + domain
    result = {'allow_network_assets':allow,
            'offline_flags':{name:env.get(name) for name in OFFLINE_FLAGS},
            'endpoints':{
                'huggingface':_endpoint(env.get('HF_ENDPOINT') or 'https://huggingface.co'),
                'modelscope':_endpoint(modelscope)},
            'asset_manifest_path':str(Path(manifest).resolve()) if manifest else None,
            'network_scope':'live SDK Hub metadata, redirects and asset requests; no point-in-time remote content guarantee' if allow else 'SDK offline mode; no online input acceptance',
            'device_support_granted':False}
    if sealed_input_manifest is not None:
        result['sealed_input_manifest_path'] = str(Path(sealed_input_manifest).resolve())
        result['sealed_input_scope'] = 'offline receipt-bound model snapshots copied as regular files under original model IDs'
    return result


def valid_policy(value):
    try:
        if type(value) is not dict:
            return False
        sealed = value.get('sealed_input_manifest_path')
        if sealed is not None and (value['allow_network_assets'] is not False
                                   or value.get('asset_manifest_path') is not None
                                   or value.get('sealed_input_scope') != 'offline receipt-bound model snapshots copied as regular files under original model IDs'):
            return False
        if 'sealed_input_scope' in value and sealed is None:
            return False
        return (type(value['allow_network_assets']) is bool
                and value['offline_flags'] == offline_environment(value['allow_network_assets'])
                and value['device_support_granted'] is False
                and bool(value['asset_manifest_path']) == value['allow_network_assets']
                and (sealed is None or type(sealed) is str and bool(sealed)))
    except (KeyError, TypeError, ValueError):
        return False
