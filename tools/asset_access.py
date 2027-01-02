"""Explicit input access policy and external cache identities; no SDK imports.

Online metadata/redirects remain live. A before/after file hash cannot prove
which bytes a remote endpoint supplied between the two inventories.
"""
from __future__ import annotations

from pathlib import Path

import asset_files as _files
import asset_policy as _policy
import asset_snapshot
import asset_verification
import asset_working_directory
import evidence_io as _io

# Retain the original names for inventory producers and independent readers.
AssetFiles = _files.AssetFiles
_file = _files.checked_file
_json_file = _files.json_file
_sha = _io.file_sha256
DIRECTORY_ALIAS_POLICY = _policy.DIRECTORY_ALIAS_POLICY
OFFLINE_FLAGS = _policy.OFFLINE_FLAGS
offline_environment = _policy.offline_environment
policy = _policy.policy
valid_policy = _policy.valid_policy
ASSET_SOURCES = asset_verification.ASSET_SOURCES
receipt_valid = asset_verification.receipt_valid

ROOT = Path(__file__).resolve().parents[1]


def _reader():
    return AssetFiles(ROOT, _file)


def _external(path):
    return _reader().external(path)


def snapshot(manifest, expected=None):
    return asset_snapshot.snapshot(_reader(), manifest, expected)


def working_directory_inventory(directory, asset_snapshot, expected=None):
    return asset_working_directory.working_directory_inventory(_reader(), directory, asset_snapshot, expected)


def model_working_directory_inventory(directory, sealed_snapshot, expected=None):
    return asset_working_directory.model_working_directory_inventory(_reader(), directory, sealed_snapshot, expected)


def verify_working_directory_record(record):
    return asset_verification.verify_working_directory_record(_reader(), record)


def verify_model_working_directory_record(record):
    return asset_verification.verify_model_working_directory_record(_reader(), record)


def verify_alias_record(record):
    return asset_verification.verify_alias_record(_reader(), record)
