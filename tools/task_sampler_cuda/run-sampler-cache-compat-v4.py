"""Run the official Swift sampler with the PRM's legacy cache query."""
import runpy
import sys

from swift.cli.main import parse_yaml_args
from transformers.cache_utils import DynamicCache


def get_usable_length(self, new_seq_length, layer_idx=0):
    previous = self.get_seq_length(layer_idx)
    limit = self.get_max_cache_shape(layer_idx)
    if limit is not None and limit >= 0 and previous + new_seq_length > limit:
        return limit - new_seq_length
    return previous


if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = get_usable_length
assert DynamicCache().get_usable_length(16) == 0
def from_legacy_cache(cls, past_key_values):
    cache = cls()
    if past_key_values is not None:
        for layer_idx, (keys, values) in enumerate(past_key_values):
            cache.update(keys, values, layer_idx)
    return cache


def to_legacy_cache(self):
    return tuple((layer.keys, layer.values) for layer in self.layers)


if not hasattr(DynamicCache, "from_legacy_cache"):
    DynamicCache.from_legacy_cache = classmethod(from_legacy_cache)
if not hasattr(DynamicCache, "to_legacy_cache"):
    DynamicCache.to_legacy_cache = to_legacy_cache
assert DynamicCache.from_legacy_cache(None).to_legacy_cache() == ()

if __name__ == "__main__":
    source, *args = sys.argv[1:]
    parse_yaml_args(args)
    sys.argv = [source, *args]
    runpy.run_path(source, run_name="__main__")
