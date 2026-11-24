"""Read the original ModelScope AISHELL-1 validation files when its SDK misses the split."""
import csv
import os
from pathlib import Path

from datasets import Dataset
from swift.hub.hub import MSHub

_original_load_dataset = MSHub.load_dataset


@classmethod
def load_dataset(cls, dataset_id, subset_name, split, *args, **kwargs):
    if (dataset_id, subset_name, split) != (
        "speech_asr/speech_asr_aishell1_trainsets", "default", "validation"
    ):
        return _original_load_dataset(dataset_id, subset_name, split, *args, **kwargs)
    try:
        return _original_load_dataset(dataset_id, subset_name, split, *args, **kwargs)
    except ValueError as error:
        if "Split ['validation'] not found in dataset" not in str(error):
            raise
    root = Path(os.environ["LUNA_AISHELL_VALIDATION"])
    with (root / "speech_asr_aishell_devsets.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["Audio:FILE", "Text:LABEL"]
        rows = list(reader)
    assert len(rows) == 14326
    unique = set()
    for row in rows:
        path = Path(row["Audio:FILE"])
        assert path.parts[0] == "speech_asr_aishell_devsets" and ".." not in path.parts
        audio = root / path
        assert audio.is_file() and audio.stat().st_size > 44
        unique.add(path)
        row["Audio:FILE"] = str(audio)
    assert len(unique) == len(rows)
    print("AISHELL validation fallback verified 14326 official CSV rows and audio files", flush=True)
    return Dataset.from_list(rows)


MSHub.load_dataset = load_dataset
