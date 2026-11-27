"""Compare the two-device runs on the same public audio requests."""
import csv
import json
import sys
import unicodedata
from pathlib import Path

native, candidate, labels, output = map(Path, sys.argv[1:5])
start = 960 if sys.argv[5:] == ["960"] else 0
samples = 1000 - start
def read(path):
    phases = json.loads(path.read_text())["phases"]
    assert [x["mode"] for x in phases] == ["batch", "stream", "stream"]
    for phase in phases:
        assert all(phase["layer_outputs"][f"cuda:{i}"] > 0 for i in range(2))
    return phases

def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and unicodedata.category(c)[0] != "P")

def distance(a, b):
    previous = list(range(len(b) + 1))
    for row, x in enumerate(a, 1):
        current = [row]
        for column, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[column]+1,
                               previous[column-1]+int(x != y)))
        previous = current
    return previous[-1]

refs, trials = read(native), read(candidate)
if start:
    refs[0]["inputs"] = refs[0]["inputs"][start:]
    refs[0]["responses"] = refs[0]["responses"][start:]
    refs[0]["empty_responses"] = sum(not item.strip() for item in refs[0]["responses"])
assert all(a["inputs"] == b["inputs"] for a,b in zip(refs,trials))
with labels.open() as stream:
    targets = {Path(row["Audio:FILE"]).name:normalize(row["Text:LABEL"])
               for row in csv.DictReader(stream)}
inputs = refs[0]["inputs"]
assert len(inputs) == len(refs[0]["responses"]) == len(trials[0]["responses"]) == samples
expected = [targets[row["audios"][0]["basename"]] for row in inputs]
denominator = sum(map(len,expected))
assert denominator > 0 and all(row["audios"][0]["sha256"] for row in inputs)
cer = []
for phase in (refs[0], trials[0]):
    cer.append(sum(distance(target, normalize(text))
                   for target,text in zip(expected,phase["responses"])) / denominator)
assert cer[1] <= cer[0] + 0.01, cer
assert trials[0]["empty_responses"] <= refs[0]["empty_responses"] + 10
streams = []
for a, b in zip(refs[1:], trials[1:]):
    x,y = normalize(a["text"]),normalize(b["text"])
    assert len(x)>0 and len(y)>0 and a["finish"] == b["finish"]
    delta = distance(x,y) / len(x)
    assert delta <= 0.05, delta
    streams.append(delta)
for phases in (refs,trials):
    assert normalize(phases[1]["text"]) == normalize(phases[2]["text"])
receipt = {"samples":samples,"native_cer":cer[0],"jittor_cer":cer[1],
           "cer_additive_budget":0.01,"stream_reference_edit_rates":streams,
           "stream_edit_rate_budget":0.05,"input_identity":True,"both_gpus_per_phase":True}
output.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt))
