import json, math, pathlib, sys, urllib.request
out = pathlib.Path(sys.argv[1])
model = json.loads((out/'models.json').read_text())['data'][0]['id']
def embed(text):
    req = urllib.request.Request('http://127.0.0.1:8000/v1/embeddings',
        data=json.dumps(dict(model=model,input=text)).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)
texts=['What is the capital of China?', 'The Pacific Ocean is large.']
singles=[embed(t) for t in texts]
batch=embed(texts)
assert [d['index'] for d in batch['data']]==[0,1]
for i, row in enumerate(batch['data']):
    values=row['embedding']; single=singles[i]['data'][0]['embedding']
    assert len(values)==len(single)==1024 and all(math.isfinite(x) for x in values)
    assert max(abs(a-b) for a,b in zip(values,single)) < 0.005
assert batch['data'][0]['embedding']!=batch['data'][1]['embedding']
(out/'vectors.json').write_text(json.dumps(dict(texts=texts,batch=batch,singles=singles)))
print('Official server: two ordered, finite 1024-dimensional vectors')
