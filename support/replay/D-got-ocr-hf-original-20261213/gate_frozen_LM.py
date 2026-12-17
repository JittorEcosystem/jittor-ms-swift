import json,sys,hashlib,math,struct
from pathlib import Path
path=Path(sys.argv[1]);report=json.loads(path.read_text());rows={x["stage"]:x for x in report["records"]}
assert report["actual_gpus"]==1 and report["fallback"]==0 and report["observed"]
for name in ["input_layernorm-output","q_proj-output","k_proj-output","v_proj-output"]:
 assert rows["LM-layer00-"+name]["different"]==0,(name,rows["LM-layer00-"+name])
for name,const in [("rotary-cos",1.0),("rotary-sin",0.0)]:
 row=rows[name]
 assert row["values_sha256"]!=hashlib.sha256(struct.pack("<f",const)*math.prod(row["shape"])).hexdigest()
 assert row["max_abs"]<0.01,(name,row)
assert report["first_token_top8"][0][0]==102335,report["first_token_top8"]
receipt=dict(passed=True,diagnostic_only=True,official_acceptance_credit=False,step=report["step"],actual_gpus=1,GPU_UUID=report["gpu_uuid"],
 original_native_reference="259729.0;first-prefill bitwise replay of original248066 configuration",
 input_RMS_and_QKV_exact=True,RoPE_nonconstant_and_maxabs_below0p01=True,first_native_token_restored=102335,
 next="Unchanged original128token OCR pytest assertion in same allocation")
path.with_name("frozen-LM-gate.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt))
