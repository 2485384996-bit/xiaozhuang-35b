from pathlib import Path
import json,hashlib,struct,os
R=Path(__file__).resolve().parent
M=R.parent/'Qwen3.5-35B-A3B-Base'
A=R.parent/'dpo184/round1/adapter'
D='64a500f43290ca9018b6988926c199694fbd2c3a03bf0101983b0e54edc8c53e'
PAIRS=1732
REFERENCE='d01644eaccaf9d6327ec107362a2a01209f774caff8a398e5c0f5c3a13e52c01'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def header(p):
 with p.open('rb') as f:
  size=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(size));h.pop('__metadata__',None)
  assert max(v['data_offsets'][1] for v in h.values())+8+size==p.stat().st_size
 return h
def audit():
 if not __debug__:raise RuntimeError("Python -O disables integrity checks")
 assert sha(R/'train.jsonl')==D
 for entry in (R/'manifest.sha256').read_text().splitlines():
  digest,fn=entry.split();assert sha(R/fn)==digest,fn
 cfg=json.loads((A/'adapter_config.json').read_text())
 assert cfg['r']==64 and not cfg['lora_dropout'] and Path(cfg['base_model_name_or_path']).name==M.name
 ad=A/'adapter_model.safetensors';h=header(ad)
 assert all(64 in v['shape'] and 'lora_' in k for k,v in h.items())
 assert sha(ad)==REFERENCE, 'DPO184 adapter hash mismatch'
 idx=json.loads((M/'model.safetensors.index.json').read_text())['weight_map']
 for f in set(idx.values()):
  keys=header(M/f)
  assert set(keys)=={k for k,v in idx.items() if v==f}
  for k in keys:
   for suffix in ['A','B']:
    target='base_model.model.'+k.replace('model.language_model.','model.').removesuffix('.weight')+'.lora_'+suffix+'.weight'
    if target in h:
     shape=keys[k]['shape']
     assert h.pop(target)['shape']==([64,shape[1]] if suffix=='A' else [shape[0],64])
 assert not h,list(h)[:3]
 print('DPO184 R64 and base headers OK',len(set(idx.values())),flush=True)
def prep():
 from transformers import AutoTokenizer
 from data import encode
 tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
 lens=[];ns=[];seen=set()
 with (R/'train.jsonl').open(encoding='utf8') as f,(R/'ids.tmp').open('w', encoding='utf8', newline='\n') as g:
  for j,line in enumerate(f,1):
   r=json.loads(line);p=r['prompt'];assert [m['role'] for m in p]==['system','user']
   pair=[]
   for k in ('chosen','rejected'):
    one=r[k];assert len(one)==1 and one[0]['role']=='assistant'
    x,n=encode(tok,p+one,j)
    assert 0<n<len(x)<=5120
    lens.append(len(x));ns.append(n);pair.append((x,n))
   (x,n),(y,m)=pair
   assert x[:-n]==y[:-m] and x!=y
   key=tuple(sorted([hashlib.sha256(str(t).encode()).digest() for t in (x,y)]))
   assert key not in seen;seen.add(key)
   print(json.dumps(pair,separators=(',',':')),file=g)
   if j%500==0:print(j,flush=True)
 assert len(seen)==PAIRS
 (R/'ids.tmp').replace(R/'ids.jsonl')
 info=dict(data=D,adapter=sha(A/'adapter_model.safetensors'),ids=sha(R/'ids.jsonl'),pairs=j,max_length=max(lens),max_answer=max(ns),tokens=sum(lens))
 (R/'audit.json').write_text(json.dumps(info))
 print(info)
if __name__=='__main__':audit();prep()

