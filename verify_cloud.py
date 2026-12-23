"""Post-download, CPU-only gate. Run in /root/autodl-tmp/xz109."""
from pathlib import Path
import json,sys,time,hashlib,os
from safetensors import safe_open
import torch
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
from peft import LoraConfig,get_peft_model
sys.path.insert(0,'xz_sft')
from train import TARGETS
p=Path('Qwen3.5-35B-A3B-Base')
assert 'VERIFIED 25' in Path('download.log').read_text()
assert json.loads(Path('xz_sft/check/audit.json').read_text())==json.loads(Path('xz_sft/audit/audit.json').read_text())
assert Path('xz_sft/check/split.csv').read_bytes()==Path('xz_sft/audit/split.csv').read_bytes()
weights=json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
cfg=Qwen3_5MoeTextConfig.from_pretrained(p)
with torch.device('meta'):
    base=Qwen3_5MoeForCausalLM(cfg)
    expected={k:tuple(v.shape) for k,v in base.state_dict().items()}
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,target_modules=TARGETS,task_type='CAUSAL_LM'))
    n=sum(x.numel() for x in model.parameters() if x.requires_grad)
assert n==14254080
actual={}
shards=sorted(set(weights.values()))
assert len(shards)==14
for name in shards:
    with safe_open(p/name,framework='pt',device='cpu') as f:
        for k in f.keys():
            assert weights[k]==name
            mapped=k.replace('model.language_model.','model.')
            if mapped in expected:actual[mapped]=tuple(f.get_slice(k).get_shape())
assert actual==expected and len(actual)==693
summary={'time':time.ctime(),'torch':torch.__version__,'cuda_build':torch.version.cuda,'data':4708,
         'shards':len(shards),'matched_text_weights':len(actual),'trainable':n,
         'cpu_checks':'passed','gpu_test':'pending'}
Path('READY').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
