from prepare import *
import sys,tempfile
sys.path.append(str(R.parent/'xz_sft'))
from train import TARGETS
from transformers import Qwen3_5MoeForCausalLM as Model,Qwen3_5MoeTextConfig as Config
from peft import LoraConfig,get_peft_model,PeftModel
from core import *
import inspect,transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qm
assert not torch.cuda.is_available()
qm.torch_chunk_gated_delta_rule=inspect.unwrap(qm.torch_chunk_gated_delta_rule)
torch.manual_seed(132);torch.set_num_threads(1)
v=json.loads((M/'config.json').read_text())['text_config']
v.update(num_hidden_layers=2,layer_types=['linear_attention','full_attention'],num_experts=4,num_experts_per_tok=2,hidden_size=64,num_attention_heads=2,num_key_value_heads=1,head_dim=32,linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=32,linear_value_head_dim=32,moe_intermediate_size=64,shared_expert_intermediate_size=64,vocab_size=1024,pad_token_id=0,eos_token_id=1)
c=Config(**v);c._experts_implementation='eager'
base=Model(c);orig={k:t.clone() for k,t in base.state_dict().items()}
m=get_peft_model(base,LoraConfig(r=64,lora_alpha=128,target_modules=TARGETS,task_type='CAUSAL_LM')).eval()
data=[json.loads(line) for line in (R/'ids.jsonl').open()]
batches=plan(data,4)
assert sorted(j for g in batches for b in g for j in b)==list(range(3949))
# Project real token IDs onto the tiny model vocabulary.
pairs=[[([t%1023+1 for t in x],n) for x,n in pair] for pair in data[:2]]
with torch.no_grad():
 ref=scores(m,pairs)
 for i,pair in enumerate(pairs):
  for j,(x,n) in enumerate(pair):
   z=torch.tensor([x]);out=m(z[:,:-1],use_cache=False).logits[0,-n:]
   torch.testing.assert_close(ref[i,j],-F.cross_entropy(out,z[0,-n:],reduction='sum'),atol=.002,rtol=1e-5)
def init(m):
 o=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0001)
 return o,torch.optim.lr_scheduler.StepLR(o,1,.95)
o,s=init(m)
m.train();loss,g=loss_fn(scores(m,pairs),ref,.1)
assert abs(loss.mean().item()-math.log(2))<1e-4
loss.mean().backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
assert grad>0
o.step();s.step()
with torch.no_grad():
 after=scores(m.eval(),pairs)
 value=loss_fn(after,ref,.1)[0].mean().item()
 assert value<loss.mean().item(),value
with tempfile.TemporaryDirectory(dir=R) as tmp:
 path=Path(tmp)/'test';save_state(path,m,o,s,1,'cpu')
 m2=Model(c);m2.load_state_dict(orig)
 m2=PeftModel.from_pretrained(m2,path,is_trainable=True)
 opt,sch=init(m2)
 assert restore(path,opt,sch,'cpu')==1 and opt.state and sch.last_epoch==1
 with torch.no_grad():torch.testing.assert_close(scores(m2.eval(),pairs),after)
print('CPU_OK',torch.__version__,len(batches),loss.mean().item(),value,grad.item(),flush=True)

