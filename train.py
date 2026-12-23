"""Single-GPU text SFT for the v109 release. Default mode only audits inputs."""
import argparse, os, time, random, math, json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
from data import MODEL, REV, ROOT, prepare, save_report, prompt
from speed import batch_loss,choose,order_for_epoch
TARGETS=['q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','out_proj']
GiB=1024**3

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['audit','probe','train','sample'],nargs='?',default='audit')
    p.add_argument('--model',default=MODEL,help='Official id or a complete local HF snapshot')
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',type=Path,help='Trusted local checkpoint directory')
    p.add_argument('--adapter',type=Path,help='For sample mode')
    p.add_argument('--input',type=Path,help='One JSON with just system and user messages')
    p.add_argument('--seed',type=int,default=3407)
    p.add_argument('--val',type=float,default=.03)
    p.add_argument('--limit',type=int,default=5120)
    p.add_argument('--rank',type=int,default=32)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--accum',type=int,default=16)
    p.add_argument('--fast',action='store_true',help='Probe microbatch sizes and group similar lengths')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--experts',choices=['grouped_mm','eager'],default='grouped_mm')
    a=p.parse_args()
    if not a.out:a.out=ROOT/('run' if a.mode=='train' else a.mode)
    if min(a.epochs,a.accum,a.rank,a.lr,a.save_every,a.limit)<=0 or not 0<=a.val<.5:
        p.error('Check training arguments')
    if a.resume and a.mode!='train':p.error('--resume requires train')
    if a.mode=='sample' and not (a.adapter and a.input):p.error('sample needs --adapter and --input')
    if a.model!=MODEL and not Path(a.model).is_dir():p.error('--model expects a local snapshot directory')
    return a

def source(a):
    return {'revision':REV} if a.model==MODEL else {'local_files_only':True}

def gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('需要支持 BF16 的 NVIDIA GPU。无 GPU 时请使用 audit。')
    if int(os.getenv('WORLD_SIZE','1'))!=1:raise SystemExit('请使用 python 单进程启动。')
    free,total=torch.cuda.mem_get_info()
    print('GPU',torch.cuda.get_device_name(),f'free {free/GiB:.1f}/{total/GiB:.1f} GiB',flush=True)
    if free<74*GiB:
        raise SystemExit('本配置为 96 GB 单卡准备。可用显存低于 74 GiB，已在下载权重前停止。')

def load(a):
    model,info=Qwen3_5MoeForCausalLM.from_pretrained(a.model,**source(a),dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',experts_implementation=a.experts,
        output_loading_info=True,use_safetensors=True)
    if any(info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs']):
        raise RuntimeError(str(info)[:1000])
    if any(not k.startswith(('mtp.','model.visual.','visual.')) for k in info.get('unexpected_keys',())):
        raise RuntimeError('Unexpected non-visual weights. Verify the base snapshot.')
    if any(not p.is_cuda for p in model.parameters()):raise RuntimeError('Unexpected offload')
    model.config.use_cache=False
    return model

def attach(base,a):
    if a.resume:
        m=PeftModel.from_pretrained(base,str(a.resume),is_trainable=True)
    else:
        cfg=LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=0.,bias='none',
                       task_type='CAUSAL_LM',target_modules=TARGETS)
        m=get_peft_model(base,cfg)
    m.get_base_model().activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant':False})
    trainable=[(k,p) for k,p in m.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in k for k,p in trainable):
        raise RuntimeError('Adapter-only training expected')
    for key in TARGETS:
        if not any('.'+key+'.lora_A.' in k for k,p in trainable):raise RuntimeError('Missing adapter '+key)
    for _,p in trainable:
        if p.dtype!=torch.float32:p.data=p.data.float()
    m.print_trainable_parameters()
    return m,[p for k,p in trainable]

def objective(model,item):
    # Logit at prefix[-1] predicts 心, final logit predicts im_end. Never predict input tokens.
    ids,n=item
    x=torch.tensor([ids],device='cuda',dtype=torch.long)
    logits=model(input_ids=x[:,:-1],use_cache=False,logits_to_keep=n).logits
    if logits.shape[1]!=n:raise RuntimeError('Invalid logits_to_keep')
    return F.cross_entropy(logits[0].float(),x[0,-n:],reduction='sum')

def probe(m,params,data,train):
    m.train()
    torch.cuda.reset_peak_memory_stats()
    tests=sorted({max(train,key=lambda i:len(data[i][0])),max(train,key=lambda i:data[i][1])})
    for i in tests:
        m.zero_grad(set_to_none=True)
        loss=objective(m,data[i])/data[i][1]
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or norm.item()<=0:raise RuntimeError('Probe failed')
        print(f'probe row={i+1} tokens={len(data[i][0])} loss={loss.item():.4f} grad={norm.item():.4f}',flush=True)
    m.zero_grad(set_to_none=True)
    print(f'probe peak allocated={torch.cuda.max_memory_allocated()/GiB:.2f} GiB, before optimizer state',flush=True)

@torch.no_grad()
def evaluate(m,data,dev,micro):
    if not dev:return None
    m.eval()
    order=sorted(dev,key=lambda i:len(data[i][0]))
    result=sum(batch_loss(m,[data[i] for i in order[j:j+micro]]).item() for j in range(0,len(order),micro))/sum(data[i][1] for i in dev)
    if not math.isfinite(result):raise RuntimeError('Non-finite eval loss')
    m.train()
    return result

def save(m,tok,dest,state=None):
    tmp=dest.with_name('.'+dest.name+'-'+str(time.time_ns()))
    tmp.mkdir(parents=True)
    m.save_pretrained(tmp,safe_serialization=True,save_embedding_layers=False)
    if state is not None:torch.save(state,tmp/'resume.pt')
    else:tok.save_pretrained(tmp)
    tmp.rename(dest)

def run(a,tok,data,train,dev,report):
    key={k:getattr(a,k) for k in ['seed','rank','lr','epochs','accum','experts','val','model']}
    key.update({k:report[k] for k in ('file_sha256','map_sha256','rendered_sha256')})
    key['train_order']=train
    key['fast']=a.fast
    state=None
    if a.resume:
        state=torch.load(a.resume/'resume.pt',map_location='cpu',weights_only=True)
        if key!=state['config']:raise RuntimeError('Resume settings or corpus changed')
    elif a.mode=='train' and (list(a.out.glob('step-*')) or (a.out/'adapter').exists()):
        raise SystemExit('目录已有结果。使用新的 --out 或 --resume 续训。')
    m,params=attach(load(a),a)
    probe(m,params,data,train)
    micro=choose(m,params,data,train,a.accum) if a.fast else 1
    if a.mode=='probe':return
    total=a.epochs*math.ceil(len(train)/a.accum)
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.,betas=(.9,.95),fused=True)
    sch=get_cosine_schedule_with_warmup(opt,max(1,math.ceil(total*.05)),total)
    start=0
    if state:
        start=state['step']
        opt.load_state_dict(state['opt'])
        sch.load_state_dict(state['sch'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['gpu_rng'])
        del state
    step=0
    m.train()
    clock=time.monotonic()
    eval_seconds=0.
    eval_count=0
    epoch_steps=math.ceil(len(train)/a.accum)
    check_steps=[s for s in range(1,total+1) if s%epoch_steps==0 or s%a.save_every==0]
    for epoch in range(a.epochs):
        order=train.copy()
        if a.fast:order=order_for_epoch(data,train,a.seed+epoch,a.accum)
        else:random.Random(a.seed+epoch).shuffle(order)
        for offset in range(0,len(order),a.accum):
            step+=1
            if step<=start:continue
            block=order[offset:offset+a.accum]
            count=sum(data[i][1] for i in block)
            opt.zero_grad(set_to_none=True)
            loss=torch.zeros((),device='cuda')
            for j in range(0,len(block),micro):
                part=batch_loss(m,[data[i] for i in block[j:j+micro]])/count
                part.backward()
                loss+=part.detach()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            value=loss.item()
            if not math.isfinite(value):raise RuntimeError(f'Invalid loss step {step}')
            lr=sch.get_last_lr()[0]
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            rec=dict(step=step,total=total,micro=micro,epoch=epoch+1,loss=value,lr=lr,grad=norm.item(),
                     peak_GiB=round(torch.cuda.max_memory_allocated()/GiB,3),
                     elapsed_s=round(time.monotonic()-clock,2))
            if step in check_steps:
                checking=time.monotonic()
                dest=a.out/f'step-{step:05d}'
                save(m,tok,dest,dict(config=key,step=step,opt=opt.state_dict(),sch=sch.state_dict(),
                                    cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()))
                rec['dev_loss']=evaluate(m,data,dev,micro)
                eval_seconds+=time.monotonic()-checking
                eval_count+=1
            rec['elapsed_s']=round(time.monotonic()-clock,2)
            if step-start>=10:
                mean=(rec['elapsed_s']-eval_seconds)/(step-start)
                rec['seconds_per_update']=round(mean,2)
                rec['eta_train_minutes']=round(mean*(total-step)/60,1)
                if eval_count:
                    pending=sum(s>step for s in check_steps)
                    rec['eta_with_checks_minutes']=round((mean*(total-step)+pending*eval_seconds/eval_count)/60,1)
            with (a.out/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(rec)+'\n')
            print(json.dumps(rec),flush=True)
    save(m,tok,a.out/'adapter')
    print('Saved',a.out/'adapter')

@torch.inference_mode()
def sample(a,tok):
    messages=json.loads(a.input.read_text(encoding='utf-8-sig'))['messages']
    if [r['role'] for r in messages]!=['system','user']:raise ValueError('输入只能有 system 和 user 两条消息')
    x=tok.encode(prompt(tok,messages),return_tensors='pt',add_special_tokens=False).to('cuda')
    m=PeftModel.from_pretrained(load(a),str(a.adapter)).eval()
    stops=[tok.convert_tokens_to_ids('<|im_end|>'),tok.eos_token_id]
    y=m.generate(x,attention_mask=torch.ones_like(x),eos_token_id=stops,pad_token_id=tok.pad_token_id,
                 do_sample=False,use_cache=True,max_new_tokens=1024)
    print(tok.decode(y[0,x.size(1):],skip_special_tokens=True))

def main():
    a=args()
    if a.mode!='audit':gpu()
    torch.manual_seed(a.seed)
    tok=AutoTokenizer.from_pretrained(a.model,**source(a))
    if a.mode=='sample':return sample(a,tok)
    data,train,dev,report,mapping=prepare(tok,a.seed,a.val,a.limit)
    frozen=json.loads((ROOT/'check/audit.json').read_text(encoding='utf8'))
    if any(report[k]!=frozen[k] for k in ['rendered_sha256','map_sha256','file_sha256']):
        raise RuntimeError('模板、分词或语料与已验版本不一致')
    if a.mode=='train' and a.out.exists() and any(a.out.iterdir()) and not a.resume:
        raise SystemExit('输出目录非空，请另选 --out 或使用 --resume')
    if a.resume and a.out.exists() and any(a.out.iterdir()):
        raise SystemExit('为保留先前记录，续训时请指定新的 --out。')
    save_report(a.out,report,mapping)
    if a.mode=='audit':return
    print(f'optimizer steps={math.ceil(len(train)/a.accum)*a.epochs}',flush=True)
    run(a,tok,data,train,dev,report)

if __name__=='__main__':main()
