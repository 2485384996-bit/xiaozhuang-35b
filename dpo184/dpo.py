from prepare import *
import sys,argparse,fcntl
sys.path.append(str(R.parent/'xz_sft'))
from core import *
from train import gpu,load,attach,get_cosine_schedule_with_warmup

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['probe','train','resume'])
    p.add_argument('--micro',type=int,choices=[1,2,4,8],default=4)
    p.add_argument('--lr',type=float,default=2e-6)
    p.add_argument('--beta',type=float,default=.1)
    args=p.parse_args()
    gpu()
    assert args.lr>0 and args.beta>0
    lock=(R/'job.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit()
    info=json.loads((R/'audit.json').read_text())
    assert info['ids']==sha(R/'ids.jsonl') and info['adapter']==sha(A/'adapter_model.safetensors') and info['data']==D
    key=dict(info=info,micro=args.micro,lr=args.lr,beta=args.beta,seed=132,core=sha(R/'core.py'),script=sha(R/'dpo.py'))
    data=[json.loads(x) for x in (R/'ids.jsonl').open()]
    assert len(data)==PAIRS
    batches=plan(data,args.micro)
    out=R/'round1'
    ck=sorted(out.glob('step-*'))
    if (out/'adapter').exists():raise SystemExit('round1 already complete')
    if (args.mode=='resume')!=bool(ck):raise SystemExit('Check mode and checkpoints')
    args.resume=ck[-1] if ck else A
    args.model=str(M);args.experts='grouped_mm'
    torch.manual_seed(132)
    m,params=attach(load(args),args)
    assert all(p.requires_grad for p in params) and sum(p.numel() for p in params)==57016320
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.,betas=(.9,.95),fused=True)
    sched=get_cosine_schedule_with_warmup(opt,12,len(batches))
    start=restore(args.resume,opt,sched,key) if ck else 0
    chunks=[b for g in batches for b in g]
    def select(b):return [data[j] for j in b]
    def probe(b):
        m.eval()
        with torch.no_grad():r=scores(m,select(b))
        m.train()
        loss,g=loss_fn(scores(m,select(b)),r,args.beta)
        loss.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert torch.isfinite(loss).all() and grad.item()>0 and abs(loss.mean().item()-math.log(2))<.02
        opt.zero_grad(set_to_none=True)
        print('probe',len(b),loss.mean().item(),grad.item(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    probe(max(chunks,key=lambda b:max(len(x) for j in b for x,n in data[j])*len(b)))
    probe(max(chunks,key=lambda b:sum(n for j in b for x,n in data[j])))
    if args.mode=='probe':return
    out.mkdir(exist_ok=True)
    cache=out/('ref-'+str(args.micro)+'.pt')
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=True)
        assert saved['key']==key
        ref=saved['ref'].cuda()
    else:
        assert not ck
        m.eval()
        ref=torch.full((len(data),2),float('nan'),device='cuda')
        with torch.no_grad():
            for t,b in enumerate(chunks):
                ref[b]=scores(m,select(b))
                if t%100==0:print('reference',t,len(chunks),flush=True)
        assert torch.isfinite(ref).all()
        tmp=cache.with_suffix('.tmp')
        torch.save(dict(key=key,ref=ref.cpu()),tmp);tmp.replace(cache)
    assert ref.shape==(PAIRS,2) and torch.isfinite(ref).all()
    m.train();tic=time.time()
    for step,g in enumerate(batches[start:],start+1):
        count=sum(map(len,g));stats=[]
        for b in g:
            loss,gap=loss_fn(scores(m,select(b)),ref[b],args.beta)
            (loss.sum()/count).backward()
            stats.append(torch.stack([loss.detach(),gap.detach(),(gap>0).float()],1))
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        metrics=torch.cat(stats).mean(0).tolist()
        assert all(math.isfinite(x) for x in metrics)
        if step==1:assert abs(metrics[0]-math.log(2))<.02
        opt.step();sched.step();opt.zero_grad(set_to_none=True)
        log=json.dumps(dict(step=step,total=len(batches),loss=metrics[0],gap=metrics[1],train_win=metrics[2],grad=grad.item(),lr=sched.get_last_lr()[0],peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-tic))
        print(log,flush=True)
        with (out/'metrics.jsonl').open('a') as f:print(log,file=f)
        if step%160==0 or step==len(batches):save_state(out/f'step-{step:05d}',m,opt,sched,step,key)
    tmp=out/('adapter-'+str(time.time_ns()))
    m.save_pretrained(tmp,safe_serialization=True,save_embedding_layers=False)
    tmp.rename(out/'adapter')
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
