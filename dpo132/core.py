import torch,math,os,random,time
from torch.nn import functional as F
def scores(m,pairs):
    # Right padding never precedes real tokens. Only score assistant + end token.
    items=[item for pair in pairs for item in pair]
    width=max(len(x)-1 for x,n in items)
    rows=[];idx=[];labels=[];owners=[]
    for j,(x,n) in enumerate(items):
        rows.append(x[:-1]+[0]*(width+1-len(x)))
        idx.extend(range(j*width+len(x)-1-n,j*width+len(x)-1))
        labels.extend(x[-n:]);owners.extend([j]*n)
    device=next(m.parameters()).device
    def ids(v):return torch.tensor(v,dtype=torch.long,device=device)
    base=m.get_base_model()
    hidden=base.model(input_ids=ids(rows),use_cache=False,return_dict=True).last_hidden_state
    kept=hidden.flatten(0,1).index_select(0,ids(idx))
    # Bound temporary vocabulary logits for long responses.
    def chunk(h,y):
        return -F.cross_entropy(base.lm_head(h).float(),y,reduction='none')
    targets=ids(labels)
    parts=[]
    for h,y in zip(kept.split(256),targets.split(256)):
        if torch.is_grad_enabled() and len(labels)>512:
            from torch.utils.checkpoint import checkpoint
            parts.append(checkpoint(chunk,h,y,use_reentrant=False))
        else:parts.append(chunk(h,y))
    logp=torch.cat(parts)
    return logp.new_zeros(len(items)).index_add(0,ids(owners),logp).view(-1,2)
def loss_fn(policy,ref,beta):
    diff=beta*(policy-ref)
    gap=diff[:,0]-diff[:,1]
    return -F.logsigmoid(gap),gap
def plan(data,micro,seed=132):
    rng=random.Random(seed)
    order=list(range(len(data)));rng.shuffle(order)
    order.sort(key=lambda j:max(len(x) for x,n in data[j])//32)
    groups=[order[j:j+16] for j in range(0,len(order),16)]
    rng.shuffle(groups)
    return [[g[j:j+micro] for j in range(0,len(g),micro)] for g in groups]
def save_state(path,m,opt,sched,step,key):
    tmp=path.with_name('.stage-'+str(time.time_ns()))
    tmp.mkdir(parents=True)
    m.save_pretrained(tmp,safe_serialization=True,save_embedding_layers=False)
    torch.save(dict(key=key,step=step,opt=opt.state_dict(),schedule=sched.state_dict(),rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),tmp/'state.pt')
    tmp.rename(path)
def restore(path,opt,sched,key):
    s=torch.load(path/'state.pt',weights_only=True,map_location='cpu')
    assert s['key']==key
    opt.load_state_dict(s['opt']);sched.load_state_dict(s['schedule'])
    torch.set_rng_state(s['rng'])
    if s['cuda'] is not None:torch.cuda.set_rng_state(s['cuda'])
    return s['step']
