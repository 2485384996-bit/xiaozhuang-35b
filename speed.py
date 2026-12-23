"""CUDA-only throughput selection. Causal right padding, never score pad positions."""
import time,random,torch
from torch.nn import functional as F

def batch_loss(m,items):
    # Only select the hidden states that predict real assistant tokens.
    rows=[]; positions=[]; labels=[]
    end=max(len(x)-1 for x,n in items)
    for j,(x,n) in enumerate(items):
        rows.append(x[:-1]+[0]*(end+1-len(x)))
        positions.extend(range(j*end+len(x)-1-n,j*end+len(x)-1))
        labels.extend(x[-n:])
    base=m.get_base_model()
    ids=torch.tensor(rows,device='cuda',dtype=torch.long)
    h=base.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
    keep=h.flatten(0,1).index_select(0,torch.tensor(positions,device='cuda'))
    logit=base.lm_head(keep)
    return F.cross_entropy(logit.float(),torch.tensor(labels,device='cuda'),reduction='sum')

def order_for_epoch(data,train,seed,accum):
    # Group nearby lengths then permute whole accumulation batches.
    rng=random.Random(seed)
    ids=train.copy()
    rng.shuffle(ids)
    blocks=[]
    for k in range(0,len(ids),accum*16):
        subset=sorted(ids[k:k+accum*16],key=lambda i:len(data[i][0]))
        blocks.extend(subset[j:j+accum] for j in range(0,len(subset),accum))
    rng.shuffle(blocks)
    return [i for block in blocks for i in block]

def choose(m,params,data,train,accum):
    # Benchmark without optimizer updates. Reserve 15% of total memory.
    ids=sorted(train,key=lambda i:len(data[i][0]))
    targets=sorted(train,key=lambda i:data[i][1])
    free,total=torch.cuda.mem_get_info()
    cap=min(total*.85,free+torch.cuda.memory_allocated()-.08*total)
    timings=[]
    for size in [1,2,4,8,16]:
        if size>accum or accum%size:continue
        m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            def step(block):
                m.zero_grad(set_to_none=True)
                loss=batch_loss(m,[data[i] for i in block])/sum(data[i][1] for i in block)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite benchmark')
            step(ids[-size:])
            step(targets[-size:])
            if torch.cuda.max_memory_allocated()>cap:break
            batch=ids[len(ids)//2:len(ids)//2+size]
            step(batch)
            torch.cuda.synchronize()
            start=time.monotonic()
            for _ in range(3):step(batch)
            torch.cuda.synchronize()
            rate=3*size/(time.monotonic()-start)
            print(f'probe micro={size} rows/s={rate:.2f} peak GiB={torch.cuda.max_memory_allocated()/2**30:.2f}',flush=True)
            timings.append((rate,size))
        except torch.cuda.OutOfMemoryError:
            print('Microbatch probe hit VRAM ceiling, backing off',flush=True)
            break
        finally:
            m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    if not timings:raise RuntimeError('Insufficient memory headroom for even one sample')
    torch.cuda.reset_peak_memory_stats()
    size=max(timings)[1]
    print('Selected microbatch',size,flush=True)
    return size
