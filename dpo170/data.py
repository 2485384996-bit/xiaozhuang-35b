"""Validate the immutable release and render assistant-only causal targets."""
import csv, hashlib, json, math, random, re
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parent
MODEL='Qwen/Qwen3.5-35B-A3B-Base'
REV='0f0813072d2358973511097385626f21fcb6d422'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def load_rows():
    folder=ROOT/'data'
    raw=(folder/'train.jsonl').read_bytes()
    with (folder/'map.csv').open(encoding='utf-8-sig',newline='') as f:
        table=list(csv.DictReader(f))
    manifest=json.loads((folder/'release.json').read_text(encoding='utf-8'))
    if sha(raw)!=manifest['文件SHA256'] or len(table)!=manifest['训练条数']:
        raise ValueError('训练文件或映射表与定稿不一致')
    cases=[]
    for i,(line,r) in enumerate(zip(raw.splitlines(),table,strict=True),1):
        m=json.loads(line)['messages']
        if int(r['训练行'])!=i or sha(line)!=r['内容SHA256'] or not r['同源组']:
            raise ValueError(f'映射错位 {i}')
        if [x['role'] for x in m]!=['system','user','assistant'] or not all(x['content'].strip() for x in m):
            raise ValueError(f'角色或空字段 {i}')
        match=re.fullmatch(r'心理\n(.+?)\n+(?:小庄)?发言\n(.*)',m[-1]['content'],re.S)
        if not match or not match[1].strip() or (not match[2].strip() and int(r['总库行']) not in {4678,4710,4711,4712}):
            raise ValueError(f'目标格式 {i}')
        m[-1]['content']=f'心理\n{match[1]}\n发言\n{match[2]}'.strip()
        cases.append((r,m))
    return cases,sha(raw),sha((folder/'map.csv').read_bytes())

def groups(cases,seed,val):
    # Union recorded siblings and literal repeats even under different system prompts.
    parent=list(range(len(cases)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen={}
    for i,(r,m) in enumerate(cases):
        for item in [('group',r['同源组']),('prompt',m[1]['content'].strip()),('answer',m[2]['content'].strip())]:
            parent[root(i)]=root(seen.setdefault(item,i))
    buckets=defaultdict(list)
    for i in range(len(parent)):
        buckets[root(i)].append(i)
    by=defaultdict(list)
    for j,indices in buckets.items():
        by[cases[j][0]['来源类别']].append(indices)
    rng=random.Random(seed)
    dev=set()
    for category,blocks in sorted(by.items()):
        rng.shuffle(blocks)
        target=round(val*sum(map(len,blocks)))
        count=0
        for block in blocks:
            if abs(target-count-len(block))<abs(target-count):
                dev.update(block)
                count+=len(block)
    train=sorted(set(range(len(parent)))-dev)
    if set(map(root,train))&set(map(root,dev)) or not train or (val and not dev):
        raise RuntimeError('分组失败')
    return train,sorted(dev),list(map(root,range(len(parent))))

def prompt(tok,m):
    return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False)

def encode(tok,m,row):
    prefix=prompt(tok,m[:2])
    target=m[2]['content'].strip()
    full=tok.apply_chat_template(m,tokenize=False,add_generation_prompt=False,enable_thinking=False)
    stop='<|im_end|>'
    if full!=prefix+target+stop+'\n':
        raise ValueError(f'模板与目标不能对齐，总库行 {row}')
    p=tok.encode(prefix,add_special_tokens=False)
    x=tok.encode(full[:-1],add_special_tokens=False)
    if (x[:len(p)]!=p or x[-1]!=tok.convert_tokens_to_ids(stop) or
            tok.decode(x[len(p):-1],skip_special_tokens=False,clean_up_tokenization_spaces=False)!=target or
            any(a in x[len(p):-1] for a in (x[-1],tok.convert_tokens_to_ids('<|im_start|>'),tok.eos_token_id))):
        raise ValueError(f'监督边界错误，总库行 {row}')
    # Prefix includes the template's empty think block. Output includes the end-of-turn id.
    return x,len(x)-len(p)

def prepare(tok,seed,val,limit):
    cases,h,mh=load_rows()
    train,dev,roots=groups(cases,seed,val)
    data=[encode(tok,m,r['总库行']) for r,m in cases]
    lens=sorted(len(x) for x,n in data)
    if lens[-1]>limit:
        raise ValueError(f'最长 {lens[-1]} 超过 {limit}，未截断。请提高 --limit。')
    def stats(part):
        return dict(rows=len(part),groups=len({roots[i] for i in part}),
                    tokens=sum(len(data[i][0]) for i in part),supervised=sum(data[i][1] for i in part),
                    sources=dict(Counter(cases[i][0]['来源类别'] for i in part)))
    report=dict(model=MODEL,revision=REV,file_sha256=h,map_sha256=mh,seed=seed,dev_fraction=val,
                total=len(cases),train=stats(train),dev=stats(dev),max_tokens=lens[-1],
                p95_tokens=lens[math.ceil(.95*len(lens))-1],max_target=max(n for x,n in data),
                stop=tok.convert_tokens_to_ids('<|im_end|>'),base_eos=tok.eos_token_id,
                rendered_sha256=sha(json.dumps(data,separators=(',',':')).encode()))
    devset=set(dev)
    mapping=[(i+1,r['总库行'],roots[i]+1,'dev' if i in devset else 'train',len(data[i][0]),data[i][1])
             for i,(r,m) in enumerate(cases)]
    return data,train,dev,report,mapping

def save_report(folder,report,mapping):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'split.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['训练行','总库行','连通组','用途','总tokens','监督tokens'])
        w.writerows(mapping)
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    from transformers import AutoTokenizer
    import sys
    tok=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
    save_report(ROOT/'check',*prepare(tok,3407,.03,5120)[3:])
