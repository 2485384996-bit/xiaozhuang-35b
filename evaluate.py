"""Blind paired review packet. No style decisions are made by string overlap."""
from data import ROOT,sha,json,Path,re,random,Counter
from make_eval import write
import argparse
def reading(path,items):
    from html import escape
    with path.open('w',encoding='utf8') as f:
        f.write("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
        <title>庄方宜 · 两轮试答</title><style>
        body{max-width:1050px;margin:3% auto;padding:0 4%;background:#faf8f3;color:#243b38;font:17px/1.75 system-ui}
        article{border-top:2px solid #aec8bd;margin:26px 0;break-inside:avoid}
        section{display:grid;grid-template-columns:1fr 1fr;gap:15px}
        div,p{white-space:pre-wrap;overflow-wrap:anywhere}div{padding:15px;background:white;border-radius:10px}
        b{display:block;color:#197363} @media(max-width:720px){section{grid-template-columns:1fr}}
        </style><h1>庄方宜 · 两轮试答</h1><p>共 COUNT 题　每道题单独打乱甲乙顺序。</p>""".replace('COUNT',str(len(items))))
        systems=list(dict.fromkeys(r['输入'][0]['content'] for r in items))
        for i,system in enumerate(systems,1):f.write(f'<p>指令 {i}　'+escape(system)+'</p>')
        for r in items:
            tag='' if len(systems)==1 else '　指令 '+str(1+systems.index(r['输入'][0]['content']))
            f.write('<article><h2>'+escape(r['id'])+tag+'</h2><p>'+escape(r['输入'][1]['content'])+'</p><section>')
            for k in ('甲','乙'):f.write('<div><b>'+k+'</b>'+escape(r[k])+'</div>')
            f.write('</section></article>')
def rows(p):
    items=[json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
    result={r['id']:r for r in items}
    if len(result)!=len(items):raise ValueError('duplicate ids')
    return result
def flags(r):
    reasons=[]
    text=r['answer']
    if not r['stopped']:reasons.append('未正常结束')
    p=re.fullmatch(r'心理\n(.+?)\n+(?:小庄)?发言\n?(.*)',text.strip(),re.S)
    if not p or not p[1].strip() or len(re.findall(r'(?m)^(?:心理|(?:小庄)?发言)$',text))!=2:reasons.append('字段异常')
    elif not p[2].strip():reasons.append('空发言需看语境')
    if re.search(r'<\|im_|</?think>|^历史记忆$|^前场景$|^分析$',text,re.M):reasons.append('模板或输入字段混入')
    return reasons
def compare(a,b,folder):
    x,y=rows(a),rows(b)
    prompts=rows(ROOT/'eval/prompts.jsonl')
    rules=rows(ROOT/'eval/judge_only.jsonl')
    if set(x)!=set(y) or not x or set(x)-set(prompts):raise ValueError('Compare identical prompt sets only')
    if any(len(set(z['run'] for z in d.values()))!=1 for d in [x,y]):raise ValueError('mixed runs')
    rng=random.Random(20261213)
    full=[]
    keys=[]
    counts={}
    for id in sorted(x):
        r=rules[id]
        if id[0]=='X' and id[:-1]+'A' not in x or id[0]=='X' and id[:-1]+'B' not in x:
            raise ValueError('incomplete pair')
        count=counts.setdefault(r['split'],Counter())
        count['题数']+=1
        for tag,run in [('旧',x),('新',y)]:
            for label in flags(run[id]):count[tag+label]+=1
        if x[id]['answer']==y[id]['answer']:count['完全相同']+=1
        flip=bool(rng.getrandbits(1))
        a1,b1=(y,x) if flip else (x,y)
        full.append(dict(id=id,输入=prompts[id]['messages'],甲=a1[id]['answer'],乙=b1[id]['answer']))
        keys.append(dict(id=id,新版位置='甲' if flip else '乙',旧版提示=flags(x[id]),新版提示=flags(y[id])))
    folder.mkdir(exist_ok=True,parents=True)
    write(folder/'blind.jsonl',full)
    write(folder/'key.jsonl',keys)
    focus=[]
    for category in counts:
        pool=[q for q in full if rules[q['id']]['split']==category]
        focus+=pool if category in ['contrast','log'] else rng.sample(pool,(len(pool)+9)//10)
    write(folder/'review.jsonl',focus)
    reading(folder/'review.html',focus)
    reading(folder/'blind.html',full)
    stats=dict(文件=[str(a),str(b)],分层=counts,盲评抽取=len(focus))
    (folder/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print(stats)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compare(a.old,a.new,a.out)
