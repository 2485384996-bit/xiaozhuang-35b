"""小庄 DPO224 独立本机推理。支持半池、轻量路由观测与 189 对照。"""
import argparse, hashlib, json, os, re, secrets, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path
from urllib import request,error
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import shutil
import psutil, ctypes
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]/'work'
sys.path.insert(0,str(HERE.parent))
ROOT=HERE.parent

OUT=ROOT.parent
FOLDER=Path(os.environ.get('XZ_MODEL_DIR',OUT.parent/'models'))
NAME='Qwen3.5-35B-A3B-Base.Q3_K_S'
LAB=FOLDER/(NAME+'.from-Q4-LAB.gguf')
RELEASE=FOLDER/(NAME+'.gguf')
ADAPTERS={'189':(OUT/'xz189-r64-f16.gguf','61b3b48e3f9a3d554ff37ac574393c5ae89d93317cbab02ab346a3bfc8fdacbe'),
          '224':(HERE/'xz224-r64-f16.gguf','1e70faf5ab884671038d5e0e2042f58dc6a988cae62f5ecacd24b1d9d660efbd')}
MiB=2**20

def check(path,full,lora,adapter_sha):
    if not path.is_file():raise FileNotFoundError(path)
    size=path.stat().st_size
    if size==15182197440:
        n=11002048
        head='7c119525b2f06f55dacd22836d85868f4113eb6ef778f73fe9dd0cbf03702d90'
        digest='28d3e44d1504b29027121a357d54f435ffe40c86efb8d0df5bb23eb5f80b688c'
        tag='Q3_K_S 实验版，由 Q4_K_M 再量化'
    elif size==15182184832:
        n=10989440
        head='4fa47110f5cff8f610a4c7cd7f0b42be36f07d6031efcd747669a78f997bf3ef'
        digest='e2cda8a09343179a6a014eecfe1c1290a565f3849fdafdf54661cfeb5490f01b'
        tag='Q3_K_S 发布版，路由档案仍来自实验版'
        full=True
    else:raise ValueError('只支持已核对布局的两种 Q3_K_S 完整文件')
    with path.open('rb') as f:
        if hashlib.sha256(f.read(n)).hexdigest()!=head:raise ValueError('GGUF 头部不匹配')
        if full:
            f.seek(0)
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('模型 SHA-256 不匹配')
    with lora.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=adapter_sha:
            raise ValueError('LoRA 文件不匹配')
    return tag

_nv=None
def gpu():
    global _nv
    if _nv is None:
        try:
            lib=ctypes.WinDLL('nvml.dll')
            handle=ctypes.c_void_p()
            if lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(handle))==0:
                _nv=lib,handle
            else:_nv=False
        except OSError:_nv=False
    if _nv:
        lib,handle=_nv
        mem=(ctypes.c_ulonglong*5)()
        mem[0]=(2<<24)|40
        temp=ctypes.c_uint()
        if lib.nvmlDeviceGetMemoryInfo_v2(handle,mem)==0 and lib.nvmlDeviceGetTemperature(handle,0,ctypes.byref(temp))==0:
            return [mem[3]//MiB,(mem[1]-mem[3]-mem[2]+MiB-1)//MiB,temp.value]
    s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=6,creationflags=subprocess.CREATE_NO_WINDOW)
    return list(map(int,s.splitlines()[0].split(',')))

def prompt(args,fixture):
    if args.message is None:return fixture['text']
    message=input('对方本轮发言 > ') if args.message=='-' else args.message
    if not message.strip() or any(t in v for v in (message,args.history,args.scene,args.analysis) for t in ('<|','<think>','</think>')):
        raise ValueError('请使用非空纯文本')
    user=f'历史记忆\n{args.history}\n\n当前场景\n{args.scene}\n\n对方本轮发言\n{message}\n\n分析\n{args.analysis}'
    return fixture['text'].replace(fixture['messages'][1]['content'],user)

def resources():
    m=(ctypes.c_ulonglong*8)()
    m[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(m):raise OSError('GlobalMemoryStatusEx')
    return m[2]//MiB,m[4]//MiB

def ws_limit(proc):
    # Only the child engine. This does not change system memory or pagefile settings.
    fn=ctypes.windll.kernel32.SetProcessWorkingSetSizeEx
    fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_uint]
    fn.restype=ctypes.c_int
    # Keep startup small. The half-pool code raises its own working-set cap to
    # 4352 MiB immediately before it fills the bounded host expert bank.
    if not fn(int(proc._handle),2*MiB,800*MiB,4):
        raise RuntimeError('无法设置推理进程工作集上限')

def calibrated_scores(ids,table=ROOT/'lookahead/token.bin'):
    """Mix the measured marginal rate and rates conditional on message tokens."""
    from collections import Counter
    tokens=Counter(ids)
    # This fixed-size header contains per-layer activation rates. Only relevant
    # sparse rows are decoded. A new or rare input falls back to the marginal.
    buf=table.read_bytes()
    words=np.frombuffer(buf,dtype='<u4')
    if int(words[0])!=0x31434858 or int(words[1])>20000:raise ValueError('错误的 token 表')
    prior=np.frombuffer(buf,dtype='<f4',offset=8,count=10240).reshape(40,256)
    score=prior.copy()
    j=10242
    for _ in range(int(words[1])):
        tid=int(words[j]);j+=1
        w=tokens[tid]/max(1,len(ids))
        for layer in range(40):
            n,size=int(words[j]),int(words[j+1]);j+=2
            if size>256 or n>100000:raise ValueError('无效的统计行')
            if w and size:
                pairs=words[j:j+2*size].reshape(-1,2)
                score[layer]-=prior[layer]*(w*n/(n+3))
                score[layer,pairs[:,0]]+=pairs[:,1]*(w/(n+3))
            j+=2*size
    if j!=words.size or not np.isfinite(score).all() or not np.allclose(score.sum(1),8,atol=1e-4):
        raise ValueError('条件频率校验失败')
    return .75*prior+.25*score

def plan(path,profile,ids,calibrated=False,table=ROOT/'lookahead/token.bin'):
    pp,present,rate=profile.score(ids)
    # A single global ranking. GPU gets the first N, RAM gets the remaining hot keys.
    key=rate+.010*present+.001*pp
    if calibrated:key=.40*key+.60*calibrated_scores(ids,table)
    order=np.argsort(-key.ravel(),kind='stable')[:5120]
    assert len(set(order))==5120
    tmp=path.with_suffix('.new')
    tmp.write_text('XH1 5120\n'+' '.join(map(str,order.tolist()))+'\n','ascii')
    os.replace(tmp,path)

def static224(path,layout,elastic_slots=None):
    import csv
    with (HERE/'stats/专家排序.csv').open('r',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    col={'reply':'回答排名','all':'合并排名','distinct':'按段去重排名','input':'输入排名'}[layout]
    ranking=sorted((int(r[col]),int(r['层号'])*256+int(r['专家号'])) for r in rows)
    if [n for n,k in ranking]!=list(range(1,10241)) or sorted(k for n,k in ranking)!=list(range(10240)):raise ValueError('专家布局错误')
    tmp=path.with_suffix('.new')
    count=elastic_slots or 5120
    signature='XE1' if elastic_slots else 'XH1'
    tmp.write_text(f'{signature} {count}\n'+' '.join(str(k) for n,k in ranking[:count])+'\n','ascii')
    os.replace(tmp,path)

def execute(args,directory):
    base=RELEASE if args.release else LAB
    LORA,adapter_sha=ADAPTERS[args.adapter]
    print(check(base,args.verify,LORA,adapter_sha),f' + 小庄 LoRA {args.adapter}，尺度 1.0',flush=True)
    layered=args.mode in ('split0','split2','split3')
    engine=HERE/'layers/engine' if layered else ROOT/'lookahead/engine'
    if args.step_stats:engine=HERE/'steps/engine'
    if args.elastic:engine=HERE/'elastic/engine'
    if not (engine/'llama.dll').is_file():raise FileNotFoundError(engine/'llama.dll')
    fixture={'text': '<|im_start|>system\n你是小庄。根据眼前的场景，先写下自己此刻的心理，再写出你实际说的话。<|im_end|>\n<|im_start|>user\n__SCENE__<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'messages': [{}, {'content': '__SCENE__'}]}
    if args.study_bank:
        if hashlib.sha256(args.study_bank.read_bytes()).hexdigest()!='c803784c1edba70546e6963cec40ad519ea78df7d0f4e6bd95fb72ec1fc69ee7':raise ValueError('请先运行 cases224.py 并核对样本版本')
        if not args.series or min(args.series)<20:raise ValueError('选用原采样题时只允许第 20 至 31 号留出样本')
        bank224=json.loads(args.study_bank.read_text('utf8'))
    elif args.series and max(args.series)>=24:raise ValueError('合成样本上限是 23')
    if args.lines:
        if args.lines.stat().st_size>262144:raise ValueError('消息文件过长')
        records=[x.strip() for x in args.lines.read_text('utf-8-sig').splitlines() if x.strip()]
        if not 1<=len(records)<=20:raise ValueError('请提供 1 至 20 条非空消息')
        requests=[]
        for value in records:
            args.message=value
            requests.append((None,prompt(args,fixture)))
    else:
        requests=[(index,prompt(args,fixture)) for index in (args.series or [args.case])]
    policy=None
    free,used,temp=gpu()
    avail,commit=resources()
    budget=min(6416,((free-1936)//16)*16,((commit-4200)//16)*16) if args.gpu is None else args.gpu
    ng=int(budget*MiB//1351680)-1
    ram=0 if args.lean else ((5120-ng+1)*1344+1023)//1024
    need_ram=max(1450,ram+800)
    pool=None
    if args.elastic:
        from elastic.policy import choose
        budget,ng,pool,ram=choose(args,free,avail,commit,shutil.disk_usage(directory).free//MiB)
        need_ram=args.reserve_mib+768
    if budget<(768 if args.lean or args.elastic else 2880) or budget>6416 or free<budget+1900 or avail<need_ram or temp>=84:
        raise RuntimeError(f'显存空闲 {free} MiB，物理内存可用 {avail} MiB，预检要求 {need_ram} MiB，系统提交余量 {commit} MiB，显卡 {temp}°C。已在启动前停止。')
    if commit<budget+3950:raise RuntimeError(f'系统提交余量 {commit} MiB，低于本轮所需安全余量 {budget+3950} MiB。')
    if shutil.disk_usage(directory).free<(ram+1500)*MiB:raise RuntimeError('临时存储余量不足')
    stats=dict(adapter=args.adapter,adapter_sha256=adapter_sha,layout=args.layout,replay=args.replay,mode=args.mode,cutoff=args.cutoff,boost=args.boost,source='DPO224' if args.study_bank else 'demo' if args.message is None and not args.lines else 'local',gpu_cache_mib=budget,ram_budget_mib=ram,before_gpu_mib=used,free_gpu_mib=free,peak_gpu_mib=used,
               peak_process_ws_mib=0,peak_process_commit_mib=0,minimum_commit_mib=commit,minimum_ram_mib=avail,
               peak_both_ws_mib=0,case=args.case,gpu_only=args.lean)
    if args.lean:stats['layout']='gpu_only'
    stats['calibrated_pool']=args.calibrated_pool
    if layered:
        stats.update(history_layers=args.history_layers,tail_mix=args.tail_mix,
                     engine_sha256=hashlib.sha256((engine/'llama.dll').read_bytes()).hexdigest(),
                     table_sha256=None if args.mode=='split0' else hashlib.sha256(args.table.read_bytes()).hexdigest())
    if args.elastic:
        stats.update(elastic=True,planned_gpu_slots=ng,planned_slots=pool,memory_drill=args.memory_drill,
                     reserve_mib=args.reserve_mib,initial_ram_mib=avail,initial_commit_mib=commit,vram_reserve_mib=args.vram_reserve_mib)
        print(f'显存专家预算 {budget} MiB，最多 {pool} 个常驻，RAM 专家池上限约 {ram} MiB，预留 {args.reserve_mib} MiB。',flush=True)
    else:print(f'GPU 专家预算 {budget} MiB，内存专家池约 {ram} MiB。',flush=True)
    path=directory/'plan.txt'
    log=directory/'server.log'
    key=secrets.token_urlsafe(32)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    http=request.build_opener(request.ProxyHandler({}))
    def call(url,body=None,timeout=240):
        buf=json.dumps(body,ensure_ascii=False).encode('utf8') if body is not None else None
        req=request.Request(f'http://127.0.0.1:{port}/'+url,data=buf,headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        return http.open(req,timeout=timeout)
    def obj(url,body=None):
        with call(url,body,10) as r:return json.load(r)
    env=dict(os.environ,LLAMA_API_KEY=key,LLAMA_MOE_CACHE_DIRECT_IO='1',GGML_CUDA_REGISTER_HOST='0',
             LLAMA_MOE_CACHE_IN_GRAPH='0',XH_PLAN=str(path))
    env.pop('LLAMA_MOE_CACHE_TRACE',None)
    if args.elastic:env.update(XE_FLOOR=str(args.reserve_mib),XE_TEST=str(int(args.memory_drill)),XE_DYNAMIC='1')
    if args.trace:
        trace=directory/'routes.mct'
        env['LLAMA_MOE_CACHE_TRACE']=str(trace)
    env.update(CUDA_MODULE_LOADING='LAZY', CUDA_MODULE_DATA_LOADING='LAZY', GGML_CUDA_DISABLE_GRAPHS='1')
    env.update(X4_MODE=args.mode,X4_CUTOFF=str(args.cutoff),X4_BOOST=str(args.boost),X4_TABLE=str(args.table.resolve()))
    if layered:
        env.pop('X5_BLEND',None)
        env['X5_DEMAND_TAIL']=str(args.demand_tail)
        if args.step_stats:stats.update(demand_tail=args.demand_tail,token_cap=args.tokens)
        env.update(X5_PREFIX=str(args.history_layers))
        if args.tail_mix:env.update(X5_BLEND='1')
        if args.mode=='split0':env['X4_MODE']='base'
    if args.record_routes:
        env.update(X4_MODE='collect',X4_PROFILE=str(directory/'counts.bin'))
    if (args.calibrated_pool or args.mode=='token' or args.mode.startswith('mix')) and not Path(env['X4_TABLE']).is_file():
        raise ValueError('尚未建立 token 统计表')
    # Large prompt batches in b13368 bypass the per-token router callback.
    ubatch=32 if (args.record_routes or args.trace) else 128
    cmd=[str(engine/'llama-server.exe'),'--host','127.0.0.1','--port',str(port),'--no-webui','--no-mmproj','--no-warmup',
         '-m',str(base),'--lora',str(LORA),'--parallel','1','--ctx-size','512' if args.study_bank else '2048','-ngl','99','--cpu-moe',
         '--load-mode','mmap','--no-repack','--fit','off','--moe-cache-mib',str(budget),'--moe-cache-cpu-share','0',
         '--batch-size','256','--ubatch-size',str(ubatch),'--cache-ram','0','--ctx-checkpoints','0','--threads','2','--threads-http','1','--threads-batch','2',
         '--no-context-shift','--sleep-idle-seconds','4','-lv','4']
    done=threading.Event()
    def observe(proc):
        try:ps=psutil.Process(proc.pid)
        except psutil.Error:return
        while not done.is_set():
            try:
                m=ps.memory_info()
                stats['peak_process_ws_mib']=max(stats['peak_process_ws_mib'],round(m.peak_wset/MiB))
                stats['peak_process_commit_mib']=max(stats['peak_process_commit_mib'],round(m.peak_pagefile/MiB))
                free_ram,free_commit=resources()
                stats['minimum_ram_mib']=min(stats['minimum_ram_mib'],free_ram)
                stats['minimum_commit_mib']=min(stats['minimum_commit_mib'],free_commit)
                if os.getenv('X4_MONITOR'):print('monitor RAM/commit/WS/private/GPU',free_ram,free_commit,m.wset//MiB,m.pagefile//MiB,gpu()[1],flush=True)
                both=m.peak_wset+psutil.Process().memory_info().peak_wset
                stats['peak_both_ws_mib']=max(stats['peak_both_ws_mib'],round(both/MiB))
                if both>=5_000_000_000 or free_ram<360 or free_commit<280:
                    stats['stopped_for_memory']=True
                    proc.terminate()
                    return
                sample=gpu()
                stats['peak_gpu_mib']=max(stats['peak_gpu_mib'],sample[1])
                if args.elastic and (sample[0]<192 or sample[2]>=87):
                    stats['gpu_guard']=True
                    proc.terminate()
                    return
            except (psutil.Error,subprocess.SubprocessError,OSError):pass
            done.wait(.15 if args.elastic else .5)
    start=time.perf_counter()
    with log.open('wb') as fh:
        proc=subprocess.Popen(cmd,env=env,cwd=engine,stdin=subprocess.DEVNULL,stdout=fh,stderr=fh,creationflags=subprocess.CREATE_NO_WINDOW)
        th=threading.Thread(target=observe,args=(proc,),daemon=True);th.start()
        try:
            ws_limit(proc)
            while True:
                if proc.poll() is not None or time.perf_counter()-start>110:
                    raise RuntimeError('引擎未能加载，检查显存、驱动和模型文件')
                if 'model loaded' in log.read_text('utf8','replace'):
                    try:
                        if obj('health').get('status')=='ok':break
                    except (error.URLError,TimeoutError):pass
                time.sleep(.10)
            ads=obj('lora-adapters')
            if len(ads)!=1 or Path(ads[0]['path']).name!=LORA.name or ads[0]['scale']!=1:
                raise RuntimeError('LoRA 未正确加载')
            stats['load_seconds']=round(time.perf_counter()-start,3)
            trials=[]
            for case,text in requests:
                trial=dict(case=case)
                ids=obj('tokenize',dict(content=text,add_special=False,parse_special=True))['tokens']
                if args.study_bank:
                    ids=bank224[str(case)]['prompt']
                    if args.replay:ids=ids+bank224[str(case)]['continuation']
                    if not 1<=len(ids)<=512 or not all(isinstance(i,int) and 0<=i<248320 for i in ids):raise ValueError('不合法的分词')
                elif case is not None:
                    bank='synthetic.npz' if case<20 else 'longer.npz'
                    with np.load(ROOT/bank,allow_pickle=False) as data:ids=data[f'ids{case}'].tolist()
                elif args.message is None and ids!=fixture['tokens']:raise RuntimeError('模板分词不一致')
                if len(ids)+args.tokens>(512 if args.study_bank else 2048):raise ValueError('超出本次上下文长度，已停止')
                t0=time.perf_counter()
                if not args.lean and not path.exists():
                    if args.layout=='legacy':plan(path,policy,ids,args.calibrated_pool,args.table)
                    else:static224(path,args.layout,pool)
                trial['planning_ms']=round((time.perf_counter()-t0)*1e3,3)
                payload=dict(prompt=ids,temperature=0,seed=189,cache_prompt=False,stop=['<|im_end|>'],lora=[dict(id=ads[0]['id'],scale=1.0)],n_predict=args.tokens,stream=True,return_tokens=True)
                output=[];msg=''
                with call('completion',payload) as stream:
                    for line in stream:
                        if not line.startswith(b'data:'):continue
                        data=line[5:].strip()
                        if not data or data==b'[DONE]':break
                        item=json.loads(data)
                        if item.get('error'):raise RuntimeError('本地生成失败')
                        output+=item.get('tokens',[])
                        chunk=item.get('content','')
                        msg+=chunk
                        if 'first_seconds' not in trial and (msg or output):trial['first_seconds']=round(time.perf_counter()-t0,4)
                        if not args.quiet:print(chunk,end='',flush=True)
                        if item.get('stop'):
                            timings=item['timings']
                            trial.update(prompt_n=timings['prompt_n'],n=timings['predicted_n'],tok_s=round(timings['predicted_per_second'],3))
                            break
                if not args.quiet:print()
                if trial.get('prompt_n')!=len(ids):raise RuntimeError('未收到完整推理统计')
                trial['answer_seconds']=round(time.perf_counter()-t0,4)
                trial['decode_seconds']=round(trial['answer_seconds']-trial['first_seconds'],4)
                trial['step_s']=round((trial['n']-1)/max(.0001,trial['decode_seconds']),3)
                if case is not None or args.message is None:
                    trial['token_sha256']=hashlib.sha256(json.dumps(output).encode()).hexdigest()
                trials.append(trial)
                if args.replay:print(f"回放 {len(trials)}，输入 {len(ids)} 个固定 token。",flush=True)
                else:print(f"第 {len(trials)} 轮，首 token {trial['first_seconds']:.2f} 秒，生成 {trial['tok_s']:.2f} token/s，回答 {trial['answer_seconds']:.2f} 秒。",flush=True)
            stats['trials']=trials
            stats.update(trials[0])
            steps=sum(t['n']-1 for t in trials)
            # With a single trailing prefill token, llama.cpp uses the same single-token
            # execution path as decode. Keep the numerator of throughput generation-only.
            tail_steps=sum(t['prompt_n']%ubatch==1 for t in trials)
            stats['single_token_prompt_tails']=tail_steps
            stats['step_count']=steps
            stats['series_seconds']=round(sum(t['answer_seconds'] for t in trials),4)
            stats['series_tok_s']=round(steps/max(.0001,sum(t['decode_seconds'] for t in trials)),3)
            for _ in range(80):
                logtext=log.read_text('utf8','replace').split('server is exiting sleeping state')[-1]
                direct=re.search(r'llama_moe_cache: direct I/O: ([0-9.]+) MiB read',logtext)
                if direct:break
                time.sleep(.2)
            if not direct or 'direct I/O read failed' in logtext or 'disabled after a failed read' in logtext:raise RuntimeError('直接读盘未成功，不能使用本次读盘统计')
            stats['direct_payload_mib']=float(direct[1])
            if not args.lean:
                def fields(tag):
                    pattern=(r'X4 ' if tag=='stats' else r'XH ')+tag+r' ((?:[a-z0-9_]+=\d+ *)+)'
                    match=re.search(pattern,logtext)
                    if not match:raise RuntimeError('缺少半池统计 '+tag)
                    return {k:int(v) for k,v in re.findall(r'([a-z0-9_]+)=(\d+)',match[1])}
                a=fields('prime');b=fields('final')
                stats['locked']=fields('lock')['pinned']
                pages=fields('pages')
                stats['residency_audit']=pages
                x=fields('stats')
                stats['forecast']=x
                if args.step_stats:
                    hist=[list(map(int,q)) for q in re.findall(r'X5 hist n=(\d+) cold=(\d+) pending=(\d+)',logtext)]
                    if (not hist or re.findall(r'X5 demand_tail=(\d+)',logtext)!=[str(args.demand_tail)]
                        or [q[0] for q in hist]!=sorted(set(q[0] for q in hist)) or hist[-1][0]>320
                        or sum(c for _,c,_ in hist)!=b['steps'] or sum(p for _,_,p in hist)!=b['steps']
                        or sum(n*c for n,c,_ in hist)!=b['disk_hits'] or sum(n*p for n,_,p in hist)!=b['disk_hits']-x['early']):
                        raise RuntimeError('每步冷专家直方图复核失败')
                    stats['hist_cold_pending']=hist
                if layered and args.mode!='split0':
                    per_layer=[{k:int(v) for k,v in re.findall(r'([a-z0-9_]+)=(\d+)',line)}
                               for line in logtext.splitlines() if 'X5 layer id=' in line]
                    n=b['steps']
                    if (len(per_layer)!=40 or [q['id'] for q in per_layer]!=list(range(40))
                        or x['prefix']!=args.history_layers or x['gap']!=int(args.mode[-1]) or x['heads']!=n
                        or sum(q['miss'] for q in per_layer)!=b['disk_hits']
                        or any(sum(q[k] for q in per_layer)!=x[k] for k in ('calls','scored','known','correct','issued','used','early','wait_us'))
                        or any(q['calls']!=n or not (0<=q['early']<=q['used']<=q['shortlist']<=q['rank8']<=q['scored_miss']<=q['miss']<=n*8) for q in per_layer)):
                        raise RuntimeError(('分层路由核验失败',len(per_layer),n,x))
                    stats['per_layer']=per_layer
                    if any(q['issued'] for q in per_layer[40-args.demand_tail:]):raise RuntimeError('尾层出现未预期的预读')
                if args.elastic:
                    from elastic.policy import summarize
                    stats.update(prime=a,final=b)
                    summarize(logtext,stats)
                elif b['union']!=5120 or b['gpu']+b['ram']!=5120 or a['ram']!=b['ram'] or b['resident']!=a['slab']:
                    raise RuntimeError('固定半池大小或驻留异常')
                if (not fields('lock')['success'] or pages['checks']!=b['ram_hits'] or pages['missing'] or b['overlap'] or b['bad'] or b['failures']
                    or a['gpu']!=b['gpu'] or b['steps']!=steps+tail_steps
                    or b['gpu_hits']+b['ram_hits']+b['disk_hits']!=320*b['steps']
                    or b['decode_bytes']+x['saved']!=b['disk_hits']*1351680
                    or x['errors'] or not 0<=x['early']<=x['used']<=x['issued'] or x['used']*1351680!=x['saved']
                    or x['actual']!=b['total_bytes']+x['issued']*1351680 or b['audits']!=b['steps']+2
                    or a['resident']!=a['slab']):
                    raise RuntimeError(('缓存、页驻留或路由计数检查失败',a,b,pages,stats['n']))
                den=b['steps']*320
                stats.update(logical_hit_pct=100*(1-b['disk_hits']/max(den,1)),
                             ready_pct=100*(1-(b['disk_hits']-x['early'])/max(den,1)),
                             prediction_pct=100*x['correct']/max(x['calls']*8,1),
                             useful_pct=100*x['used']/max(x['issued'],1),
                             early_pct=100*x['early']/max(x['issued'],1),
                             physical_payload_mib=x['actual']/MiB,
                             total_decode_mib_step=(b['decode_bytes']+x['issued']*1351680)/MiB/max(1,b['steps']))
                print(f"常驻命中 {stats['logical_hit_pct']:.2f}% ，含提前就绪 {stats['ready_pct']:.2f}% ，预读 {x['issued']} 个，猜中 {x['used']} 个，提前就绪 {x['early']} 个。")
                stats.update(prime=a,final=b,prime_seconds=round(a['took_us']/1e6,4),
                             miss_mib_step=round(b['decode_bytes']/MiB/max(1,b['steps']),4))
                print(f"显存 {b['gpu']} 个，内存 {b['ram']} 个，重复 {b['overlap']} 个，去重后 {b['union']} 个。")
                print(f"装入专家池 {stats['prime_seconds']:.2f} 秒，含预读的每步负载 {stats['total_decode_mib_step']:.1f} MiB。")
            if stats.get('gpu_guard'):raise RuntimeError('显存或温度触发保护，本轮停止')
            if stats.get('stopped_for_memory') or not 0<stats['peak_both_ws_mib']<4768:raise RuntimeError('物理内存验证失败')
            if not args.replay:print(f"共 {len(trials)} 轮，按所有生成步和生成时长合计为 {stats['series_tok_s']:.2f} token/s。")
            print(f"另计冷启动 {stats['load_seconds']:.2f} 秒，两个进程工作集峰值之和 {stats['peak_both_ws_mib']} MiB，整卡采样峰值 {stats['peak_gpu_mib']} MiB。")
            if args.record_routes:
                from lookahead.table import compact
                matches=re.findall(r'X4 profile tokens=(\d+) observations=(\d+) self_checked=(\d+) self_hits=(\d+)',logtext)
                if len(matches)!=1:raise RuntimeError('未取得完整的路由统计')
                distinct,obs,checked,found=map(int,matches[0])
                if checked!=found or not obs or not distinct:raise RuntimeError('路由统计同层核对失败')
                raw=directory/'counts.bin'
                compacted=directory/'compact.bin'
                evidence=compact([raw],compacted)
                if evidence['observations']!=obs or evidence['distinct']!=distinct:raise RuntimeError('聚合计数不符')
                expected=sum(t['prompt_n'] for t in trials)+steps
                if evidence['positions']!=expected or obs!=39*expected+evidence['positions_last_layer']:
                    raise RuntimeError('路由采样未覆盖全部输入位置，未导出本次统计')
                stats['collection']=dict(**evidence,self_checked=checked,self_hits=found)
                with args.record_routes.open('xb') as dst,raw.open('rb') as src:shutil.copyfileobj(src,dst)
                print('已保存本次 token、层号与专家入选次数。')
            if args.trace:
                with args.trace.open('xb') as dst,trace.open('rb') as src:shutil.copyfileobj(src,dst)
                stats['route_sha256']=hashlib.sha256(args.trace.read_bytes()).hexdigest()
            if args.json:print(json.dumps(stats,ensure_ascii=False))
            return stats
        except Exception as problem:
            if args.message is None:
                # Exclude prompts, paths, HTTP headers and credentials.
                for line in log.read_text('utf8','replace').splitlines():
                    if re.search(r'X4|X5:|XE[: ]|XH (prime|final)|Half-pool:|RAM quota|CUDA error|failed to allocate|GGML_ASSERT|out of memory',line):
                        print(line[-330:])
                print('Return code',proc.poll(),'peak',stats['peak_both_ws_mib'],'minimum free RAM and commit',stats['minimum_ram_mib'],stats['minimum_commit_mib'])
            if stats.get('gpu_guard'):raise RuntimeError('显存余量不足或温度较高，已停止本轮推理') from problem
            if stats.get('stopped_for_memory'):raise RuntimeError('物理内存或系统提交余量触发保护，已停止本轮推理') from problem
            raise
        finally:
            done.set()
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            th.join(timeout=7)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    from elastic.policy import add_options,validate
    add_options(cli)
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--message',help='填写对方的发言，使用 - 在运行时读取一行')
    group.add_argument('--case',type=int,choices=range(24),help='合成测试样本号')
    group.add_argument('--series',nargs='+',type=int,choices=range(32),help='连续测试多条输入，原题需另加 --study-bank')
    group.add_argument('--lines',type=Path,help='UTF-8 文件，每行是一条独立发言，连续复用专家池')
    cli.add_argument('--study-bank',type=Path,help='本地经核对的原题分词文件')
    cli.add_argument('--mode',choices=['base','token','h2','h3','mix2','mix3','split0','split2','split3'],default='base')
    cli.add_argument('--history-layers',type=int,default=8,help='前多少层只查历史，后续层用隐藏状态，默认 8')
    cli.add_argument('--tail-mix',action='store_true',help='在后续层的隐藏状态预测中加入历史分数')
    cli.add_argument('--step-stats',action='store_true',help='分层模式记录每步冷专家数分布，不记录具体 token 和路由')
    cli.add_argument('--demand-tail',type=int,default=0,choices=range(41),help='最后 N 层保留打分但只按需读盘，自动启用每步统计')
    cli.add_argument('--cutoff',type=int,choices=range(1,9),default=4)
    cli.add_argument('--boost',type=float,default=.45)
    cli.add_argument('--calibrated-pool',action='store_true',help='首条消息用 189 采样表调整 GPU 和 RAM 常驻顺序')
    cli.add_argument('--table',type=Path,help='指定本机 table.py 生成的稀疏统计表，默认随适配器切换')
    cli.add_argument('--record-routes',type=Path,help='仅配合 base 使用，显式保存本批次分层计数，不覆盖已有文件')
    cli.add_argument('--borrow-4b',action='store_true',help='请求本机 4B 管理器临时让出空闲资源，结束时释放预约')
    cli.add_argument('--history',default='两人正在交谈。')
    cli.add_argument('--scene',default='小庄在听对方说话。')
    cli.add_argument('--analysis',default='对方在等待小庄的回应。')
    cli.add_argument('--tokens',type=int,default=56)
    cli.add_argument('--gpu',type=int,help='专家显存预算 MiB，默认自动留出公共权重、计算缓冲和桌面余量')
    cli.add_argument('--adapter',choices=ADAPTERS,default='224')
    cli.add_argument('--lean',action='store_true',help='只启用 GPU 专家缓存观测路由，不计为半池测试')
    cli.add_argument('--layout',choices=['all','reply','input','distinct','legacy'],default='distinct',help='半池初始布局')
    cli.add_argument('--trace',type=Path,help='显式导出原始路由记录，供本机比对，文件必须不存在')
    cli.add_argument('--replay',action='store_true',help='将已知历史答案拼在输入后，做配对路由观察')
    cli.add_argument('--release',action='store_true',help='验证并使用完整的发布版文件，无下载行为')
    cli.add_argument('--verify',action='store_true',help='启动前对实验版计算完整 SHA-256')
    cli.add_argument('--quiet',action='store_true')
    cli.add_argument('--json',action='store_true')
    args=cli.parse_args()
    if not args.elastic or args.mode!='base' or args.layout=='legacy' or args.adapter!='224' or args.borrow_4b or args.study_bank or args.calibrated_pool or not (args.message or args.lines):
        cli.error('公开版请使用 --elastic --message - 或 --elastic --lines 文件，不含本机题库及其他引擎')
    validate(cli,args)
    if args.demand_tail:
        if args.mode not in ('split2','split3'):cli.error('尾层按需读盘只适用分层预测')
        args.step_stats=True
    if args.step_stats and args.mode not in ('split0','split2','split3'):cli.error('逐步统计只适用于分层引擎')
    if args.table is None:args.table=HERE/'stats/token224.bin' if args.adapter=='224' else ROOT/'lookahead/token.bin'
    if args.mode in ('split2','split3') and not int(args.mode[-1])<=args.history_layers<=40:cli.error('历史层数须在提前层数至 40 之间')
    if args.tail_mix and args.mode not in ('split2','split3'):cli.error('后层混合仅限 split2 与 split3')
    if args.replay:
        if not args.study_bank or not args.trace:cli.error('回放必须指定核验题库和新 trace 路径')
        args.tokens=2
        args.quiet=True
    if args.trace and (args.trace.exists() or not args.trace.parent.is_dir()):cli.error('请提供新的 trace 文件名')
    if args.lean and args.gpu is None:args.gpu=2048
    if args.calibrated_pool and args.layout!='legacy':cli.error('旧版校准只在 legacy 布局工作')
    if args.adapter=='224' and (args.mode in ('token','mix2','mix3','split2','split3') or args.calibrated_pool) and args.table.resolve()==(ROOT/'lookahead/token.bin').resolve():cli.error('请显式提供与 224 匹配的新 token 表')
    if args.study_bank and (args.message or args.lines or args.case is not None):cli.error('题库请配合 --series')
    if args.record_routes and (args.lean or args.mode!='base' or args.record_routes.exists() or not args.record_routes.parent.is_dir()):
        cli.error('请指定新计数文件名、可写目录和 base 模式')
    if args.record_routes and (args.lines or args.series and len(args.series)>4):
        cli.error('采样模式按 1 至 4 条输入分批执行，请勿一次采样整个消息文件')
    if args.lean and args.calibrated_pool:cli.error('纯显存观测不支持自定义半池')
    if not 0<=args.boost<=3:cli.error('权重超限')
    if args.lean and args.mode!='base':cli.error('纯显存观测不支持预测')
    if not (2<=args.tokens<=512):cli.error('参数超出支持范围')
    from contextlib import nullcontext
    reservation=nullcontext()
    if args.message=='-':args.message=input('对方本轮发言 > ')
    if args.borrow_4b:
        from half.idle_guard import borrow
        reservation=borrow()
    with reservation, tempfile.TemporaryDirectory(prefix='moe3-') as tmp:
        execute(args,Path(tmp))
if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,ConnectionError,FileNotFoundError) as exc:
        print('推理中止。',exc,file=sys.stderr)
        sys.exit(1)
