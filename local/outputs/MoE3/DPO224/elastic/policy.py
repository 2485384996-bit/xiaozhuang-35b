"""Resource selection, monitoring and postconditions for the elastic runner."""
import re
MIB=1<<20
W=1351680
S=1344*1024

def add_options(p):
    p.add_argument('--elastic',action='store_true',help='按可用显存和系统提交量选 GPU 预算，运行时收放物理内存专家缓存')
    p.add_argument('--slots',type=int,help='显存与内存合计专家上限，默认 4608 或已能容纳的更大显存池')
    p.add_argument('--reserve-mib',type=int,default=1536,help='可用物理内存目标下限 MiB，触发回收后有滞回区')
    p.add_argument('--memory-drill',action='store_true',help='仅基准测试，在第 20 到 55 步下调输入的可用量，无额外占用')
    p.add_argument('--vram-reserve-mib',type=int,default=640,help='自动选择 GPU 预算时额外留给桌面和其他应用的显存 MiB')

def validate(p,a):
    if not a.elastic:
        if a.slots is not None or a.memory_drill or a.reserve_mib!=1536 or a.vram_reserve_mib!=640:
            p.error('请同时指定 --elastic')
        return
    if a.lean or a.layout=='legacy' or a.record_routes or a.trace or a.replay or a.adapter!='224' or a.mode not in ('base','split0'):
        p.error('弹性模式仅支持小庄 224 的非回放生成，使用静态排名和按需读盘')
    if not 1024<=a.reserve_mib<=8192 or not 320<=a.vram_reserve_mib<=4096:p.error('余量超出允许范围')
    if a.memory_drill and not a.study_bank:p.error('模拟低内存只支持留出题库')
    if a.slots is not None and not 594<=a.slots<=10240:p.error('总名额需在 594 到 10240 之间')
    a.mode='split0';a.step_stats=True

def choose(a,free,avail,commit,disk):
    # Prefer a full 4240 MiB outside the cache. At the smallest configuration
    # a measured 768 MiB bank can fit with the existing hard 3950 MiB margin.
    max_gpu=min(6416,free-1650-a.vram_reserve_mib, max(768,commit-4240))
    if a.slots is not None:max_gpu=min(max_gpu,((a.slots+2)*W-1)//MIB)
    budget=16*(max_gpu//16) if a.gpu is None else a.gpu
    ng=budget*MIB//W-1
    if budget<768 or free<budget+1650+a.vram_reserve_mib or commit<budget+3950:
        raise RuntimeError(f'可用显存 {free} MiB，物理内存 {avail} MiB，提交余量 {commit} MiB，无法安全分配 {budget} MiB 的专家显存')
    if avail<a.reserve_mib+768:
        raise RuntimeError(f'物理内存可用 {avail} MiB，低于预留值加启动缓冲 {a.reserve_mib+768} MiB')
    limit=a.slots if a.slots is not None else max(ng,4608)
    if limit<ng:raise RuntimeError(f'显存已有 {ng} 个名额，超出总数限制，请调低 --gpu')
    # Compact slabs are temporary file mappings; never consume the last 1.5 GiB.
    cap=max(0,min(limit-ng,2752,(disk-1600)*MIB//S-32))
    return budget,ng,ng+cap,((cap+1)*S+MIB-1)//MIB

def summarize(log,stats):
    pattern=r'XE (\w+) ((?:[a-z_]+=\d+ *)+)'
    events=[]
    for kind,src in re.findall(pattern,log):
        values={k:int(v) for k,v in re.findall(r'([a-z_]+)=(\d+)',src)}
        if kind=='counters':stats['resizes']=values
        else: events.append(dict(kind=kind,**values))
    if len(events)<2 or 'resizes' not in stats:raise RuntimeError('内存回收记录缺失')
    stats['elastic_events']=events
    a,b=stats['prime'],stats['final']
    m=stats['resizes']
    if (events[0]['kind']!='initial' or events[-1]['kind']!='done' or m['failures']
        or a['gpu']!=stats['planned_gpu_slots'] or a['ram']!=events[0]['host'] or b['ram']!=events[-1]['host']
        or a['ram']+m['admitted']-m['released']!=b['ram'] or m['lo']<0 or m['hi']+a['gpu']>stats['planned_slots']
        or any(t['gpu']!=a['gpu'] or not m['lo']<=t['host']<=m['hi'] or (t['host']+32)//32!=t['views'] for t in events)
        or any(q['gpu']+q['ram']!=q['union'] or not 0<=q['ram']<=m['hi'] or q['resident']!=(q['ram']+1)*S for q in (a,b))):
        raise RuntimeError(('弹性缓存收支或驻留校验失败',m,a,b))
    if stats['memory_drill']:
        kinds={e['kind'] for e in events}
        if not {'test_low','test_restored','shrink'}<=kinds or not m['released'] or not m['admitted']:
            raise RuntimeError('未观察到完整的回收、恢复过程')
    print(f"RAM 专家 {a['ram']} → {m['lo']}（最低）→ {b['ram']}，回收 {m['released']} 个，按需补入 {m['admitted']} 个。")
