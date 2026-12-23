// Installed inside llama_moe_cache::impl (b13368). One GPU, one request per context.
// RAM owners form a variable non-overlapping tier below the GPU.
// Only authoritative slot entries are cache pages. Upload staging is transient.
struct half_state {
    bool started=false;
    int target=0, ng=0, nr=0, spare=0, checked=0;
    int bad=0, steps=0, active_layer=-1;
    size_t boot=0, initial=0, disk0=0, cpu0=0,pref0=0;
    size_t steps_bytes=0, ram_swaps=0, cpu_count=0, gpu_count=0, disk_count=0;
    size_t resident0=0, resident1=0, pages_missing=0, checks=0;
    uint64_t prime_us=0;
    uint64_t cold0=0, early0=0;
    std::array<unsigned,321> cold_hist{}, pending_hist{};
    std::vector<int> index, keys, snapshot;
    std::vector<uint8_t *> data;
} hs;
using hr=moe_cache_reader;
static constexpr size_t hweight=3*hr::hstride;

const uint8_t * hsrc(int key,int ip) const {
    auto * t=layers[key/256].experts[ip];
    return (const uint8_t *) t->data+size_t(key%256)*hr::hstride;
}
void haudit(const group & g) {
    auto & a=hs;
    int complete=0, overlapping=0, broken=0, mapped=0;
    for (int k=0;k<10240;k++) {
        const int s=g.lru.slot_map[k/256][k%256];
        const int j=a.index[k];
        if (s>=0 && s<a.ng) {
            ++mapped;
            broken+=g.lru.key_of[s]!=k;
            overlapping+=j>=0;
        }
        if (j>=0) {
            complete++;
            broken+=j>a.nr || a.keys[j]!=k || j==a.spare;
        }
    }
    a.checked++;
    if (broken || overlapping || complete!=a.nr || mapped!=a.ng || mapped+complete!=a.target ||
        reader->hmap.size()!=size_t(3*a.nr)) {
        a.bad++;
        GGML_ABORT("Half-pool: owner map failed audit");
    }
}

// Every call is on the single cache owner thread, between completed uploads.
static constexpr uint64_t emb=1ull<<20;
static int eopt(const char * name,int defval,int lo,int hi) {
    const auto *p=std::getenv(name);
    return p?std::clamp(std::atoi(p),lo,hi):defval;
}
struct elastic_state {
    int cap=0, goal=0, floor=1536, lo=0, hi=0, drops=0, grows=0, reclaimed=0, admitted=0;
    int staged=0, permit=0, pressure=0, failures=0, phase=-1, period=0, release_at=0;
    int mem=0, effective=0, commit=0, ws=0;
    int64_t last_check=0, grow_after=0;
    size_t guard=0;
    bool dynamic=true;
} es;
void esample() {
    MEMORYSTATUSEX m={};m.dwLength=sizeof(m);
    if(!GlobalMemoryStatusEx(&m)) GGML_ABORT("XE: memory status unavailable");
    es.mem=int(m.ullAvailPhys/emb);es.commit=int(m.ullAvailPageFile/emb);
    es.effective=es.mem;
    PROCESS_MEMORY_COUNTERS p={};
    if(GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p)))es.ws=int(p.WorkingSetSize/emb);
}
void elog(const char * kind) {
    LLAMA_LOG_INFO("XE %s step=%d gpu=%d host=%d goal=%d cap=%d avail=%d effective=%d floor=%d commit=%d ws=%d views=%zu\n",
        kind,hs.steps,hs.ng,hs.nr,es.goal,es.cap,es.mem,es.effective,es.floor,es.commit,es.ws,reader->hbanks.size());
}
static int eslots(int mib) {
    return int(uint64_t(std::max(0,mib))*emb/hr::hexpert);
}
void edetach(int slot) {
    int k=hs.keys[slot];
    if(k<0)return;
    if(hs.index.at(k)!=slot)GGML_ABORT("XE: bad removal");
    for(int ip=0;ip<3;ip++)if(reader->hmap.erase(uintptr_t(hsrc(k,ip)))!=1)GGML_ABORT("XE: stale key");
    hs.index[k]=-1;hs.keys[slot]=-1;
}
void eshrink(int n) {
    auto &a=hs;
    if(n<0||n>=a.nr)return;
    const int before=a.nr;
    if(a.spare>n){edetach(n);a.spare=n;}
    for(int j=n+1;j<=before;j++)edetach(j);
    a.keys.resize(n+1);a.data.resize(3*(n+1));
    a.nr=n;a.target=a.ng+n;
    if(!reader->hresize(n+1))GGML_ABORT("XE: cannot trim");
    es.lo=std::min(es.lo,n);++es.drops;es.reclaimed+=before-n;
    const int eff=es.effective;esample();es.effective=eff;elog("shrink");
}
// Demand-driven refill only. A block leaving VRAM is copied before its slot is overwritten.
// There is no speculative SSD access and no waiting for a full cache refill.
void ekeep(group &g,int slot) {
    auto &a=hs;
    if(es.permit<=0 || a.nr>=es.goal || !es.dynamic || a.active_layer<0)return;
    int old=a.snapshot.at(slot);
    if(old<0||a.index.at(old)>=0||g.lru.slot_map[old/256][old%256]<a.ng)
        GGML_ABORT("XE: ambiguous eviction");
    const int j=a.nr+1;
    if(!reader->hresize(j+1)){
        es.cap=es.goal=a.nr;es.permit=0;++es.failures;elog("limited");return;
    }
    a.data.resize((j+1)*3);
    auto *base=reader->haddr(size_t(j)*hr::hexpert);
    std::memset(base,0,hr::hexpert);
    for(int ip=0;ip<3;ip++){
        auto *out=base+ip*hr::hslot;
        a.data[3*j+ip]=out;
        ggml_backend_tensor_get(g.banks[ip],out,size_t(slot)*hr::hstride,hr::hstride);
        if(!reader->hmap.emplace(uintptr_t(hsrc(old,ip)),hr::hentry{out,hr::hstride}).second)
            GGML_ABORT("XE: duplicate eviction");
    }
    a.keys.push_back(old);a.index[old]=j;a.nr=j;a.target=a.ng+j;
    es.hi=std::max(es.hi,a.nr);++es.admitted;--es.permit;
    if(a.nr==es.goal)++es.grows;
}
void econtrol(bool token) {
    if(!hs.started)return;
    const int64_t now=ggml_time_us();
    if(!token && now-es.last_check<80000)return;
    es.last_check=now;
    esample();
    const int stage=es.pressure && hs.steps>=es.period ? (hs.steps<es.release_at?1:2):0;
    if(stage==1)es.effective=std::min(es.mem,std::max(0,es.floor+es.pressure-1-int((size_t(hs.nr)*hr::hexpert)/emb)));
    if(stage!=es.phase){es.phase=stage;elog(stage==1?"test_low":stage==2?"test_restored":"live");}
    if(es.commit<480 || es.effective<es.floor || es.ws>4112) {
        int reduced=std::max(0,hs.nr-eslots(std::max({128,es.floor+256-es.effective,es.ws-3900})));
        if(es.commit<480 || es.effective<640)reduced=0;
        // Align to the last live view. Slot zero may be the exchange page.
        if(reduced<hs.nr)reduced=std::max(0,((reduced+1)/int(hr::span))*int(hr::span)-1);
        es.goal=reduced;es.permit=0;
        es.grow_after=now+1200000;
        eshrink(reduced);
    } else if(token) {
        es.permit=0;
        if(es.dynamic && now>=es.grow_after && es.commit>=720 && es.effective>=es.floor+512 && es.ws<3890){
            es.goal=std::min({es.cap,hs.nr+eslots(es.effective-es.floor-384),hs.nr+eslots(4000-es.ws)});
            es.permit=std::min(6,es.goal-hs.nr);
        }
    }
    if(token && hs.steps%16==0)elog("sample");
}

void hprepare(ggml_backend_t backend) {
    if (!reader) return;
    if(hs.started){if(hs.active_layer<0)econtrol(false);return;}
    wchar_t path[4096]={};
    DWORD len=GetEnvironmentVariableW(L"XH_PLAN",path,4096);
    if (!len || len>=4096 || GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES) return;
    const int64_t start=ggml_time_us();
    std::ifstream file(path);
    std::string signature;
    int target=0;
    if (!(file>>signature>>target) || signature!="XE1" || target<256 || target>10240) GGML_ABORT("Half-pool: malformed plan");
    if (groups.size()!=1 || layers.size()!=40 || groups[0].layers.size()!=40 || n_zero!=0 ||
        n_expert_used!=8 || reader->stages.find(backend)==reader->stages.end() || !reader->ok) {
        GGML_ABORT("Half-pool: unsupported backend or model");
    }
    group & g=groups[0];
    auto & lru=g.lru;
    if (g.banks.size()!=3 || g.dev.dev_newer || !g.host || g.id!=0 || is_borrowed(0) ||
        lru.n_expert!=256 || cpu_share!=0 || g.n_slots!=lru.n_slots) GGML_ABORT("Half-pool: unsupported layout");
    for (int il=0;il<40;il++) {
        if (layers[il].experts.size()!=3 || !lru.slot_map[il]) GGML_ABORT("Half-pool: missing expert map");
        for (const auto * t:layers[il].experts) {
            if (!t || !t->data || t->type!=GGML_TYPE_Q3_K || t->ne[2]!=256 ||
                t->nb[2]!=hr::hstride || ggml_nbytes(t)!=256*hr::hstride || pins.has(t) ||
                !reader->find((const uint8_t *)t->data,ggml_nbytes(t))) GGML_ABORT("Half-pool: expected Q3_K_S mmap");
        }
    }
    auto & a=hs;
    a.ng=g.n_slots;
    if(target<a.ng)GGML_ABORT("XE: GPU bank larger than pool plan");
    es.floor=eopt("XE_FLOOR",1536,1024,8192);
    es.cap=std::min(target-a.ng,2752);
    es.dynamic=eopt("XE_DYNAMIC",1,0,1)!=0;
    es.pressure=eopt("XE_TEST",0,0,1);
    es.period=20;es.release_at=56;
    reader->hprefix=path;
    std::vector<int> ranked(target),rank(10240,-1);
    for (int pos=0;pos<target;pos++) {
        int k;
        if (!(file>>k) || k<0 || k>=10240 || rank[k]!=-1) GGML_ABORT("Half-pool: invalid or duplicate key");
        ranked[pos]=k;
        rank[k]=pos;
    }
    a.boot=reader->hdemand.load();
    ggml_backend_synchronize(backend);
    a.index.assign(10240,-1);
    a.snapshot.resize(a.ng);
    HANDLE proc=GetCurrentProcess();
    EmptyWorkingSet(proc);
    if(!SetProcessWorkingSetSizeEx(proc,2ull<<20,4230ull<<20,QUOTA_LIMITS_HARDWS_MAX_ENABLE|QUOTA_LIMITS_HARDWS_MIN_DISABLE))
        GGML_ABORT("XE: working set limit unavailable");
    esample();
    if(es.commit<320||es.mem<640)GGML_ABORT("XE: insufficient system headroom");
    a.nr=std::min(es.cap,eslots(es.mem-es.floor-384));
    if(es.commit<600)a.nr=0;
    if(!reader->hresize(a.nr+1)){
        a.nr=es.cap=0;++es.failures;
        if(!reader->hresize(1))GGML_ABORT("XE: no spare transfer slot");
    }
    // Recheck the actual headroom every 16 pages of experts during startup.
    for(int j=0;j<=a.nr;j++){
        if(j%16==0){
            esample();
            if(es.commit<320||es.mem<640)GGML_ABORT("XE: emergency headroom");
            if(j>0 && (es.mem<es.floor+128||es.commit<560)){
                a.nr=j-1;reader->hresize(j);break;
            }
        }
        std::memset(reader->haddr(size_t(j)*hr::hexpert),0,hr::hexpert);
    }
    a.target=a.ng+a.nr;a.spare=a.nr;
    a.keys.assign(a.nr+1,-1);
    a.data.resize((a.nr+1)*3);
    es.lo=es.hi=es.goal=a.nr;
    const size_t extent=size_t(a.nr+1)*hr::hexpert;
    LLAMA_LOG_INFO("XH lock success=1 pinned=0\n");
    std::vector<hr::piece> jobs;
    jobs.reserve(3*a.nr);
    for (int j=0;j<a.nr+1;j++) {
        if (j<a.nr) {
            a.keys[j]=ranked[a.ng+j];
            a.index[a.keys[j]]=j;
        }
        for (int ip=0;ip<3;ip++) {
            auto * buf=reader->haddr(size_t(3*j+ip)*hr::hslot);
            if (j==a.nr) { a.data[3*j+ip]=buf; continue; }
            const int key=a.keys[j];
            const auto * src=hsrc(key,ip);
            const size_t n=hr::hstride+(key%256==255 ? 0:512);
            const auto * f=reader->find(src,n);
            if (!f || !f->align || f->align>4096) GGML_ABORT("Half-pool: direct read alignment");
            const size_t off=size_t(src-f->addr), skew=off&(f->align-1);
            const size_t amount=GGML_PAD(skew+n,f->align), beg=off-skew;
            if (amount>hr::hslot) GGML_ABORT("Half-pool: oversized direct read");
            a.data[3*j+ip]=buf+skew;
            jobs.push_back({f->fd,beg,amount,std::min(amount,f->size-beg),f->align,buf,nullptr,0,src,skew,n});
        }
    }
    std::sort(jobs.begin(),jobs.end(),[](const auto & l,const auto & r){return l.offs<r.offs;});
    std::atomic<size_t> cursor{0};
    std::atomic<bool> pressure{false};
    std::mutex gate;
    std::vector<std::thread> team;
    for (int t=0;t<8;t++) team.emplace_back([&](){
        for (;;) {
            const size_t i=cursor++;
            if (i>=jobs.size() || pressure.load()) break;
            if ((i%64)<8) {
                std::lock_guard<std::mutex> lock(gate);
                MEMORYSTATUSEX free={};free.dwLength=sizeof(free);
                for (int spin=0;spin<18;spin++) {
                    if (!GlobalMemoryStatusEx(&free)) { pressure.store(true);break; }
                    if (free.ullAvailPhys>=390ull*1024*1024 && free.ullAvailPageFile>=320ull*1024*1024)break;
                    if (spin==17)pressure.store(true);
                    Sleep(70);
                }
            }
            if (!hr::read_piece(jobs[i])) { ++reader->hio_errors; break; }
            reader->hdemand+=jobs[i].n;
            reader->halign+=jobs[i].size;
        }
    });
    for (auto & t:team) t.join();
    if (pressure.load()) GGML_ABORT("Half-pool: low memory while staging, stopped");
    if (reader->hio_errors.load()) GGML_ABORT("Half-pool: failed RAM prefill");
    // Reset the unrelated startup evaluation. Upload in file order for better locality.
    lru.reset_slots(a.ng);
    std::fill(lru.clock.begin(),lru.clock.end(),0);
    std::fill(lru.last_use.begin(),lru.last_use.end(),-1);
    std::fill(lru.crf.begin(),lru.crf.end(),0.f);
    for (auto * map:lru.slot_map) std::fill(map,map+256,lru.empty);
    std::vector<int> sorted(ranked.begin(),ranked.begin()+a.ng);
    std::sort(sorted.begin(),sorted.end());
    std::vector<hr::range> batch;
    for (int s=0;s<a.ng;s++) {
        const int k=sorted[s];
        lru.slot_map[k/256][k%256]=s;
        lru.key_of[s]=k;
        for (int ip=0;ip<3;ip++) {
            batch.push_back({g.banks[ip],size_t(s)*hr::hstride,hsrc(k,ip),hr::hstride});
        }
    }
    std::sort(batch.begin(),batch.end(),[](const auto & l,const auto & r){return uintptr_t(l.src)<uintptr_t(r.src);});
    std::vector<hr::range> contiguous;
    for (auto x:batch) {
        if (!contiguous.empty()) {
            auto & back=contiguous.back();
            if (back.dst==x.dst && back.offs+back.size==x.offs && back.src+back.size==x.src) {
                back.size+=x.size;continue;
            }
        }
        contiguous.push_back(x);
    }
    reader->upload(backend,contiguous);
    ggml_backend_synchronize(backend);
    if (!reader->ok || reader->hio_errors.load()) GGML_ABORT("Half-pool: direct GPU read failed");
    for (const auto & p:jobs) reader->hmap.emplace(uintptr_t(p.src),hr::hentry{p.buf+p.skew,p.n});
    // Start the low-frequency queue with the least likely GPU pages.
    for (int pos=a.ng-1;pos>=0;pos--) {
        const int key=ranked[pos];
        const int s=lru.slot_map[key/256][key%256];
        const float score=pos<320 ? 8.f : pos<1000 ? 4.f : pos<2100 ? 2.f : 1.f;
        lru.crf[key]=score;
        lru.last_use[key]=0;
        lru.move(s,lru.class_of_crf(score));
    }
    lru.n_filled=a.ng;
    g.dev.host_newer=true;
    a.started=true;
    a.initial=reader->hdemand.load()-a.boot;
    a.resident0=reader->hresident();
    esample();elog("initial");
    a.prime_us=ggml_time_us()-start;
    if (xt.enabled) xstart();
    haudit(g);
    LLAMA_LOG_INFO("XH prime gpu=%d ram=%d union=%d boot=%zu prime=%zu took_us=%llu slab=%zu resident=%zu\n",
        a.ng,a.nr,a.target,a.boot,a.initial,(unsigned long long)a.prime_us,extent,a.resident0);
}

// The top-8 selection is already final. Only the owners change.
// The outgoing GPU page becomes the incoming RAM page's replacement.
// An SSD miss replaces a GPU slot, with the old key returning to disk.
size_t hswap(group & g,int il,int64_t nt,size_t hits) {
    auto & a=hs;
    if (!a.started) return 0;
    if (nt==1 && il==0) {
        a.active_layer=0;
        // A new prompt may have been processed between the previous step and this step.
        a.disk0=reader->hdemand.load();a.cpu0=reader->hcpu.load();a.pref0=reader->matched_transfer;
    }
    const bool step=(a.active_layer>=0);
    if (step && (il!=a.active_layer || nt!=1 || hits+fills.size()!=8)) GGML_ABORT("Half-pool: nonsequential decode");
    size_t keep=0,swaps=0;
    for (const auto f:fills) {
        const int newkey=il*256+f.expert;
        const int j=a.index[newkey];
        if (j<0) {ekeep(g,f.slot);fills[keep++]=f;continue;}
        const int old=a.snapshot[f.slot];
        const int spare=a.spare;
        if (old<0 || a.index[old]>=0 || a.keys[j]!=newkey || spare==j) GGML_ABORT("Half-pool: invalid promotion");
        if (step) {
            ++a.checks;
            a.pages_missing+=(hr::hexpert-reader->hresident(size_t(j)*hr::hexpert,hr::hexpert))/4096;
        }
        for (int ip=0;ip<3;ip++) {
            auto * bank=g.banks[ip];
            const size_t off=size_t(f.slot)*hr::hstride;
            auto * out=a.data[3*spare+ip];
            auto * in=a.data[3*j+ip];
            ggml_backend_tensor_get(bank,out,off,hr::hstride);
            ggml_backend_tensor_set(bank,in,off,hr::hstride);
            if (reader->hmap.erase(uintptr_t(hsrc(newkey,ip)))!=1) GGML_ABORT("Half-pool: unmapped page");
            reader->hmap.emplace(uintptr_t(hsrc(old,ip)),hr::hentry{out,hr::hstride});
        }
        a.index[newkey]=-1; a.index[old]=spare;
        a.keys[j]=-1; a.keys[spare]=old; a.spare=j;
        swaps++;
    }
    fills.resize(keep);
    a.ram_swaps+=swaps;
    if (step) {
        a.gpu_count+=hits;
        a.cpu_count+=swaps;
        a.disk_count+=keep;
        a.active_layer++;
    }
    return swaps;
}
void hfinish(group & g,int il) {
    if (!hs.started || il!=39 || hs.active_layer!=40) return;
    hs.active_layer=-1;
    ++hs.steps;
    const uint64_t cold=hs.disk_count-hs.cold0, early=xp.early-hs.early0;
    if (cold>320 || early>cold) GGML_ABORT("X5: bad step histogram");
    ++hs.cold_hist[cold];++hs.pending_hist[cold-early];
    hs.cold0=hs.disk_count;hs.early0=xp.early;
    hs.steps_bytes+=reader->hdemand.load()-hs.disk0;
    if (hs.steps_bytes+reader->matched_transfer!=hs.disk_count*hweight ||
        reader->hcpu.load()-hs.cpu0!=reader->matched_transfer-hs.pref0)
        GGML_ABORT("Half-pool: decode accounting mismatch");
    econtrol(true);
    haudit(g);
}
void hreport() {
    if (!hs.started || !reader) return;
    auto & a=hs;
    haudit(groups[0]);
    for(int n=0;n<=320;n++)if(a.cold_hist[n]||a.pending_hist[n])
        LLAMA_LOG_INFO("X5 hist n=%d cold=%u pending=%u\n",n,a.cold_hist[n],a.pending_hist[n]);
    LLAMA_LOG_INFO("X5 demand_tail=%d\n",xt.demand_tail);
    a.resident1=reader->hresident();
    esample();elog("done");
    LLAMA_LOG_INFO("XE counters lo=%d hi=%d drops=%d grows=%d released=%d admitted=%d failures=%d\n",
          es.lo,es.hi,es.drops,es.grows,es.reclaimed,es.admitted,es.failures);
    LLAMA_LOG_INFO("XH pages checks=%zu missing=%zu\n",a.checks,a.pages_missing);
    LLAMA_LOG_INFO("XH final gpu=%d ram=%d union=%d overlap=0 audits=%d bad=%d steps=%d gpu_hits=%zu ram_hits=%zu disk_hits=%zu swaps=%zu decode_bytes=%zu total_bytes=%zu aligned=%zu failures=%zu resident=%zu\n",
        a.ng,a.nr,a.ng+a.nr,a.checked,a.bad,a.steps,a.gpu_count,a.cpu_count,a.disk_count,a.ram_swaps,a.steps_bytes,
        size_t(reader->hdemand.load()),size_t(reader->halign.load()),size_t(reader->hio_errors.load()),a.resident1);
}
