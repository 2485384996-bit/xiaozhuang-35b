// Windows, one inference context, one stream. No predicted ID enters the router.
// The target's cold mask is snapshotted before the real IDs for that layer exist.
x4_statistics xt;

struct xjob {
    int64_t target=-1;
    int token=0,il=0,pick=-1,known=0;
    bool working=false,closed=false,scored=false,success=false,attempt=false,ready=false;
    std::array<float,2048> state{};
    std::array<uint8_t,256> cold{};
    std::array<int,8> top{};
    std::array<uint8_t*,3> src{};
    std::array<const uint8_t*,3> key{};
    uint8_t * scratch=nullptr;
};
struct xlayer {
    uint64_t calls=0,scored=0,known=0,known_hits=0,correct=0,exact=0,miss=0,scored_miss=0;
    uint64_t rank8=0,shortlist=0,newly_cold=0,issued=0,used=0,early=0,wait_us=0;
};
struct xpipe {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::thread> pool;
    bool stop=false;
    std::deque<int> tasks;
    static constexpr int count=8;
    xjob slots[count];
    xlayer tally[40];
    struct release_page { void operator()(uint8_t * p) const {if(p)VirtualFree(p,0,MEM_RELEASE);} };
    std::unique_ptr<uint8_t,release_page> scratch;
    uint64_t calls=0,scored=0,token_seen=0,correct=0,late=0,dropped=0;
    uint64_t issued=0,used=0,early=0,wait_us=0,io_bytes=0,errors=0,heads=0;
    uint64_t bytes_saved=0,extra_us=0,io_us=0,infer_us=0;
    int64_t now=-1,head_at=-2;
    int active=-1;
} xp;

// Post the three aligned expert slices together. Drain every submitted I/O even
// if a different submission fails; never reuse an outstanding buffer or event.
bool xfetch(xjob &j, size_t &bytes,HANDLE *events) {
    OVERLAPPED ov[3]={};
    HANDLE handles[3]={};
    size_t lengths[3]={};
    int posted=0;
    for(int ip=0;ip<3;ip++) {
        auto *src=hsrc(j.il*256+j.pick,ip);
        const auto *f=reader->find(src,hr::hstride);
        if(!f||!f->align||f->align>4096||!events[ip])break;
        const size_t off=size_t(src-f->addr),skew=off&(f->align-1),beg=off-skew;
        const size_t amount=GGML_PAD(skew+hr::hstride,f->align);
        if(amount>hr::hslot||beg>f->size||skew+hr::hstride>f->size-beg)break;
        auto *page=j.scratch+ip*hr::hslot;
        j.src[ip]=page+skew;
        j.key[ip]=src;
        handles[ip]=f->fd;
        lengths[ip]=std::min(amount,f->size-beg);
        ov[ip].Offset=(DWORD)beg;ov[ip].OffsetHigh=(DWORD)(beg>>32);
        ov[ip].hEvent=events[ip];
        if(!ResetEvent(events[ip]))break;
        if(!ReadFile(f->fd,page,(DWORD)amount,nullptr,&ov[ip]) && GetLastError()!=ERROR_IO_PENDING)break;
        bytes+=amount;++posted;
    }
    bool ok=posted==3;
    for(int ip=0;ip<posted;ip++) {
        DWORD got=0;
        if(!GetOverlappedResult(handles[ip],&ov[ip],&got,TRUE)||got<lengths[ip])ok=false;
    }
    return ok;
}

void xworker() {
    HANDLE events[3]={};
    for(auto &e:events)e=CreateEventW(nullptr,TRUE,FALSE,nullptr);
    for (;;) {
        std::unique_lock<std::mutex> lock(xp.mutex);
        xp.cv.wait(lock,[&](){return xp.stop||!xp.tasks.empty();});
        if (xp.stop && xp.tasks.empty())break;
        const int slot=xp.tasks.front();xp.tasks.pop_front();
        auto &j=xp.slots[slot];
        if (j.closed) { j.working=false;xp.cv.notify_all();continue; }
        lock.unlock();
        const int64_t start=ggml_time_us();
        float score[256],p[256];
        int order[256],known=0;
        const bool history=j.il<xt.prefix;
        if(!history)xt.project(j.il-xt.gap,j.il,j.state.data(),score);
        if(history||xt.blend){
            known=xt.conditional_score(j.token,j.il,p);
            for(int e=0;e<256;e++){
                if(history)score[e]=p[e];
                else score[e]+=xt.boost*std::log(.005f+p[e]);
            }
        }
        xt.top(score,order);
        int pick=-1;
        if(j.il<40-xt.demand_tail) {
            for(int k=0;k<xt.cutoff;k++)if(j.cold[order[k]]){pick=order[k];break;}
        }
        const int64_t predicted=ggml_time_us();
        lock.lock();
        xp.infer_us+=predicted-start;
        if(j.closed){j.working=false;xp.cv.notify_all();continue;}
        j.scored=true;
        j.known=known;
        xp.token_seen+=known>0;
        std::copy(order,order+8,j.top.begin());
        j.pick=pick;
        if(pick<0){j.working=false;xp.cv.notify_all();continue;}
        j.attempt=true;
        ++xp.issued;
        lock.unlock();
        size_t bytes=0;
        const bool ok=xfetch(j,bytes,events);
        lock.lock();
        xp.io_us+=ggml_time_us()-predicted;
        xp.io_bytes+=bytes;xp.errors+=!ok;
        j.success=ok;j.ready=true;j.working=false;
        xp.cv.notify_all();
    }
    for(auto e:events)if(e)CloseHandle(e);
}

void xqueue(group &g,int64_t target,int il,int token) {
    const int slot=int(target%xpipe::count);
    std::lock_guard<std::mutex> lock(xp.mutex);
    auto &j=xp.slots[slot];
    if(j.working){++xp.dropped;return;}
    j.target=target;j.token=token;j.il=il;j.pick=-1;j.known=0;
    j.closed=j.scored=j.success=j.attempt=j.ready=false;
    if(il>=xt.prefix)j.state=xt.current;
    auto *map=g.lru.slot_map[il];
    for(int e=0;e<256;e++)j.cold[e]=map[e]>=hs.ng&&hs.index[il*256+e]<0;
    j.working=true;
    xp.tasks.push_back(slot);
    xp.cv.notify_one();
}
void xstart() {
    if (!xp.pool.empty())return;
    if(xt.hidden)xt.weights(*reader->xmodel);
    xt.read_profile();
    xp.scratch.reset((uint8_t*)VirtualAlloc(nullptr,xpipe::count*hr::hexpert,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));
    if(!xp.scratch)GGML_ABORT("X5: staging allocation failed");
    for(int i=0;i<xpipe::count;i++)xp.slots[i].scratch=xp.scratch.get()+i*hr::hexpert;
    for(int i=0;i<2;i++)xp.pool.emplace_back([this](){xworker();});
    // Tokens are known before launching the GPU graph. No hidden state or
    // future-layer result is available here. Startup and prefill are excluded.
    x5_input=[this](int32_t token){
        if(!hs.started||xp.stop||xp.head_at==xp.now)return;
        if((xp.now+1)%40!=0)GGML_ABORT("X5: unexpected input boundary");
        xp.head_at=xp.now;++xp.heads;
        for(int k=0;k<xt.gap;k++)xqueue(groups[0],xp.now+1+k,k,token);
    };
}
void xbefore(ggml_backend_t,group &g,int il) {
    ++xp.now;
    if(xp.now%40!=il||ids.size()!=8)GGML_ABORT("X5: decode order");
    auto &r=xp.tally[il];
    ++xp.calls;++r.calls;
    auto *map=g.lru.slot_map[il];
    bool cold[8]={};
    int misses=0;
    for(size_t i=0;i<8;i++){
        int e=ids[i];
        cold[i]=map[e]>=hs.ng&&hs.index[il*256+e]<0;
        misses+=cold[i];
    }
    r.miss+=misses;
    std::unique_lock<std::mutex> lock(xp.mutex);
    const int slot=int(xp.now%xpipe::count);
    auto &j=xp.slots[slot];
    if(j.target!=xp.now){++xp.late;return;}
    if(j.il!=il||j.token!=x4_tokens[0])GGML_ABORT("X5: ticket/token mismatch");
    j.closed=true;
    if(!j.scored){++xp.late;return;}
    ++xp.scored;++r.scored;r.scored_miss+=misses;
    int hit=0;
    for(int i=0;i<8;i++){
        int e=ids[i];
        const auto it=std::find(j.top.begin(),j.top.end(),e);
        const int pos=int(it-j.top.begin());
        hit+=pos<8;
        if(cold[i]){
            r.rank8+=pos<8;
            r.shortlist+=pos<xt.cutoff;
            r.newly_cold+=!j.cold[e];
        }
    }
    xp.correct+=hit;r.correct+=hit;r.exact+=hit==8;
    if(j.known>0){r.known++;r.known_hits+=hit;}
    if(!j.attempt)return;
    r.issued++;
    if(std::find(ids.begin(),ids.end(),j.pick)==ids.end())return;
    if(j.ready){++xp.early;++r.early;}
    else {
        const int64_t t0=ggml_time_us();
        xp.cv.wait(lock,[&](){return !j.working;});
        const auto elapsed=ggml_time_us()-t0;
        xp.wait_us+=elapsed;r.wait_us+=elapsed;
    }
    if(!j.success)return;
    ++r.used;xp.active=slot;
}
void xafter(group &g,int il) {
    const int64_t t0=ggml_time_us();
    if(xp.active>=0) {
        auto &j=xp.slots[xp.active];
        const auto it=std::find_if(fills.begin(),fills.end(),[&](const auto &f){return f.expert==j.pick;});
        if(it==fills.end())GGML_ABORT("X5: cold prediction unexpectedly resident");
        for(int ip=0;ip<3;ip++){
            if(!reader->hmap.emplace(uintptr_t(j.key[ip]),hr::hentry{j.src[ip],hr::hstride}).second)
                GGML_ABORT("X5: duplicate stage");
        }
        xp.used++;
        xp.bytes_saved+=hweight;
    }
    if(il+xt.gap<40)xqueue(g,xp.now+xt.gap,il+xt.gap,x4_tokens[0]);
    xp.extra_us+=ggml_time_us()-t0;
}
void xend(int) {
    if(xp.active<0)return;
    auto &j=xp.slots[xp.active];
    for(int ip=0;ip<3;ip++){
        if(reader->hmap.erase(uintptr_t(j.key[ip]))!=1)GGML_ABORT("X5: stale transfer");
    }
    reader->matched_transfer+=hweight;
    xp.active=-1;
}
void xstop() {
    x5_input=nullptr;
    {
        std::lock_guard<std::mutex> lock(xp.mutex);
        xp.stop=true;
        xp.cv.notify_all();
    }
    for(auto &t:xp.pool)if(t.joinable())t.join();
    if(!reader||!hs.started)return;
    uint64_t bytes=reader->hdemand.load()+xp.issued*hweight;
    if(xt.enabled){
        for(int l=0;l<40;l++){
            const auto&r=xp.tally[l];
            LLAMA_LOG_INFO("X5 layer id=%d calls=%llu scored=%llu known=%llu known_hits=%llu correct=%llu exact=%llu miss=%llu scored_miss=%llu rank8=%llu shortlist=%llu newly_cold=%llu issued=%llu used=%llu early=%llu wait_us=%llu\n",
                l,r.calls,r.scored,r.known,r.known_hits,r.correct,r.exact,r.miss,r.scored_miss,r.rank8,r.shortlist,r.newly_cold,r.issued,r.used,r.early,r.wait_us);
        }
    }
    LLAMA_LOG_INFO("X4 stats gap=%d calls=%llu scored=%llu known=%llu correct=%llu late=%llu dropped=%llu issued=%llu used=%llu early=%llu wait_us=%llu io_bytes=%llu errors=%llu saved=%llu actual=%llu submit_us=%llu io_us=%llu predict_us=%llu heads=%llu prefix=%d\n",
        xt.gap,xp.calls,xp.scored,xp.token_seen,xp.correct,xp.late,xp.dropped,xp.issued,xp.used,xp.early,xp.wait_us,xp.io_bytes,xp.errors,xp.bytes_saved,bytes,xp.extra_us,xp.io_us,xp.infer_us,xp.heads,xt.prefix);
}
