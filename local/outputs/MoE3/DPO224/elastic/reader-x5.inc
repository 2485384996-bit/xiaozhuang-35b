// Windows-only. The scheduler serializes ownership changes between reader batches.
// A CPU entry holds exactly one expert's gate, up and down. Buffers are 4K-aligned.
static constexpr size_t hstride=450560, hslot=448*1024, hexpert=hslot*3;
struct hentry { const uint8_t * ptr; size_t valid; };
std::map<uintptr_t,hentry> hmap;
struct hrelease { void operator()(uint8_t * p) const { if (p) UnmapViewOfFile(p); } };
// 32 experts = 42 MiB per independently releasable view. Spare slot included.
static constexpr size_t span=32;
std::wstring hprefix;
std::vector<std::unique_ptr<uint8_t,hrelease>> hbanks;
size_t hlen=0;
uint64_t hsequence=0;
bool hresize(size_t count) {
    const size_t need=(count+span-1)/span;
    const size_t original=hbanks.size();
    while(hbanks.size()<need) {
        const std::wstring name=hprefix+L"."+std::to_wstring(++hsequence)+L".cache";
        HANDLE f=CreateFileW(name.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
        if(f==INVALID_HANDLE_VALUE){hbanks.resize(original);return false;}
        HANDLE map=CreateFileMappingW(f,nullptr,PAGE_READWRITE,0,DWORD(span*hexpert),nullptr);
        CloseHandle(f);
        if(!map){hbanks.resize(original);return false;}
        auto *ptr=(uint8_t*)MapViewOfFile(map,FILE_MAP_READ|FILE_MAP_WRITE,0,0,span*hexpert);
        CloseHandle(map);
        if(!ptr){hbanks.resize(original);return false;}
        hbanks.emplace_back(ptr);
    }
    hbanks.resize(need);
    hlen=count*hexpert;
    return true;
}
uint8_t * haddr(size_t at) const {
    constexpr size_t size=span*hexpert;
    if(at>=hlen)GGML_ABORT("XE: outside live host cache");
    return hbanks.at(at/size).get()+at%size;
}
std::atomic<uint64_t> hcpu{0}, hdemand{0}, halign{0};
uint64_t matched_transfer=0;
std::atomic<uint64_t> hio_errors{0};
size_t hcut(const uint8_t * src,size_t n) const {
    if (hmap.empty() || n<hstride) return n;
    const uintptr_t pos=(uintptr_t)src;
    auto it=hmap.lower_bound(pos);
    if (it==hmap.end() || it->first-pos>=n) return n;
    if (it->first!=pos) return it->first-pos;
    return n<=it->second.valid ? n : hstride;
}
bool hread(const piece & p) {
    const auto & lookup=hmap;
    auto it=lookup.find((uintptr_t)p.src);
    if (it!=lookup.end() && p.n<=it->second.valid) {
        std::memcpy(p.buf+p.skew,it->second.ptr,p.n);
        hcpu+=p.n;
        return true;
    }
    if (!read_piece(p)) { ++hio_errors; return false; }
    hdemand+=p.n;
    halign+=p.size;
    return true;
}
size_t hresident(size_t at=0,size_t length=0) const {
    if (!hlen) return 0;
    const size_t end=length?at+length:hlen;
    if (end>hlen || at%4096 || length%4096) return 0;
    PSAPI_WORKING_SET_EX_INFORMATION items[512]={};
    size_t n=0;
    for (size_t offs=at;offs<end;offs+=512*4096) {
        const size_t pages=std::min<size_t>(512,(end-offs)/4096);
        for (size_t k=0;k<pages;++k) items[k].VirtualAddress=haddr(offs+k*4096);
        if (!QueryWorkingSetEx(GetCurrentProcess(),items,(DWORD)(pages*sizeof(items[0])))) return 0;
        for (size_t k=0;k<pages;++k) if (items[k].VirtualAttributes.Valid) n+=4096;
    }
    return n;
}
