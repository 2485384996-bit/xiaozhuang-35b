#include <functional>
static thread_local std::function<void(int32_t)> x5_input;
void x5_token_input(int32_t id) { if(x5_input) x5_input(id); }
// One context, one GPU, one request at a time. These inputs are populated by llama-graph.cpp.
extern int32_t x4_tokens[1024],x4_nt;
extern ggml_tensor * x4_hidden[40];
struct x4_record {
    uint32_t seen[40]={};
    uint32_t selections[40*256]={};
};
struct x4_statistics {
    std::map<int32_t,x4_record> hist;
    uint64_t observations=0;
    std::string mode;
    bool sample=false,enabled=false,hidden=false,blend=false;
    int gap=2,prefix=8;
    int cutoff=4, demand_tail=0;
    float boost=.45f;
    float norms[40][2048]={};
    std::vector<float> gates;
    uint64_t self_checked=0,self_hits=0;
    double self_error=0;
    bool loaded=false;
    std::array<float,2048> current{};
    x4_statistics() {
        const char * m=std::getenv("X4_MODE");
        mode=m ? m : "base";
        if (mode!="base" && mode!="split2" && mode!="split3") GGML_ABORT("X5: invalid predictor mode");
        enabled=(mode!="base");
        if (const char * c=std::getenv("X5_DEMAND_TAIL")) demand_tail=std::clamp(std::atoi(c),0,40);
        gap=mode=="split3"?3:2;
        if(const char *c=std::getenv("X5_PREFIX"))prefix=std::clamp(std::atoi(c),gap,40);
        hidden=enabled && prefix<40;
        blend=hidden && std::getenv("X5_BLEND")!=nullptr;
        if (const char * c=std::getenv("X4_CUTOFF")) cutoff=std::clamp(std::atoi(c),1,8);
        if (const char * c=std::getenv("X4_BOOST")) boost=std::clamp(float(std::atof(c)),0.f,3.f);
    }
    void weights(const llama_model & model) {
        if (loaded) return;
        if (hidden) {
            gates.resize(40*256*2048);
            for (int l=prefix-gap;l<40;l++) {
                const auto * w=model.layers[l].ffn_gate_inp;
                const auto * n=model.layers[l].attn_post_norm;
                if (!w || !n || w->type!=GGML_TYPE_F32 || n->type!=GGML_TYPE_F32 ||
                    ggml_nelements(w)!=256*2048 || ggml_nelements(n)!=2048)
                    GGML_ABORT("X4: unrecognized gate or norm");
                if(l>=prefix)ggml_backend_tensor_get(w,gates.data()+l*256*2048,0,256*2048*sizeof(float));
                ggml_backend_tensor_get(n,norms[l],0,2048*sizeof(float));
            }
        }
        loaded=true;
    }
    void count(int il,int64_t nt,const std::vector<int32_t> & ids) {
        if (nt<=0 || nt>x4_nt || ids.size()!=size_t(nt)*8 || x4_nt>1024) GGML_ABORT("X4: incompatible token input");
        for (int j=0;j<nt;j++) {
            auto & h=hist[x4_tokens[x4_nt-int(nt)+j]];
            ++h.seen[il];++observations;
            for (int k=0;k<8;k++) ++h.selections[il*256+ids[8*j+k]];
        }
    }
    void save() const {
        if (!sample || !observations) return;
        wchar_t path[4096];
        DWORD n=GetEnvironmentVariableW(L"X4_PROFILE",path,4096);
        if (!n || n>=4096) GGML_ABORT("X4: histogram path");
        std::ofstream f(path,std::ios::binary|std::ios::trunc);
        const uint32_t header[]={0x30344858u,uint32_t(hist.size()),40,256};
        f.write((const char*)header,sizeof(header));
        for (const auto & h:hist) {
            f.write((const char*)&h.first,4);
            f.write((const char*)&h.second,sizeof(x4_record));
        }
        f.close();
        if (!f) GGML_ABORT("X4: failed saving aggregate statistics");
        LLAMA_LOG_INFO("X4 profile tokens=%zu observations=%llu self_checked=%llu self_hits=%llu\n",
              hist.size(),(unsigned long long)observations,(unsigned long long)self_checked,(unsigned long long)self_hits);
    }
    // Compact sparse token histogram, created locally on the same quantization and adapter.
    std::array<float,10240> prior{};
    struct conditional { int32_t n; std::vector<std::pair<int,float>> update; };
    std::unordered_map<int32_t,std::array<conditional,40>> lookup;
    void read_profile() {
        wchar_t path[4096];
        DWORD n=GetEnvironmentVariableW(L"X4_TABLE",path,4096);
        if (!n || n>=4096) GGML_ABORT("X4: missing table");
        std::ifstream f(path,std::ios::binary);
        const auto next=[&](){uint32_t v=0;f.read((char*)&v,4);if(!f)GGML_ABORT("X4: short table");return v;};
        if (next()!=0x31434858u) GGML_ABORT("X4: table format");
        uint32_t cnt=next();
        if(cnt>20000)GGML_ABORT("X4: table size");
        f.read((char*)prior.data(),sizeof(prior));
        for (uint32_t i=0;i<cnt;i++) {
            const uint32_t tok=next();
            auto & tbl=lookup[int(tok)];
            for (int l=0;l<40;l++) {
                auto & row=tbl[l];
                row.n=int(next());
                auto num=next();
                if (num>256 || row.n<0 || row.n>100000)GGML_ABORT("X4: corrupt histogram");
                for(uint32_t z=0;z<num;z++){
                    const uint32_t k=next(), c=next();
                    if(k>=256 || c>uint32_t(row.n))GGML_ABORT("X4: bad table entry");
                    row.update.emplace_back(int(k),float(c));
                }
            }
        }
    }
    int conditional_score(int token,int il,float * p) const {
        auto it=lookup.find(token);
        auto * row=it==lookup.end()?nullptr:&it->second[il];
        const int n=row?row->n:0;
        const float denom=1.0f/(n+3);
        for(int e=0;e<256;e++)p[e]=prior[il*256+e]*3.0f*denom;
        if(row)for(auto u:row->update)p[u.first]+=u.second*denom;
        return n;
    }
    static float dot(const float * x,const float * w) {
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
        for(int k=0;k<2048;k+=32) {
            a=_mm256_fmadd_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(w+k),a);
            b=_mm256_fmadd_ps(_mm256_loadu_ps(x+k+8),_mm256_loadu_ps(w+k+8),b);
            c=_mm256_fmadd_ps(_mm256_loadu_ps(x+k+16),_mm256_loadu_ps(w+k+16),c);
            d=_mm256_fmadd_ps(_mm256_loadu_ps(x+k+24),_mm256_loadu_ps(w+k+24),d);
        }
        __m256 t=_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d));
        __m128 y=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
        y=_mm_hadd_ps(y,y);y=_mm_hadd_ps(y,y);
        return _mm_cvtss_f32(y);
    }
    void project(int source,int target,const float * x,float * score) const {
        float t[2048];
        if (source!=target) {
            for(int i=0;i<2048;i++){
                float g=norms[source][i];
                t[i]=std::abs(g)>1e-7f ? x[i]*norms[target][i]/g:0.f;
            }
            x=t;
        }
        const float * start=gates.data()+size_t(target)*256*2048;
        for(int e=0;e<256;e++) score[e]=dot(x,start+e*2048);
    }
    static void top(const float * score,int * order) {
        for (int e=0;e<256;e++)order[e]=e;
        std::partial_sort(order,order+8,order+256,[&](int a,int b){return score[a]==score[b] ? a<b : score[a]>score[b];});
    }
    void check(int il,const std::vector<int32_t> & ids) {
        float s[256];int r[256];
        project(il,il,current.data(),s);
        top(s,r);
        for(int e:ids)self_hits+=std::find(r,r+8,e)!=r+8;
        self_checked+=8;
    }
};
