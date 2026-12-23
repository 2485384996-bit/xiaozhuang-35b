"""Build the elastic Windows llama.dll with VS 2022 and the original b13368 binaries."""
from pathlib import Path
import re, subprocess, hashlib, sys, os, zipfile, shutil, difflib, argparse, concurrent.futures

here=Path(__file__).resolve().parent
home=here.parents[1]
project=home.parents[1]
stock=home.parent/'llama-b13368'
out=here/'engine'
work=project/'work'
dev=work/'dev3'
src=dev/'llama'
build=dev/'build'
vc_default=Path('C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.44.35207')
p=argparse.ArgumentParser()
p.add_argument('--vc',type=Path,default=vc_default)
p.add_argument('--sdk',type=Path,default=dev/'sdk')
p.add_argument('--zip',type=Path,default=work/'llama-src.zip')
p.add_argument('--jobs',type=int,default=2)
p.add_argument('--stage',action='store_true')
p.add_argument('--compile-only',action='store_true')
opts=p.parse_args()
vc=opts.vc.resolve()
sdk=opts.sdk.resolve()
bin=vc/'bin/Hostx64/x64'
assert bin.joinpath('cl.exe').is_file()
build.mkdir(parents=True,exist_ok=True)
def write(f,buf):
    if isinstance(buf,str):buf=buf.encode('utf8')
    if f.is_file() and f.read_bytes()==buf:return
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_bytes(buf)

def replace_one(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

with opts.zip.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()=='4b7bd84e4dd0d35bd086dc6c29e165edad1b6276014d584203f71b06b52d3efb'
with zipfile.ZipFile(opts.zip) as z:
    for name in z.namelist():
        key=name.partition('/')[2]
        if not key.startswith(('src/','include/','ggml/include/')) or key.endswith('/'):continue
        f=(src/key).resolve()
        assert f.is_relative_to(src)
        if key=='src/llama-moe-cache.cpp':
            orig=z.read(name).decode('utf8')
            continue
        write(f,z.read(name))
unit=build/'llama-moe-elastic.cpp'
alternate=build/'llama-graph-layers.cpp'
lean=build/'llama-mmap-lookahead.cpp'
original_map=(src/'src/llama-mmap.cpp').read_text('utf8')
lean_map=replace_one(original_map,'if (prefetch > 0) {\n#if _WIN32_WINNT','if (false) {\n#if _WIN32_WINNT')
lean_map=replace_one(lean_map,'void llama_prefetch(llama_memory_ranges mr) {','void llama_prefetch(llama_memory_ranges mr) {\n    return; // X4 handles its own bounded I/O')
write(lean,lean_map)
write(here/'mmap.patch',''.join(difflib.unified_diff(original_map.splitlines(True),lean_map.splitlines(True),fromfile='a/src/llama-mmap.cpp',tofile='b/src/llama-mmap.cpp')))
graph_orig=(src/'src/llama-graph.cpp').read_text('utf8')
graph=replace_one(graph_orig,'#include "llama-graph.h"','''#include "llama-graph.h"
void x5_token_input(int32_t id);
int32_t x4_tokens[1024]={},x4_nt=0;
ggml_tensor * x4_hidden[40]={};
''')
graph=replace_one(graph,'void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {','''void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    x4_nt=0;
    if (ubatch->token && ubatch->n_tokens<=1024) {
        x4_nt=int32_t(ubatch->n_tokens);
        std::copy(ubatch->token,ubatch->token+x4_nt,x4_tokens);
        if(x4_nt==1)x5_token_input(x4_tokens[0]);
    }''')
graph=replace_one(graph,'        cb(logits, "ffn_moe_logits", il);','''        cb(logits, "ffn_moe_logits", il);
        if (n_tokens==1 && il>=0 && il<40 && cur->ne[0]==2048) {
            x4_hidden[il]=cur;
            ggml_set_output(cur);
        }''')
write(alternate,graph)
write(here/'graph.patch',''.join(difflib.unified_diff(graph_orig.splitlines(True),graph.splitlines(True),fromfile='a/src/llama-graph.cpp',tofile='b/src/llama-graph.cpp')))
s=replace_one(orig,'#include <algorithm>','#include <algorithm>\n#include <atomic>\n#include <map>')
s=replace_one(s,'#include <windows.h>','#include <windows.h>\n#include <psapi.h>')
s=replace_one(s,'    void worker() {','    #include "reader.inc"\n\n    void worker() {')
s=replace_one(s,'            const bool res = read_piece(p);','            const bool res = hread(p);')
s=replace_one(s,'                const size_t n      = std::min(r.size - done, slot_size - skew);','                const size_t n = hcut(r.src+done,std::min(r.size - done, slot_size - skew));')
s=replace_one(s,'    ~impl() {','    #include "exclusive.inc"\n\n    ~impl() {')
s=replace_one(s,'        log_stats();','        hreport();\n        log_stats();')
s=replace_one(s,'reader->bytes/1024.0/1024.0','reader->hdemand.load()/1024.0/1024.0')
s=replace_one(s,'        // large batches only read the cache, so the experts used in generation stay in it','        hprepare(backend);\n        // large batches only read the cache, so the experts used in generation stay in it')
s=replace_one(s,'        size_t n_hit = 0;','        hprepare(backend);\n        if (hs.started) hs.snapshot=g.lru.key_of;\n        size_t n_hit = 0;')
s=replace_one(s,'        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together\n        size_t bytes = 0;', '        const size_t promoted=hswap(g,il,n_tokens,n_hit);\n        size_t bytes = promoted*hweight;')
s=replace_one(s,'        st.misses += fills.size() + cpu.size();','        st.misses += fills.size() + cpu.size()+promoted;\n        hfinish(g,il);')
s=replace_one(s,'namespace {','''#include <immintrin.h>
#include <deque>
#include "observe-x5.inc"
namespace {''')
s=replace_one(s,'    bool   ok    = true;','    const llama_model * xmodel=nullptr;\n    bool   ok    = true;')
s=replace_one(s,'        size_t align_max = 1;','        xmodel=&model;\n        size_t align_max = 1;')
s=replace_one(s,'    #include "exclusive.inc"','''    #include "exclusive-x5.inc"
    #include "async-x5.inc"''')
s=replace_one(s,'    #include "reader.inc"','    #include "reader-x5.inc"')
s=replace_one(s,'        hreport();','        xstop();\n        hreport();')
s=replace_one(s,'        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));','''        const bool xdecode=n_tokens==1 && x4_nt==1;
        if (xdecode && xt.hidden && il+xt.gap<40 && il+xt.gap>=xt.prefix) {
            ggml_tensor * h=x4_hidden[il];
            if (!h || h->type!=GGML_TYPE_F32 || ggml_nelements(h)!=2048 || !ggml_is_contiguous(h))
                GGML_ABORT("X4: missing router input");
            ggml_backend_tensor_get_async(backend,h,xt.current.data(),0,8192);
        }
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));''')
s=replace_one(s,'        if (hs.started) hs.snapshot=g.lru.key_of;','''        if (xt.sample && x4_nt>0 && (x4_nt!=2 || xt.observations)) {
            xt.count(il,n_tokens,ids);
            if (xdecode) {
                xt.weights(*reader->xmodel);
                xt.check(il,ids);
            }
        }
        if (hs.started) hs.snapshot=g.lru.key_of;
        if (hs.started && xdecode && xt.enabled) xbefore(backend,g,il);''')
s=replace_one(s,'        const size_t promoted=hswap(g,il,n_tokens,n_hit);','''        const size_t promoted=hswap(g,il,n_tokens,n_hit);
        if (hs.started && xdecode && xt.enabled) xafter(g,il);''')
s=replace_one(s,'        hfinish(g,il);','''        if (hs.started && xdecode && xt.enabled) xend(il);
        hfinish(g,il);''')
write(unit,s)
write(here/'llama-moe-cache.patch',''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),
          fromfile='a/src/llama-moe-cache.cpp',tofile='b/src/llama-moe-cache.cpp')))
for incfile in ['reader-x5.inc','exclusive-x5.inc','observe-x5.inc','async-x5.inc']:write(build/incfile,(here/incfile).read_bytes())
tpl=(src/'src/llama-version.h.in').read_text(encoding='utf8')
write(build/'llama-version.h',tpl.replace('@LLAMA_VERSION@','1.2.0').replace('@LLAMA_BUILD_COMMIT@','b13368'))
cm=(src/'src/CMakeLists.txt').read_text('utf8')
units=[src/'src'/path for path in cm.split('set(LLAMA_CORE_SOURCES')[1].split(')')[0].split()]
models=sorted((src/'src/models').glob('*.cpp'),key=lambda f:f.name.lower())
for i in range(0,len(models),16):
    f=build/f'unity{i//16}.cpp'
    write(f,''.join('#include "models/'+m.name+'"\n' for m in models[i:i+16]))
    units.append(f)

env=os.environ.copy()
env['PATH']=str(bin)+os.pathsep+env['PATH']
def run(cmd):
    r=subprocess.run([str(x) for x in cmd],env=env,cwd=build,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    msg=r.stdout.decode('utf8','replace')
    if r.returncode:
        msg=r.stdout.decode('mbcs','replace')
        raise RuntimeError(f'{cmd[0]}: {msg[:2400]}')
    return msg
def exports(dll):
    ans=re.findall(r'^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)',run([bin/'dumpbin.exe','/nologo','/exports',dll]),re.M)
    assert len(ans)>10,dll
    return set(ans)

for name in ['ggml','ggml-base']:
    dll=name+'.dll'
    symbols=sorted(exports(stock/dll))
    write(build/(name+'.def'),'LIBRARY '+dll+'\nEXPORTS\n'+'\n'.join(symbols)+'\n')
    run([bin/'lib.exe','/nologo','/machine:x64','/def:'+name+'.def','/out:'+name+'.lib'])
print('prepared',len(units),'translation units,',len(models),'model sources',flush=True)
if opts.stage:sys.exit(0)
inc=max(x for x in (sdk/'Include').glob('10.*') if (x/'um/windows.h').is_file())
env['INCLUDE']=os.pathsep.join(str(x) for x in [vc/'include',inc/'ucrt',inc/'shared',inc/'um',inc/'winrt'])
flags=['/nologo','/c','/std:c++17','/O2','/MD','/utf-8','/EHsc','/bigobj','/DNOMINMAX','/DLLAMA_BUILD','/DLLAMA_SHARED','/DGGML_SHARED','/D_CRT_SECURE_NO_WARNINGS','/DNDEBUG','/Zc:__cplusplus']+['/I'+str(f) for f in [src/'src',build,src/'include',src/'ggml/include']]
def compile_one(f):
    dst=build/(f.stem+'.obj')
    deps=[f]
    if f==unit:deps.extend([build/t for t in ['reader-x5.inc','exclusive-x5.inc','observe-x5.inc','async-x5.inc']]+[Path(__file__)])
    if not dst.exists() or any(x.stat().st_mtime>dst.stat().st_mtime for x in deps):
        run([bin/'cl.exe',*flags,*(['/arch:AVX2'] if f==unit else []),f,'/Fo'+str(dst)])
        print(f.stem,flush=True)
    return dst
units.remove(src/'src/llama-moe-cache.cpp')
units.remove(src/'src/llama-graph.cpp')
units.remove(src/'src/llama-mmap.cpp')
units.append(lean)
objs=[compile_one(unit),compile_one(alternate)]
with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
    objs+=list(pool.map(compile_one,units))
if opts.compile_only:sys.exit(0)
lib=max(x for x in (sdk/'Lib').glob('10.*') if (x/'um/x64/kernel32.lib').is_file())
env['LIB']=os.pathsep.join(str(x) for x in [vc/'lib/x64',lib/'ucrt/x64',lib/'um/x64'])
run([bin/'link.exe','/nologo','/dll','/machine:x64','/opt:ref','/opt:icf','/out:llama-elastic.dll',*objs,'ggml.lib','ggml-base.lib','kernel32.lib','advapi32.lib','user32.lib','psapi.lib'])
a,b=exports(stock/'llama.dll'),exports(build/'llama-elastic.dll')
if a-b:raise RuntimeError(('missing exports',a-b))
print('compatible exports',len(a),'patched',len(b))
out.mkdir(exist_ok=True)
assert out.resolve()!=stock.resolve()
for f in stock.iterdir():
    if f.name=='llama.dll' or (f.suffix!='.dll' and f.name!='llama-server.exe' and not f.name.startswith('LICENSE')):continue
    if f.stem.endswith('-impl') and f.stem!='llama-server-impl':continue
    dst=out/f.name
    if not dst.exists():
        try:os.link(f,dst)
        except OSError:shutil.copy2(f,dst)
    elif not f.samefile(dst) and f.read_bytes()!=dst.read_bytes():raise RuntimeError(dst)
dst=out/'llama.dll'
if dst.exists() and (dst.is_symlink() or dst.stat().st_nlink!=1):raise RuntimeError(dst)
shutil.copy2(build/'llama-elastic.dll',dst)
print('ready',dst.name,hashlib.sha256(dst.read_bytes()).hexdigest())
