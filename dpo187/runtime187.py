import os, torch
from transformers import Qwen3_5MoeForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
from data import MODEL, REV
TARGETS=['q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','out_proj']
GiB=1024**3

def source(a):
    return {'revision':REV} if a.model==MODEL else {'local_files_only':True}

def gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('需要支持 BF16 的 NVIDIA GPU。无 GPU 时请使用 audit。')
    if int(os.getenv('WORLD_SIZE','1'))!=1:raise SystemExit('请使用 python 单进程启动。')
    free,total=torch.cuda.mem_get_info()
    print('GPU',torch.cuda.get_device_name(),f'free {free/GiB:.1f}/{total/GiB:.1f} GiB',flush=True)
    if free<74*GiB:
        raise SystemExit('本配置为 96 GB 单卡准备。可用显存低于 74 GiB，已在下载权重前停止。')

def load(a):
    model,info=Qwen3_5MoeForCausalLM.from_pretrained(a.model,**source(a),dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',experts_implementation=a.experts,
        output_loading_info=True,use_safetensors=True)
    if any(info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs']):
        raise RuntimeError(str(info)[:1000])
    if any(not k.startswith(('mtp.','model.visual.','visual.')) for k in info.get('unexpected_keys',())):
        raise RuntimeError('Unexpected non-visual weights. Verify the base snapshot.')
    if any(not p.is_cuda for p in model.parameters()):raise RuntimeError('Unexpected offload')
    model.config.use_cache=False
    return model

def attach(base,a):
    if a.resume:
        m=PeftModel.from_pretrained(base,str(a.resume),is_trainable=True)
    else:
        cfg=LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=0.,bias='none',
                       task_type='CAUSAL_LM',target_modules=TARGETS)
        m=get_peft_model(base,cfg)
    base_model=m.get_base_model()
    if hasattr(base_model,'activation_checkpointing_enable'):
        base_model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant':False})
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trainable=[(k,p) for k,p in m.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in k for k,p in trainable):
        raise RuntimeError('Adapter-only training expected')
    for key in TARGETS:
        if not any('.'+key+'.lora_A.' in k for k,p in trainable):raise RuntimeError('Missing adapter '+key)
    for _,p in trainable:
        if p.dtype!=torch.float32:p.data=p.data.float()
    m.print_trainable_parameters()
    return m,[p for k,p in trainable]

