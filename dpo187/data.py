MODEL='Qwen/Qwen3.5-35B-A3B-Base'
REV='0f0813072d2358973511097385626f21fcb6d422'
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

