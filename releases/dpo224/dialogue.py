"""Load one DPO224 PEFT adapter on the text-only Qwen3.5 model."""
import argparse
import hashlib
import json
from pathlib import Path
import re

BASE = "Qwen/Qwen3.5-35B-A3B-Base"
REV = "0f0813072d2358973511097385626f21fcb6d422"
HERE = Path(__file__).resolve().parent
PROMPT = json.loads((HERE / "prompt.json").read_bytes())
CASES = json.loads((HERE / "examples.json").read_bytes())


def check(adapter):
    for line in (HERE / "WEIGHTS.sha256").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ")
        if "/" in name:
            continue
        h = hashlib.sha256()
        with (adapter / name).open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"check the release copy of {name}")


def prepare(record, tok):
    text = PROMPT["user"].format(**record["scene"])
    body = tok.encode(text, add_special_tokens=False)
    ids = PROMPT["prefix_ids"] + body + PROMPT["suffix_ids"]
    sha = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if len(ids) != record["input_tokens"] or sha != record["input_sha256"]:
        raise ValueError("prompt tokenization mismatch")
    return ids


def speech(text):
    if len(re.findall(r"^(?:心理|发言)[ ：:]*$", text.strip(), re.M)) != 2:
        raise ValueError("expected exactly two headings")
    match = re.fullmatch(r"心理[ ：:]*\n(.+?)\n发言[ ：:]*\n(.+)", text.strip(), re.S)
    if not match or not all(x.strip() for x in match.groups()) or "<|" in text:
        raise ValueError("incomplete reply")
    return match[2].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter", type=Path, nargs="?", default=HERE)
    ap.add_argument("--base", type=Path, help="local base model directory")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--case", type=int, default=1, choices=range(1, len(CASES) + 1))
    args = ap.parse_args()
    check(args.adapter)
    print("DPO224 config and weights verified")
    if args.check_only:
        return
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM
    base, kw = (str(args.base), {}) if args.base else (BASE, {"revision": REV})
    tok = AutoTokenizer.from_pretrained(base, **kw)
    ids = prepare(CASES[args.case - 1], tok)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map="auto", **kw)
    model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
    x = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                do_sample=False, max_new_tokens=256,
                                eos_token_id=PROMPT["end"], pad_token_id=PROMPT["end"][0])
    result = output[0, len(ids):].tolist()
    if not result or result[-1] not in PROMPT["end"]:
        raise ValueError("no end token")
    print(speech(tok.decode(result[:-1], skip_special_tokens=False)))


if __name__ == "__main__":
    main()
