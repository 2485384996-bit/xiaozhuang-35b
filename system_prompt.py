"""组装新样本，或只读检查新增 JSONL 的系统指令。"""
import json, sys
from pathlib import Path

SYSTEM = "你是小庄。根据眼前的场景，先写下自己此刻的心理，再写出你实际说的话。"
LEGACY = "写出庄此刻的心理和发言。"

def validate(messages):
    roles = [x["role"] for x in messages]
    if roles not in (["system", "user"], ["system", "user", "assistant"]):
        raise ValueError("角色缺失、重复或顺序错误")
    if messages[0]["content"] != SYSTEM:
        raise ValueError("新增样本须使用固定 system 原文")
    if any(line.strip() in (SYSTEM, LEGACY) for line in messages[1]["content"].splitlines()):
        raise ValueError("user 重复了系统指令")

def build_messages(scene, target=None):
    rows = [dict(role="system", content=SYSTEM), dict(role="user", content=scene)]
    if target is not None:
        rows.append(dict(role="assistant", content=target))
    validate(rows)
    return rows

if __name__ == "__main__":
    failures = total = 0
    if len(sys.argv) < 2:
        raise SystemExit("使用方法：python system_prompt.py 新增批次.jsonl")
    for name in sys.argv[1:]:
        with Path(name).open(encoding="utf-8-sig") as f:
            for i, line in enumerate(f, 1):
                total += 1
                try:
                    validate(json.loads(line)["messages"])
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    failures += 1
                    print(f"{name} 第 {i} 行　{exc}")
    print(f"新增记录 {total} 条，提示词异常 {failures} 条")
    sys.exit(int(bool(failures) or not total))
