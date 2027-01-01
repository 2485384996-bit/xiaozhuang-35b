"""Check the numeric training traces. Step metrics describe training minibatches."""
import csv
import math
import statistics
from pathlib import Path

with Path(__file__).with_name("training.csv").open(encoding="utf8", newline="") as f:
    log = list(csv.DictReader(f))
steps = {132: 247, 148: 223, 170: 313, 184: 318, 187: 109, 224: 79}
if len(log) != sum(steps.values()):
    raise ValueError("unexpected log length")
print("round steps peak_lr max_GiB cumulative_s mean_loss_first10 mean_loss_last10")
for version, n in steps.items():
    rows = [{k: float(v) for k, v in r.items()} for r in log if int(r["round"]) == version]
    if [r["step"] for r in rows] != list(range(1, n+1)):
        raise ValueError(f"missing steps in {version}")
    for r in rows:
        if not all(math.isfinite(x) for x in r.values()) or not 0 <= r["train_win"] <= 1:
            raise ValueError(f"invalid values in {version}")
    losses = [r["loss"] for r in rows]
    print(version, n, max(r["lr"] for r in rows), round(max(r["peak_GiB"] for r in rows), 3),
          round(rows[-1]["seconds"], 2), round(statistics.mean(losses[:10]), 5),
          round(statistics.mean(losses[-10:]), 5))

with Path(__file__).with_name("sampling.csv").open(encoding="utf8", newline="") as f:
    compared = list(csv.DictReader(f))
print("subset 224 minus 187: exceptions, characters, question mark (percentage points)")
for tag in ("matched", "in_224", "outside_224", "no_exact_training_match"):
    a, b = [r for r in compared if r["panel"] == tag]
    if (a["version"], b["version"]) != ("187", "224") or a["prompts"] != b["prompts"]:
        raise ValueError(tag)
    if any(int(r["answers"]) != 5 * int(r["prompts"]) for r in (a, b)):
        raise ValueError(tag)
    print(tag, *(round(float(b[k]) - float(a[k]), 2)
                 for k in ("exceptions", "avg_chars", "pct_question")))
