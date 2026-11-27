import csv
from pathlib import Path
import numpy as np

def read(stage):
    path = Path(f"libero_{stage}.csv")
    return list(csv.DictReader(path.open())) if path.exists() else []

for stage in ("fixed", "branch", "closed"):
    if stage == "closed":
        data = read("baseline") + read("closed_a") + read("closed_b")
        assert len(data) == 64
    else:
        data = read(stage)
        assert len(data) == (24 if stage == "fixed" else 72)
    print(stage, len(data))
    key = "variant" if stage == "closed" else "candidate"
    for arm in sorted({r[key] for r in data}):
        group = [r for r in data if r[key] == arm]
        print(arm, {s: (sum(int(r["success"]) for r in group if r["side"] == s),
                        sum(r["side"] == s for r in group)) for s in ("-1","1")},
              "lift",sum(int(r["lift"]) for r in group),
              "trigger",sum(int(r["triggered"]) for r in group),
              "switch",sum(int(r["changed"]) for r in group))
    if stage == "branch":
        print("template,side,z0,z1,z2,z3 (terminal successes out of 3)")
        keys = sorted({(int(r["template"]),int(r["side"])) for r in data})
        for i,s in keys:
            parts = [[int(r["success"]) for r in data if (int(r["template"]),int(r["side"]),int(r["candidate"])) == (i,s,z)]
                     for z in range(4)]
            print(i,s,[sum(p) if p else None for p in parts])
    if stage == "closed":
        by_arm = {arm: {(r["template"],r["side"]):int(r["success"]) for r in data if r["variant"] == arm}
                  for arm in {r["variant"] for r in data}}
        primary = by_arm["noisebank"]
        assert len(by_arm) == 4 and len(primary) == 16
        assert all(arm.keys() == primary.keys() for arm in by_arm.values())
        def per_layout(other):
            rows = [(layout,primary[layout]-outcome) for layout,outcome in by_arm[other].items()]
            grouped = [[delta for (template,_),delta in rows if template == group]
                       for group in sorted({layout[0] for layout,_ in rows})]
            array = np.array([np.mean(group) for group in grouped])
            rng = np.random.default_rng(34)
            samples = rng.choice(array,(50000,len(array))).mean(1)
            print("pair gain",other,len(rows),float(array.mean()),np.quantile(samples,[.025,.975]).tolist(),
                  "wins",sum(delta>0 for _,delta in rows),"losses",sum(delta<0 for _,delta in rows))
        for other in by_arm.keys()-{"noisebank"}:
            per_layout(other)
        for r in data:
            if r["variant"] in ("noisebank", "swapped") and r["changed"]=="1":
                print(r["variant"], r["template"],r["side"], r["observed_side"],r["selected"],r["success"])
