import csv
import json
from pathlib import Path
import numpy as np

raw = list(csv.DictReader(Path("planar_results.csv").open()))
rng = np.random.default_rng(31)
for split in ("held_out", "tighter_gap"):
    rows = [r for r in raw if r["split"] == split]
    assert len(rows) == 2000 and len({(r["pool"],r["pair"],r["side"]) for r in rows}) == 2000
    print(split)
    print({key:sum(int(r[key]) for r in rows)
           for key in ("gaussian","fixed","shuffle","noisebank","oracle_any")})
    print("per-pool", [{m: sum(int(r[m]) for r in rows if r["pool"] == str(i))/400
                   for m in ("gaussian","fixed","shuffle","noisebank")} for i in range(5)])
    for other in ("fixed", "shuffle"):
        diff = np.array([int(r["noisebank"])-int(r[other]) for r in rows]).reshape(5,200,2).mean(2)
        samples = []
        for _ in range(4000):
            samples.append(float(diff[rng.integers(0,5,5)[:,None],rng.integers(0,200,200)[None,:]].mean()))
        print("gain over",other, float(diff.mean()), np.quantile(samples,[.025,.975]).tolist())
    print("fallback fraction",sum(r["ticket"]==r["selected"] for r in rows)/len(rows))
