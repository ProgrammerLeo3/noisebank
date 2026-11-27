"""Train a conditional flow on clean tabletop paths, then evaluate frozen steering."""
import csv
import json
from pathlib import Path
import numpy as np

rng = np.random.default_rng(20261127)
waypoints = np.linspace(0, 1, 6)
scale = .13

def network(inputs):
    h = np.tanh(inputs @ first + bias)
    return h @ last + out, h

first = rng.normal(0, .28, (7, 64))
bias = np.zeros(64)
last = rng.normal(0, .05, (64, 4))
out = np.zeros(4)
parameters = [first, bias, last, out]
mu = [np.zeros_like(p) for p in parameters]
nu = [np.zeros_like(p) for p in parameters]
for step in range(1, 2501):
    size = 192
    target = rng.uniform(-.16, .16, (size, 1))
    time = rng.uniform(0, 1, (size, 1))
    source = rng.normal(size=(size, 4))
    side = rng.choice([-1, 1], (size, 1))
    amplitude = rng.uniform(.085, .155, (size, 1))
    clean = (target * waypoints[1:-1] + side * amplitude * np.sin(np.pi * waypoints[1:-1])) / scale
    clean += rng.normal(0, .025, clean.shape)
    inputs = np.column_stack(((1-time)*source + time*clean, target/scale, time, np.sin(np.pi*time)))
    prediction, hidden = network(inputs)
    error = 2 * (prediction - clean + source) / prediction.size
    delta = (error @ last.T) * (1-hidden**2)
    gradients = [inputs.T@delta, delta.sum(0), hidden.T@error, error.sum(0)]
    for p, m, v, g in zip(parameters, mu, nu, gradients):
        m[:] = .9*m + .1*g
        v[:] = .999*v + .001*g*g
        p -= .003 * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8)
    if step in (1, 500, 2500):
        print("training", step, float(np.mean((prediction-clean+source)**2)), flush=True)

def roll(layout, latent):
    target, box_x, box_y = layout.T
    states = latent.copy()
    for t in np.arange(32)/32:
        inputs = np.column_stack((states, target/scale, np.full(len(states), t), np.full(len(states), np.sin(np.pi*t))))
        states += network(inputs)[0]/32
    path = np.stack((np.broadcast_to(waypoints, (len(states), 6)),
                     np.column_stack((np.zeros(len(states)), scale*states, target))), axis=-1)
    start, step = path[:, :-1], np.diff(path, axis=1)
    offset = np.column_stack((box_x, box_y))[:, None] - start
    along = np.clip((offset*step).sum(-1)/(step**2).sum(-1), 0, 1)
    distance = np.linalg.norm(offset - along[..., None]*step, axis=-1).min(axis=-1)
    return distance >= .086, distance

def layouts(count, gaps):
    goal = rng.uniform(-.12, .12, count)
    x = rng.uniform(.40, .64, count)
    clearance = rng.uniform(*gaps, count)
    y = goal*x
    pair = np.stack((np.column_stack((goal, x, y-clearance)),
                     np.column_stack((goal, x, y+clearance))), axis=1)
    return pair.reshape(-1, 3)

def feature(layout):
    goal, x, y = layout.T
    return np.column_stack((goal/.24, (x-.4)/.24, (y-goal*x)/.13))

def cross(layout, tickets):
    return np.column_stack([roll(layout, np.broadcast_to(z, (len(layout), 4)))[0] for z in tickets])

dev = layouts(16, (.045, .100))
test = layouts(200, (.06, .085))
ood = layouts(200, (.025, .045))
rows = []
for pool in range(5):
    tickets = rng.normal(size=(12, 4))
    costs = cross(dev, tickets)
    ticket = int(costs.mean(0).argmax())
    for split, scenes in [("held_out", test), ("tighter_gap", ood)]:
        measured = cross(scenes, tickets)
        diff = feature(scenes)[:, None] - feature(dev)[None]
        neighbors = (diff**2).sum(-1).argsort(axis=1)[:, :5]
        scores = costs[neighbors].mean(1)
        best = scores.argmax(axis=1)
        prefer = scores.max(axis=1) > scores[:, ticket]
        noisebank = np.where(prefer, best, ticket)
        # Preserve candidate counts exactly while removing scene-to-candidate matching.
        shuffled = rng.permutation(noisebank)
        fresh, _ = roll(scenes, rng.normal(size=(len(scenes), 4)))
        selected = measured[np.arange(len(scenes)), noisebank]
        assert measured.shape == (len(scenes), 12)
        for i, (goal, x, y) in enumerate(scenes):
            rows.append(dict(pool=pool, split=split, pair=i//2, side=i%2,
                             goal=goal, obstacle_x=x, obstacle_y=y, gaussian=int(fresh[i]),
                             fixed=int(measured[i,ticket]), shuffle=int(measured[i,shuffled[i]]),
                             noisebank=int(selected[i]), oracle_any=int(measured[i].any()),
                             ticket=ticket, selected=int(noisebank[i])))
with Path("planar_results.csv").open("w", newline="") as handle:
    output = csv.DictWriter(handle, fieldnames=list(rows[0]))
    output.writeheader()
    output.writerows(rows)
np.savez("planar_checkpoint.npz", first=first, bias=bias, last=last, out=out)
for split in ("held_out", "tighter_gap"):
    split_rows = [r for r in rows if r["split"] == split]
    print(json.dumps({k: sum(r[k] for r in split_rows)/len(split_rows)
                      for k in ("gaussian","fixed","shuffle","noisebank","oracle_any")}), split, flush=True)
