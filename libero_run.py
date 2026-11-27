"""Single-task LIBERO engineering and steering pilot with explicit noise intervention."""
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch
from libero.libero import benchmark
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.libero import LiberoEnv
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.env_processor import LiberoProcessorStep
from PIL import Image

torch.set_num_threads(2)
torch.set_float32_matmul_precision("high")
assert torch.cuda.is_available()
print(torch.__version__, torch.cuda.get_device_name(), flush=True)
root = Path.cwd()
cfg = PreTrainedConfig.from_pretrained(str(root/"model"))
cfg.vlm_model_name = str(root/"vlm")
cfg.load_vlm_weights = False
policy = SmolVLAPolicy.from_pretrained(root/"model", config=cfg, strict=True).eval()
pre, post = make_pre_post_processors(
    cfg, str(root/"model"),
    preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(root/"vlm")}},
)
process_env = LiberoProcessorStep()
suite = benchmark.get_benchmark_dict()["libero_spatial"]()
name = "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
task = next(i for i in range(suite.n_tasks) if suite.get_task(i).name == name)
env = LiberoEnv(suite, task, "libero_spatial", obs_type="pixels_agent_pos")
raw_env = env._env
bowl = "akita_black_bowl_1_main"
box = "cookies_1_main"
if bowl not in raw_env.sim.model.body_names or box not in raw_env.sim.model.body_names:
    print(list(raw_env.sim.model.body_names))
    raise RuntimeError("Expected LIBERO task bodies")
box_joint = raw_env.sim.model.joint_names[raw_env.sim.model.body_jntadr[raw_env.sim.model.body_name2id(box)]]
shape = (1, cfg.chunk_size, cfg.max_action_dim)
tickets = [torch.randn(shape, generator=torch.Generator().manual_seed(1020+i)).cuda() for i in range(4)]
np.save("libero_ticket_tensors.npy", torch.stack(tickets).cpu().numpy())
chunk = int(os.environ.get("EXECUTE_STEPS", "5"))
limit = int(os.environ.get("ROLLOUT_STEPS", str(env._max_episode_steps)))
print("task", task, name, "shape", shape, "action steps", chunk, "limit", limit, flush=True)

def get_pos(body):
    return raw_env.sim.data.get_body_xpos(body).copy()

def reset(template, side):
    np.random.seed(70+template)
    env._init_state_id = template
    obs, _ = env.reset(seed=70+template)
    if side == 0:
        return obs
    center = get_pos(bowl)
    pose = raw_env.sim.data.get_joint_qpos(box_joint).copy()
    distance = .14 if template < 6 else .155
    pose[:2] = center[:2] + np.array([0., side*distance])
    raw_env.sim.data.set_joint_qpos(box_joint, pose)
    raw_env.sim.data.set_joint_qvel(box_joint, np.zeros(6))
    raw_env.sim.forward()
    for _ in range(5):
        raw, _, _, _ = raw_env.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
    assert np.linalg.norm(get_pos(bowl) - center) < .003, "obstacle shifted the target during reset"
    assert np.linalg.norm(get_pos(box) - pose[:3]) < .023, (template, side, pose[:3], get_pos(box))
    return env._format_raw_obs(raw)

@torch.inference_mode()
def predict(obs, noise):
    state = {key: {field: value[None] if value is not None else value for field, value in fields.items()}
             for key, fields in obs["robot_state"].items()}
    values = preprocess_observation({**obs, "robot_state": state})
    values = process_env._process_observation(values)
    values["task"] = [env.task_description]
    result = policy.predict_action_chunk(pre(values), noise=noise)
    action = post(result[0, :chunk]).detach().cpu().numpy()
    assert action.shape == (chunk, 7) and np.isfinite(action).all()
    return action

def eligible(obs, bowl_start, step):
    eef = obs["robot_state"]["eef"]["pos"]
    displacement = eef - bowl_start
    return (step >= 2 and np.linalg.norm(displacement[:2]) < .12
            and .035 < displacement[2] < .18 and get_pos(bowl)[2] < bowl_start[2]+.01
            and float(np.ptp(obs["robot_state"]["gripper"]["qpos"])) > .035)

def image_feature(obs):
    return np.asarray(Image.fromarray(obs["pixels"]["image"]).resize((32, 32)), dtype=np.float32) / 255

def run(template, side, rng_id, first=None, second=None, stored_prefix=None, prefix_only=False):
    obs = reset(template, side)
    bowl_start = get_pos(bowl)
    generator = torch.Generator().manual_seed(rng_id)
    policy.reset()
    executed = []
    trigger = False
    replaced = False
    selected = -1
    observed_side = 0
    lifted = False
    lift_steps = 0
    finish = False
    steps = 0
    call_count = 0
    total_time = 0.
    if stored_prefix is not None:
        prefix, expected, _ = stored_prefix
        for action in prefix:
            raw, _, _, _ = raw_env.step(action)
        obs = env._format_raw_obs(raw) if prefix else obs
        steps = len(prefix)
        assert np.max(np.abs(raw_env.sim.get_state().flatten() - expected)) < 1e-5, "prefix replay drift"
    while steps < limit:
        if not trigger and eligible(obs, bowl_start, steps):
            trigger = True
            if prefix_only:
                return executed, raw_env.sim.get_state().flatten().copy(), image_feature(obs)
        if first is None:
            noise = torch.randn(shape, generator=generator).cuda()
        else:
            noise = tickets[first]
        if trigger and not replaced and second is not None:
            if callable(second):
                selected, observed_side = second(obs)
            else:
                selected = second
            noise = tickets[selected]
            replaced = True
        started = time.monotonic()
        proposal = predict(obs, noise)
        total_time += time.monotonic() - started
        call_count += 1
        for action in proposal:
            raw, _, _, _ = raw_env.step(action)
            obs = env._format_raw_obs(raw)
            steps += 1
            if prefix_only:
                executed.append(action.copy())
            lift_steps = lift_steps+1 if get_pos(bowl)[2] > bowl_start[2] + .035 else 0
            lifted = lifted or lift_steps >= 5
            finish = raw_env.check_success()
            if finish or steps >= limit:
                break
        if finish:
            break
    if prefix_only:
        return None
    return dict(lift=int(lifted), success=int(finish), steps=steps, triggered=int(trigger),
                changed=int(replaced), selected=selected, observed_side=observed_side, calls=call_count, policy_seconds=round(total_time, 4))

stage = os.environ.get("STAGE", "smoke")
if stage == "geometry":
    for template in range(14):
        for side in (-1,1):
            try:
                obs = reset(template,side)
            except AssertionError as error:
                print("rejected geometry", template, side, error, flush=True)
                continue
            print("geometry", template, side, get_pos(bowl), get_pos(box), flush=True)
            if template in (0,6):
                Image.fromarray(np.ascontiguousarray(obs["pixels"]["image"][::-1,::-1])).save(f"layout_{template}_{side}.png")
    env.close()
    raise SystemExit(0)

if stage == "smoke":
    for side in (0,-1,1):
        obs = reset(0,side)
        Image.fromarray(np.ascontiguousarray(obs["pixels"]["image"][::-1,::-1])).save(f"layout{side}.png")
        a = predict(obs,tickets[0])
        b = predict(obs,tickets[0])
        assert np.max(np.abs(a-b)) <= 1e-5
        raw, _, _, _ = raw_env.step(a[0])
        print("layout",side, "bowl",get_pos(bowl), "box",get_pos(box), "action",a[0].tolist(), flush=True)
    print("SMOKE_OK", flush=True)
    for template in range(2):
        for side in (0,-1,1):
            print("default", template, side, run(template,side,1700+template), flush=True)
    env.close()
    raise SystemExit(0)

path = Path(os.environ.get("RESULT_PATH", f"libero_{stage}.csv"))
def write(row):
    exists = path.exists()
    with path.open("a",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)

if stage == "branch":
    for template in range(int(os.environ.get("DEV_TEMPLATES", "3"))):
        for side in (-1,1):
            prefix = run(template,side,1700+template,prefix_only=True)
            if prefix is None:
                write(dict(template=template,side=side,candidate=-1,continuation=-1,lift=0,
                           success=0,steps=0,triggered=0,changed=0,selected=-1,observed_side=0,calls=0,policy_seconds=0))
                continue
            np.save(f"libero_reference_{template}_{side}.npy", prefix[2])
            for candidate in range(4):
                for n in range(3):
                    details = run(template,side,2200+3*template+n,second=candidate,stored_prefix=prefix)
                    assert details["changed"], "intervention did not fire"
                    write(dict(template=template,side=side,candidate=candidate,continuation=n,**details))
elif stage == "fixed":
    for template in range(3):
        for side in (-1,1):
            for candidate in range(4):
                write(dict(template=template,side=side,candidate=candidate,
                           **run(template,side,1700+template,first=candidate)))
elif stage in ("closed", "baseline"):
    from collections import Counter
    with Path("libero_fixed.csv").open() as handle:
        fixed = list(csv.DictReader(handle))
    scores = Counter()
    for row in fixed:
        scores[int(row["candidate"])] += int(row["success"])
    best = max(range(4),key=lambda i:(scores[i],-i))
    assert len(fixed) == 24
    if stage == "baseline":
        for template in map(int, os.environ["TEST_IDS"].split(",")):
            for side in (-1,1):
                for variant, first in (("gaussian",None),("golden_ticket",best)):
                    write(dict(template=template,side=side,variant=variant,first=first,
                               **run(template,side,2700+template,first)))
        env.close()
        raise SystemExit(0)
    with Path("libero_branch.csv").open() as handle:
        bank = list(csv.DictReader(handle))
    assert len(bank) == 72, "incomplete branch results"
    choices = {}
    for side in (-1,1):
        same = [r for r in bank if int(r["side"])==side and int(r["candidate"])>=0]
        local = Counter()
        for row in same:
            local[int(row["candidate"])] += int(row["success"])
        choices[side] = max(range(4),key=lambda i:(local[i],i==best,-i))
    reference = {side: [np.load(path) for path in root.glob(f"libero_reference_*_{side}.npy")]
                 for side in (-1,1)}
    assert all(reference.values()), "missing image references"
    left = np.mean(reference[-1],axis=0)
    right = np.mean(reference[1],axis=0)
    # Use reference differences to focus matching on pixels that change between sides.
    weight = np.abs(left-right).mean(-1,keepdims=True)
    def retrieve(obs, swap=False):
        feature = image_feature(obs)
        observed = min((-1,1), key=lambda side: np.mean(weight*(feature-(left if side == -1 else right))**2))
        return choices[-observed if swap else observed], observed
    print("fixed",best,"side lookup",choices,flush=True)
    for template in map(int, os.environ["TEST_IDS"].split(",")):
        for side in (-1,1):
            for variant, first, second in (
                ("noisebank",best,retrieve),("swapped",best,lambda obs: retrieve(obs, swap=True)),
            ):
                write(dict(template=template,side=side,variant=variant,first=first,
                           **run(template,side,2700+template,first,second)))
else:
    raise ValueError(stage)
env.close()
