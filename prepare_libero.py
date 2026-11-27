"""Fetch the pinned inputs and write the LIBERO paths for this checkout."""

import hashlib
from importlib.metadata import distribution
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


run = Path(__file__).resolve().parent / "runs" / "libero"
model = run / "model"
assets = run / "assets_stage"
benchmark = Path(distribution("hf-libero").locate_file("libero/libero")).resolve()
task = "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
bddl_files = benchmark / "bddl_files"
init_states = benchmark / "init_files"
if not (bddl_files / "libero_spatial" / f"{task}.bddl").is_file() or not (
    init_states / "libero_spatial"
).is_dir():
    raise SystemExit(f"Missing LIBERO-Spatial task files under {benchmark}")

snapshot_download(
    "HuggingFaceVLA/smolvla_libero",
    revision="6721902bc4d61e50a3bfdb11dfb4cb626f05d102",
    local_dir=model,
    allow_patterns=["config.json", "model.safetensors", "policy_*.json", "policy_*.safetensors"],
)
digest = hashlib.sha256()
with (model / "model.safetensors").open("rb") as handle:
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != "71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f":
    raise SystemExit("SmolVLA weights failed SHA-256 verification.")

snapshot_download(
    "HuggingFaceTB/SmolVLM2-500M-Instruct",
    revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
    local_dir=run / "vlm",
    allow_patterns=["*.json", "merges.txt"],
)
snapshot_download(
    "lerobot/libero-assets",
    repo_type="dataset",
    revision="0b3ea86be5fe169d0fd036ae63d1070ec09e90f6",
    local_dir=assets,
)

config_dir = run / "libero-config"
config_dir.mkdir(exist_ok=True)
paths = {
    "benchmark_root": benchmark,
    "bddl_files": bddl_files,
    "init_states": init_states,
    "datasets": run / "datasets",
    "assets": assets,
}
(config_dir / "config.yaml").write_text(
    yaml.safe_dump({key: str(path) for key, path in paths.items()}, sort_keys=False),
    encoding="utf-8",
)
print(f"LIBERO inputs ready in {run}")
