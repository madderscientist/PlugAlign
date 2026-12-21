"""Expand a configured AMLT production template without touching target/storage settings."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_DIR = REPO_ROOT / "synth"

p = argparse.ArgumentParser()
p.add_argument("--start", type=int, default=0)
p.add_argument("--jobs", type=int, default=1)
p.add_argument("--groups", type=int, default=1)
p.add_argument("--views-per-scene", type=int, default=15)
p.add_argument("--workers", type=int, default=0)
p.add_argument("--out", default="/mnt/exp/dataset_insert_direction")
p.add_argument("--template", type=Path, default=None, help="Template YAML (default: configs/local/synth_template.yaml if present else configs/synth_template.example.yaml)")
p.add_argument("--out-yaml", type=Path, default=None, help="Output YAML path (default: configs/local/{smoke,batch}.yaml)")
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if min(a.jobs, a.groups, a.views_per_scene) < 1 or a.start < 0 or a.start + a.jobs * a.groups > 1000:
    p.error("use positive counts and group IDs 0..999")

local_tpl = REPO_ROOT / "configs/local/synth_template.yaml"
tpl_path = a.template or (local_tpl if local_tpl.is_file() else REPO_ROOT / "configs/synth_template.example.yaml")
config = yaml.safe_load(tpl_path.read_text())
template, = config["jobs"]
config["jobs"] = []
for i in range(1 if a.smoke else a.jobs):
    first = a.start + i * a.groups
    job = deepcopy(template)
    job["name"] = "insert-smoke" if a.smoke else f"insert-g{first:03}"
    if a.smoke:
        flags = '--smoke --out "$$OUTPUT_DIR"'
    else:
        extra = f" --workers {a.workers}" if a.workers > 0 else ""
        flags = f'--groups {a.groups} --views-per-scene {a.views_per_scene}{extra} --out "$$OUTPUT_DIR"'
    job["command"] = (
        "set -euo pipefail\n"
        f"OUTPUT_DIR={a.out}\n"
        'mkdir -p "$$OUTPUT_DIR"\n'
        '[[ -w "$$OUTPUT_DIR" ]]\n'
        "export OUTPUT_DIR\n"
        f"bash amlt/run.sh {first} {flags}"
    )
    config["jobs"].append(job)

dest = (a.out_yaml or (REPO_ROOT / "configs/local" / ("smoke.yaml" if a.smoke else "batch.yaml"))).resolve()
dest.parent.mkdir(parents=True, exist_ok=True)
rel_synth = os.path.relpath(SYNTH_DIR, dest.parent)
if not (dest.parent / rel_synth).is_dir():
    raise RuntimeError(f"Resolved synth directory does not exist: {dest.parent / rel_synth}")
config.setdefault("code", {})["local_dir"] = f"$CONFIG_DIR/{Path(rel_synth).as_posix()}"

dest.write_text(yaml.safe_dump(config, sort_keys=False))
print(dest, len(config["jobs"]), "jobs,", 5 if a.smoke else a.jobs * a.groups * 3300, "frames")
