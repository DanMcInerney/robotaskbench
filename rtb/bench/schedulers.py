"""Transport-agnostic cloud & HPC scheduler manifest generators (`rtb/bench/schedulers.py`).

Generates ready-to-submit worker specifications for all 5 supported fleet schedulers, each invoking the
exact same `rtb join <url>` worker protocol:
- `kubernetes`: `batch/v1` `Job` YAML manifest (supports CPU/GPU limits, parallelism & image digest pin)
- `slurm`: `sbatch` shell script (`#SBATCH` array/parallel workers)
- `modal`: Modal Python `@app.function` worker module
- `skypilot`: SkyPilot multi-cloud YAML task spec
- `ssh`: SSH one-liner for lab workstations
"""

from __future__ import annotations

from typing import Literal

import yaml

SchedulerKind = Literal["kubernetes", "slurm", "modal", "skypilot", "ssh"]
SCHEDULERS: tuple[SchedulerKind, ...] = ("kubernetes", "slurm", "modal", "skypilot", "ssh")


def render_scheduler_manifest(
    scheduler: SchedulerKind,
    join_url: str,
    *,
    workers: int = 4,
    image: str = "ghcr.io/robotaskbench/rtb-world:latest",
    gpus: int = 0,
    cpus: int = 4,
    memory_gb: int = 16,
    job_name: str = "rtb-fleet-worker",
    ssh_host: str = "worker-host",
) -> str:
    """Return a ready-to-submit manifest/script string launching `workers` RTB workers against `join_url`."""
    if scheduler == "kubernetes":
        resources: dict = {"cpu": str(cpus), "memory": f"{memory_gb}Gi"}
        if gpus > 0:
            resources["nvidia.com/gpu"] = str(gpus)
        manifest = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": job_name},
            "spec": {
                "parallelism": int(workers),
                "completions": int(workers),
                "template": {
                    "spec": {
                        "restartPolicy": "OnFailure",
                        "containers": [
                            {
                                "name": "rtb-worker",
                                "image": image,
                                "command": ["rtb", "join", join_url],
                                "resources": {"requests": resources, "limits": resources},
                            }
                        ],
                    }
                },
            },
        }
        return yaml.safe_dump(manifest, sort_keys=False)

    if scheduler == "slurm":
        gpu_line = f"#SBATCH --gres=gpu:{gpus}\n" if gpus > 0 else ""
        return (
            "#!/usr/bin/env bash\n"
            f"#SBATCH --job-name={job_name}\n"
            f"#SBATCH --array=0-{max(0, workers - 1)}\n"
            f"#SBATCH --cpus-per-task={cpus}\n"
            f"#SBATCH --mem={memory_gb}G\n"
            f"{gpu_line}"
            "set -euo pipefail\n"
            f'rtb join "{join_url}" --name "${{SLURM_JOB_ID}}-${{SLURM_ARRAY_TASK_ID}}"\n'
        )

    if scheduler == "modal":
        gpu_arg = f', gpu="L4:{gpus}"' if gpus > 0 else ""
        return (
            "import subprocess\n"
            "import modal\n\n"
            f'app = modal.App("{job_name}")\n'
            f'image = modal.Image.from_registry("{image}")\n\n'
            f"@app.function(image=image, cpu={cpus}, memory={memory_gb * 1024}{gpu_arg})\n"
            "def run_worker(worker_idx: int) -> int:\n"
            f'    return subprocess.call(["rtb", "join", "{join_url}", "--name", f"modal-{{worker_idx}}"])\n\n'
            "@app.local_entrypoint()\n"
            "def main():\n"
            f"    list(run_worker.map(range({workers})))\n"
        )

    if scheduler == "skypilot":
        spec = {
            "name": job_name,
            "num_nodes": int(workers),
            "resources": {
                "cpus": f"{cpus}+",
                "memory": f"{memory_gb}+",
                **({"accelerators": f"L4:{gpus}"} if gpus > 0 else {}),
            },
            "run": f'rtb join "{join_url}" --name "sky-${{SKYPILOT_NODE_RANK:-0}}"',
        }
        return yaml.safe_dump(spec, sort_keys=False)

    if scheduler == "ssh":
        return f'ssh {ssh_host} "rtb join {join_url} --name {ssh_host}"\n'

    raise ValueError(f"unsupported scheduler {scheduler!r}; valid: {list(SCHEDULERS)}")
