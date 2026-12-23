"""One subprocess per free GPU. Each task owns its optimizer and RNGs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from queue import Queue, Empty
import subprocess
import sys
import time
from check_data import ROOT, DEFAULT_OUT, SPECS, files
from components import ARMS

HERE = ROOT / "experiments_v2"


def free(gpu, shared_min_free_mib=0):
    cmd = ["nvidia-smi", "-i", gpu, "--format=csv,noheader,nounits"]
    if shared_min_free_mib:
        available = subprocess.check_output(cmd + ["--query-gpu=memory.free"], text=True)
        return int(available.strip()) >= shared_min_free_mib
    processes = subprocess.check_output(cmd + ["--query-compute-apps=pid"], text=True)
    if processes.strip():
        return False
    memory, util = map(
        int,
        subprocess.check_output(
            cmd + ["--query-gpu=memory.used,utilization.gpu"], text=True
        ).split(","),
    )
    return memory < 1024 and util < 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", nargs="+", default=["0", "1"])
    p.add_argument("--datasets", nargs="+", choices=SPECS, default=list(SPECS))
    p.add_argument("--experiments", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--shared-min-free-mib", type=int, default=0,
                   help="Opt in to shared GPUs with at least this much free memory")
    c = p.parse_args()
    if c.shared_min_free_mib < 0:
        p.error("shared memory threshold must be nonnegative")
    if len(set(c.gpus)) != len(c.gpus) or not all(g.isdecimal() for g in c.gpus):
        p.error("use distinct numeric GPU IDs")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(c.gpus) <= set(visible.split(",")):
        p.error("use physical GPU IDs within CUDA_VISIBLE_DEVICES")
    out = ROOT / c.out / ("smoke" if c.smoke else "")
    jobs = Queue()
    failures = []
    for name in dict.fromkeys(c.datasets):
        missing = [str(f) for f in files(name) if not f.is_file()]
        if missing:
            failures.extend(missing)
            print("MISSING", name, missing, flush=True)
            if not c.dry_run:
                continue
        for seed, arm in dict.fromkeys(product(c.seeds, c.experiments)):
            jobs.put((name, seed, arm))
    print("tasks", jobs.qsize(), flush=True)
    if c.dry_run:
        return

    def worker(gpu):
        while True:
            if jobs.empty():
                return
            if not free(gpu, c.shared_min_free_mib):
                print("waiting GPU", gpu, flush=True)
                time.sleep(60)
                continue
            try:
                name, seed, arm = jobs.get_nowait()
            except Empty:
                return
            folder = out / name / f"s{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "-u",
                str(HERE / "train.py"),
                "--dataset",
                name,
                "--experiment",
                arm,
                "--seed",
                str(seed),
                "--gpu",
                "0",
                "--out",
                str(out),
                "--epochs",
                str(3 if c.smoke else c.epochs),
            ]
            if c.smoke:
                command += [
                    "--delay",
                    "1",
                    "--delay-ins",
                    "1",
                ]
            print("GPU", gpu, name, seed, arm, flush=True)
            with (folder / "train.log").open("a") as log:
                rc = subprocess.call(
                    command,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu,
                        CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if rc:
                failures.append(str(folder))
                print("FAILED", folder, flush=True)

    with ThreadPoolExecutor(len(c.gpus)) as workers:
        list(workers.map(worker, c.gpus))
    if failures:
        raise SystemExit(str(failures))


if __name__ == "__main__":
    main()
