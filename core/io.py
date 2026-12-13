"""
core/io.py
----------------
Unified run-directory manager, reproducible logger, JSON manifest with
SHA-256 checksums, and archive lookup under outputs/runs/.
"""

import os
import sys
import json
import time
import glob
import hashlib
import platform
import subprocess
import numpy as np
import scipy


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
RUNS_DIR = os.path.join(OUT_DIR, "runs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else str(val)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class CoreLogger:
    """Self-contained run manager saving data.npz, run.log, and manifest.json in one folder."""
    """AdIs: Adaptive Ising"""

    def __init__(self, exp_id, tag="001"):
        os.makedirs(RUNS_DIR, exist_ok=True)
        os.makedirs(FIG_DIR, exist_ok=True)
        os.makedirs(TAB_DIR, exist_ok=True)

        ts = time.strftime("%Y%m%d_%H%M%S")
        base_id = f"AdIs_{exp_id}_{ts}_{tag}"
        run_dir = os.path.join(RUNS_DIR, base_id)
        ctr = 1
        while os.path.exists(run_dir):
            ctr += 1
            base_id = f"AdIs_{exp_id}_{ts}_{ctr:02d}_{tag}"
            run_dir = os.path.join(RUNS_DIR, base_id)

        self.run_id = base_id
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)

        self.log_path = os.path.join(self.run_dir, "run.log")
        self.man_path = os.path.join(self.run_dir, "manifest.json")
        self._t0 = time.perf_counter()
        self._closed = False
        self._fp = open(self.log_path, "w", encoding="utf-8")

        self._meta = {
            "run_id": self.run_id,
            "exp_id": str(exp_id),
            "tag": str(tag),
            "timestamp": ts,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "libc_ver": "-".join(platform.libc_ver()),
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "git_commit": self._git_hash(),
            "elapsed_sec": None,
            "params": {},
            "artifacts": {},
        }
        self.log(
            f"# {self.run_id} | Python {self._meta['python']} "
            f"| NumPy {self._meta['numpy']} | SciPy {self._meta['scipy']}"
        )

    @staticmethod
    def _git_hash():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT_DIR,
                stderr=subprocess.DEVNULL,
            ).decode().strip()
        except Exception:
            return "not_a_git_repo"

    def log(self, msg=""):
        s = str(msg)
        print(s)
        if not self._fp.closed:
            self._fp.write(s + "\n")
            self._fp.flush()

    def save_npz(self, name="data", **arrays):
        fname = name if name.endswith(".npz") else f"{name}.npz"
        path = os.path.join(self.run_dir, fname)
        np.savez(path, **arrays)
        self._meta["artifacts"][fname] = _sha256_file(path)
        return path

    def set_params(self, **params):
        self._meta["params"].update(_json_safe(params))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._meta["elapsed_sec"] = round(time.perf_counter() - self._t0, 4)
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        if os.path.exists(self.log_path):
            self._meta["artifacts"]["run.log"] = _sha256_file(self.log_path)
        with open(self.man_path, "w", encoding="utf-8") as mf:
            json.dump(self._meta, mf, indent=2)
        print(f"[MANIFEST] {self.man_path}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            import traceback
            self.log(f"*** ERROR: {exc_val}\n{traceback.format_exc()}")
        self.close()
        return False


def find_latest_run(exp_id, mode="latest", data_name="data.npz"):
    """Locate the latest run folder under outputs/runs/ containing data_name."""
    suffix = "*" if mode == "latest" else mode
    pattern = os.path.join(RUNS_DIR, f"AdIs_{exp_id}_*_{suffix}", data_name)
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Missing run archive matching '{pattern}'. Run experiments first."
        )
    data_path = matches[-1]
    run_dir = os.path.dirname(data_path)
    run_id = os.path.basename(run_dir)
    log_path = os.path.join(run_dir, "run.log")
    man_path = os.path.join(run_dir, "manifest.json")
    return data_path, log_path, man_path, run_id
