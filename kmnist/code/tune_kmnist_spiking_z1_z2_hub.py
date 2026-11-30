#!/usr/bin/env python3
"""Ray Tune + HyperOpt search for 10 independent per-layer hub neuron parameters
in kmnist_solver_spiking_z1_z2.py (C2 + C3 -> lif_out, hid1=5000, hid2=1000).

Search space (10 hub neuron parameters: 5 for layer 1, 5 for layer 2):
  Layer 1 (hid1=5000): tau_m_hab1, v_thr_hab1, tau_hub1, hub_power1, hub_w_init1
  Layer 2 (hid2=1000): tau_m_hab2, v_thr_hab2, tau_hub2, hub_power2, hub_w_init2

All non-hub neuron parameters and network sizes remain strictly fixed at the
values from mnist_solver_spiking_z1_z2.py / kmnist_solver_spiking_z1_z2.py:
  T=50, dt=3.0, tau_m=100.0, v_thr=0.055, tau_tr=13.0, R_m=1.0, inh_R=0.01,
  goodness_thr=10.0, eta=0.002, weight_bound=1.0, seed=1234, hid1=5000, hid2=1000,
  spiking output connected to BOTH hidden layers (z1 @ C2 + z2 @ C3).

One trial = 1 training epoch on KMNIST, then test accuracy.
Objective: minimize 1 - accuracy.

Run (A100, 1000 samples, TF32):
    python3 -u tune_kmnist_spiking_z1_z2_hub.py --samples 1000 --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import kmnist_solver_spiking_z1_z2 as solver  # noqa: E402

import ray  # noqa: E402
from hyperopt import hp  # noqa: E402
from ray import tune  # noqa: E402
from ray.tune.search.hyperopt import HyperOptSearch  # noqa: E402

HUB_KEYS = solver.HUB_KEYS_10

# Baseline hub neuron parameters from mnist_solver_spiking_z1_z2.py (identical on both layers)
BASELINE = {
    "tau_m_hab1": 4.87563,
    "v_thr_hab1": 0.249441,
    "tau_hub1": 4.39997,
    "hub_power1": 1.20313,
    "hub_w_init1": 0.0503053,
    "tau_m_hab2": 4.87563,
    "v_thr_hab2": 0.249441,
    "tau_hub2": 4.39997,
    "hub_power2": 1.20313,
    "hub_w_init2": 0.0503053,
}

# Prior 1-epoch MNIST optimum (Trial 440 from 5-param search) as a second anchor
PRIOR_MNIST_T440 = {
    "tau_m_hab1": 7.254096236354176,
    "v_thr_hab1": 0.2925372944910688,
    "tau_hub1": 2.600392098647199,
    "hub_power1": 1.7025608243682144,
    "hub_w_init1": 0.02389830425680141,
    "tau_m_hab2": 7.254096236354176,
    "v_thr_hab2": 0.2925372944910688,
    "tau_hub2": 2.600392098647199,
    "hub_power2": 1.7025608243682144,
    "hub_w_init2": 0.02389830425680141,
}

INITIAL_POINTS_TO_EVALUATE = [
    BASELINE,
    PRIOR_MNIST_T440,
]

# Bounds for normalized distance calculation when picking distinct top-K configs
PARAM_BOUNDS = {
    "tau_m_hab1": (2.0, 14.0, False),
    "v_thr_hab1": (0.05, 1.0, True),
    "tau_hub1": (1.2, 12.0, False),
    "hub_power1": (0.6, 2.5, False),
    "hub_w_init1": (0.002, 0.25, True),
    "tau_m_hab2": (2.0, 14.0, False),
    "v_thr_hab2": (0.05, 1.0, True),
    "tau_hub2": (1.2, 12.0, False),
    "hub_power2": (0.6, 2.5, False),
    "hub_w_init2": (0.002, 0.25, True),
}

SEARCH_SPACE = {
    "tau_m_hab1": hp.uniform("tau_m_hab1", 2.0, 14.0),
    "v_thr_hab1": hp.loguniform("v_thr_hab1", math.log(0.05), math.log(1.0)),
    "tau_hub1": hp.uniform("tau_hub1", 1.2, 12.0),
    "hub_power1": hp.uniform("hub_power1", 0.6, 2.5),
    "hub_w_init1": hp.loguniform("hub_w_init1", math.log(0.002), math.log(0.25)),
    "tau_m_hab2": hp.uniform("tau_m_hab2", 2.0, 14.0),
    "v_thr_hab2": hp.loguniform("v_thr_hab2", math.log(0.05), math.log(1.0)),
    "tau_hub2": hp.uniform("tau_hub2", 1.2, 12.0),
    "hub_power2": hp.uniform("hub_power2", 0.6, 2.5),
    "hub_w_init2": hp.loguniform("hub_w_init2", math.log(0.002), math.log(0.25)),
}


def _norm_vec(params: dict) -> np.ndarray:
    vec = []
    for k in HUB_KEYS:
        lo, hi, is_log = PARAM_BOUNDS[k]
        val = float(params[k])
        if is_log:
            lo_t, hi_t, v_t = math.log(lo), math.log(hi), math.log(max(val, 1e-12))
        else:
            lo_t, hi_t, v_t = lo, hi, val
        vec.append((v_t - lo_t) / max(hi_t - lo_t, 1e-12))
    return np.asarray(vec, dtype=np.float64)


def select_top_distinct(records: list[dict], k: int = 3, min_dist: float = 0.35) -> list[dict]:
    """Select up to k highest-accuracy trials separated in normalized 10D hub space."""
    if not records:
        return []
    ranked = sorted(
        records,
        key=lambda r: (float(r["test_acc"]), float(r.get("train_acc", 0.0))),
        reverse=True,
    )
    selected: list[dict] = []
    selected_vecs: list[np.ndarray] = []
    selected_ids: set[str] = set()

    for threshold in (min_dist, 0.25, 0.15, 0.0):
        for rec in ranked:
            if len(selected) >= k:
                break
            rid = str(rec.get("trial_id", rec.get("trial_num")))
            if rid in selected_ids:
                continue
            vec = _norm_vec(rec["parameters"])
            if all(float(np.linalg.norm(vec - sv)) >= threshold for sv in selected_vecs):
                entry = dict(rec)
                entry["selection_min_dist"] = threshold
                selected.append(entry)
                selected_vecs.append(vec)
                selected_ids.add(rid)
        if len(selected) >= k:
            break
    return selected


def load_existing_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def save_summary_json(
    out_json: Path,
    total_samples: int,
    records: list[dict],
    finished: bool = False,
) -> None:
    if not records:
        return
    ranked = sorted(
        records,
        key=lambda r: (float(r["test_acc"]), float(r.get("train_acc", 0.0))),
        reverse=True,
    )
    best = ranked[0]
    top_distinct = select_top_distinct(records, k=3, min_dist=0.35)
    payload = {
        "dataset": "kmnist",
        "architecture": "CSDPSNNSpikingZ1Z2 (C2+C3 -> lif_out)",
        "hid1": solver.hid1,
        "hid2": solver.hid2,
        "num_hub_params": len(HUB_KEYS),
        "samples": total_samples,
        "completed_trials": len(records),
        "finished": finished,
        "best_trial_num": best.get("trial_num"),
        "best_1ep_test_accuracy": float(best["test_acc"]),
        "best_1ep_train_accuracy": float(best.get("train_acc", 0.0)),
        "parameters": {k: float(best["parameters"][k]) for k in HUB_KEYS},
        "top_distinct": top_distinct,
        "top_20": ranked[:20],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_json)


class BestProgressCallback(tune.Callback):
    """Pickle-safe Ray Tune callback with append-only JSONL persistence & Top-K JSON."""

    def __init__(self, total_samples: int, t0: float, out_json: str, trials_jsonl: str):
        self.total_samples = int(total_samples)
        self.t0 = float(t0)
        self.out_json_path = str(out_json)
        self.trials_jsonl_path = str(trials_jsonl)
        self.records: list[dict] = load_existing_jsonl(Path(self.trials_jsonl_path))
        self.seen_trial_ids: set[str] = {
            str(r["trial_id"]) for r in self.records if "trial_id" in r
        }
        self.done = len(self.records)
        if self.records:
            best = max(self.records, key=lambda r: float(r["test_acc"]))
            self.best_acc = float(best["test_acc"])
            self.best_train_acc = float(best.get("train_acc", 0.0))
            self.best_config = dict(best["parameters"])
        else:
            self.best_acc = -1.0
            self.best_train_acc = 0.0
            self.best_config = None

    def on_trial_result(self, iteration, trials, trial, result, **info):
        tid = str(trial.trial_id)
        if tid in self.seen_trial_ids:
            return
        self.seen_trial_ids.add(tid)
        self.done += 1

        acc = float(result.get("accuracy", 0.0))
        tr_acc = float(result.get("train_acc", 0.0))
        elapsed_m = (time.time() - self.t0) / 60.0
        params = {k: float(trial.config[k]) for k in HUB_KEYS}

        rec = {
            "trial_num": self.done,
            "trial_id": tid,
            "test_acc": acc,
            "train_acc": tr_acc,
            "elapsed_min": round(elapsed_m, 3),
            "parameters": params,
        }
        self.records.append(rec)

        jsonl_path = Path(self.trials_jsonl_path)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

        is_new_best = acc > self.best_acc
        if is_new_best:
            self.best_acc = acc
            self.best_train_acc = tr_acc
            self.best_config = params
            save_summary_json(
                Path(self.out_json_path),
                total_samples=self.total_samples,
                records=self.records,
                finished=False,
            )
            l1_str = ", ".join(f"{k}={params[k]:.5g}" for k in HUB_KEYS[:5])
            l2_str = ", ".join(f"{k}={params[k]:.5g}" for k in HUB_KEYS[5:])
            print(
                f"[NEW BEST] Trial {self.done:4d}/{self.total_samples} | "
                f"test_acc={acc:.4f} (train={tr_acc:.4f}) | [{elapsed_m:.1f}m]\n"
                f"           L1: {l1_str}\n"
                f"           L2: {l2_str}",
                flush=True,
            )
        elif self.done % 10 == 0 or self.done == self.total_samples:
            save_summary_json(
                Path(self.out_json_path),
                total_samples=self.total_samples,
                records=self.records,
                finished=False,
            )
            rate = self.done / max(elapsed_m, 1e-6)
            eta_m = max(0.0, self.total_samples - self.done) / max(rate, 1e-6)
            print(
                f"[Progress] Trial {self.done:4d}/{self.total_samples} | "
                f"last_acc={acc:.4f} (train={tr_acc:.4f}) | best_acc={self.best_acc:.4f} | "
                f"[{elapsed_m:.1f}m, {rate:.2f} tr/m, ETA {eta_m:.1f}m]",
                flush=True,
            )


def objective(config, data_refs, device_str, epochs, amp_fp16):
    import contextlib
    import io
    import math
    import os
    import numpy as np
    import ray
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    import kmnist_solver_spiking_z1_z2 as _solver

    _solver.set_hub_params(config)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(_solver.seed)
    np.random.seed(_solver.seed)
    torch.set_num_threads(int(os.environ.get("CSDP_THREADS", "1")))

    X_tr = torch.from_numpy(np.array(ray.get(data_refs["X_tr"]), copy=True)).float()
    Y_tr = torch.from_numpy(np.array(ray.get(data_refs["Y_tr"]), copy=True)).float()
    X_te = torch.from_numpy(np.array(ray.get(data_refs["X_te"]), copy=True)).float()
    Y_te = torch.from_numpy(np.array(ray.get(data_refs["Y_te"]), copy=True)).float()

    tr_ld = DataLoader(
        TensorDataset(X_tr, Y_tr),
        batch_size=_solver.batch_size,
        shuffle=True,
        drop_last=True,
    )
    te_ld = DataLoader(
        TensorDataset(X_te, Y_te),
        batch_size=_solver.dev_batch_size,
        shuffle=False,
        drop_last=True,
    )

    model = _solver.CSDPSNNSpikingZ1Z2(device, amp_fp16=amp_fp16, hub_params=config).to(device)

    tr_acc = 0.0
    with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
        for _ in range(epochs):
            tr_acc = _solver.train_epoch(model, tr_ld, device)

    acc = float(_solver.evaluate(model, te_ld, device))
    if not math.isfinite(acc):
        acc = 0.0
    if not math.isfinite(tr_acc):
        tr_acc = 0.0

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"1-acc": 1.0 - acc, "accuracy": acc, "train_acc": float(tr_acc)}


def main():
    p = argparse.ArgumentParser(
        description="Ray Tune + HyperOpt search for 10 per-layer hub params in kmnist_solver_spiking_z1_z2.py"
    )
    p.add_argument("--samples", type=int, default=1000, help="total target trials")
    p.add_argument("--epochs", type=int, default=1, help="epochs per trial")
    p.add_argument("--max-concurrent", type=int, default=4, help="max parallel trials; 0 = auto")
    p.add_argument("--initial-points", type=int, default=100, help="HyperOpt random warmup trials")
    p.add_argument("--gpus-per-trial", type=float, default=0.25, help="GPU fraction per trial")
    p.add_argument("--cpus-per-trial", type=int, default=1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--amp-fp16", action="store_true", help="enable FP16 matmuls (default: False / TF32)")
    p.add_argument("--data-dir", default=str(SCRIPT_DIR.parents[1] / "data" / "kmnist"))
    p.add_argument("--exp-name", default="kmnist_spiking_z1_z2_hub10_hyperopt")
    p.add_argument(
        "--storage-path",
        default=str(SCRIPT_DIR.parents[1] / "ray_results"),
        help="Ray Tune storage path",
    )
    p.add_argument(
        "--out-json",
        default=str(SCRIPT_DIR.parent / "logs" / "kmnist_spiking_z1_z2_hub_best_params.json"),
    )
    p.add_argument(
        "--trials-jsonl",
        default=str(SCRIPT_DIR.parent / "logs" / "kmnist_spiking_z1_z2_trials.jsonl"),
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore existing Ray experiment from storage-path/exp-name if present",
    )
    p.add_argument(
        "--continue-from-jsonl",
        action="store_true",
        help="Fallback resume: run only remaining (samples - completed) trials, seeding top configs from trials-jsonl",
    )
    args = p.parse_args()

    os.environ.setdefault("CSDP_THREADS", "1")
    data_dir = Path(args.data_dir).expanduser().resolve()
    required = ("trainX.npy", "trainY.npy", "testX.npy", "testY.npy")
    if not all((data_dir / name).exists() for name in required):
        from download_kmnist import ensure_kmnist

        ensure_kmnist(data_dir)

    n_cpus = int(os.environ.get("RAY_NUM_CPUS", os.cpu_count() or 1))
    n_gpus = int(
        os.environ.get(
            "RAY_NUM_GPUS",
            torch.cuda.device_count() if args.device != "cpu" else 0,
        )
    )
    gpus_per_trial = args.gpus_per_trial if n_gpus > 0 else 0.0
    cpus_per_trial = max(1, args.cpus_per_trial)

    by_cpu = max(1, n_cpus // cpus_per_trial)
    if gpus_per_trial > 0:
        by_gpu = max(1, int(round(n_gpus / gpus_per_trial)))
        default_concurrent = max(1, min(by_gpu, by_cpu))
    else:
        default_concurrent = by_cpu
    max_concurrent = args.max_concurrent if args.max_concurrent > 0 else default_concurrent

    print(
        f"KMNIST Spiking Z1+Z2 (C2+C3 -> lif_out) | 10 per-layer hub params\n"
        f"CPU: {n_cpus} | GPU: {n_gpus} | device: {args.device} | amp_fp16: {args.amp_fp16} | "
        f"gpu/trial: {gpus_per_trial} | cpu/trial: {cpus_per_trial} | "
        f"concurrent: {max_concurrent} | target trials: {args.samples} | "
        f"hid1={solver.hid1}, hid2={solver.hid2}",
        flush=True,
    )
    print(
        "Fixed non-hub parameters from kmnist_solver_spiking_z1_z2.py: "
        f"T={solver.T}, dt={solver.dt}, tau_m={solver.tau_m}, "
        f"v_thr={solver.v_thr}, tau_tr={solver.tau_tr}, R_m={solver.R_m}, "
        f"inh_R={solver.inh_R}, goodness_thr={solver.goodness_thr}, eta={solver.eta}, "
        f"weight_bound={solver.weight_bound}, seed={solver.seed}, "
        f"batch_size={solver.batch_size}, dev_batch_size={solver.dev_batch_size}",
        flush=True,
    )

    python_path = str(SCRIPT_DIR)
    if os.environ.get("PYTHONPATH"):
        python_path += ":" + os.environ["PYTHONPATH"]

    runtime_env = {
        "env_vars": {"PYTHONPATH": python_path},
        "excludes": [
            "data",
            "ray_results",
            "backups",
            "__pycache__",
            "**/__pycache__",
            "*.pyc",
            ".git",
            "**/.git",
        ],
    }

    ray.init(
        num_cpus=max(n_cpus, max_concurrent * cpus_per_trial),
        num_gpus=n_gpus,
        ignore_reinit_error=True,
        include_dashboard=os.environ.get("RAY_DASHBOARD", "0") == "1",
        runtime_env=runtime_env,
    )

    data_refs = {
        "X_tr": ray.put(np.load(data_dir / "trainX.npy").astype(np.float32)),
        "Y_tr": ray.put(np.load(data_dir / "trainY.npy").astype(np.float32)),
        "X_te": ray.put(np.load(data_dir / "testX.npy").astype(np.float32)),
        "Y_te": ray.put(np.load(data_dir / "testY.npy").astype(np.float32)),
    }

    out_json = Path(args.out_json).resolve()
    trials_jsonl = Path(args.trials_jsonl).resolve()
    storage_path = Path(args.storage_path).resolve()
    exp_dir = storage_path / args.exp_name

    trainable = tune.with_resources(
        tune.with_parameters(
            objective,
            data_refs=data_refs,
            device_str=args.device,
            epochs=args.epochs,
            amp_fp16=args.amp_fp16,
        ),
        {"cpu": cpus_per_trial, "gpu": gpus_per_trial},
    )

    t0 = time.time()
    restored = False
    if args.resume and exp_dir.exists() and tune.Tuner.can_restore(str(exp_dir)):
        print(f"Restoring Ray Tune experiment from {exp_dir}", flush=True)
        try:
            tuner = tune.Tuner.restore(
                str(exp_dir),
                trainable=trainable,
                resume_unfinished=True,
                resume_errored=True,
            )
            restored = True
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: Ray restore failed ({exc}); falling back to JSONL continuation.", flush=True)

    if not restored:
        existing_records = load_existing_jsonl(trials_jsonl) if (args.resume or args.continue_from_jsonl) else []
        remaining = max(0, args.samples - len(existing_records))
        if remaining == 0:
            print(f"All {args.samples} trials already present in {trials_jsonl}.", flush=True)
            save_summary_json(out_json, args.samples, existing_records, finished=True)
            ray.shutdown()
            return

        init_pts = list(INITIAL_POINTS_TO_EVALUATE)
        n_init = args.initial_points
        seed_offset = 0
        if existing_records:
            top_prev = select_top_distinct(existing_records, k=5, min_dist=0.25)
            init_pts = [r["parameters"] for r in top_prev]
            n_init = max(10, args.initial_points - len(existing_records))
            seed_offset = len(existing_records)
            print(
                f"Continuing from {len(existing_records)} existing trials; running {remaining} more.",
                flush=True,
            )

        algo = HyperOptSearch(
            SEARCH_SPACE,
            metric="1-acc",
            mode="min",
            points_to_evaluate=init_pts,
            n_initial_points=n_init,
            random_state_seed=solver.seed + seed_offset,
        )

        cb = BestProgressCallback(
            total_samples=args.samples,
            t0=t0,
            out_json=str(out_json),
            trials_jsonl=str(trials_jsonl),
        )

        exp_name = args.exp_name if not existing_records else f"{args.exp_name}_cont_{len(existing_records)}"
        tuner = tune.Tuner(
            trainable,
            tune_config=tune.TuneConfig(
                search_alg=algo,
                num_samples=remaining,
                max_concurrent_trials=max_concurrent,
            ),
            run_config=tune.RunConfig(
                name=exp_name,
                storage_path=str(storage_path),
                verbose=0,
                callbacks=[cb],
            ),
        )

    results = tuner.fit()
    elapsed = time.time() - t0

    all_records = load_existing_jsonl(trials_jsonl)
    if not all_records:
        for res in results:
            if res.metrics and "accuracy" in res.metrics:
                all_records.append(
                    {
                        "trial_num": len(all_records) + 1,
                        "trial_id": str(res.path),
                        "test_acc": float(res.metrics["accuracy"]),
                        "train_acc": float(res.metrics.get("train_acc", 0.0)),
                        "elapsed_min": round(elapsed / 60.0, 3),
                        "parameters": {k: float(res.config[k]) for k in HUB_KEYS},
                    }
                )

    save_summary_json(out_json, total_samples=args.samples, records=all_records, finished=True)

    best_rec = max(all_records, key=lambda r: float(r["test_acc"]))
    print("\n" + "=" * 72, flush=True)
    print(f"KMNIST DONE in {elapsed / 60:.1f} min | completed trials: {len(all_records)}", flush=True)
    print("Best 10 per-layer hub neuron configuration:", flush=True)
    for key in HUB_KEYS:
        print(f"  {key:12s} = {best_rec['parameters'][key]:.8g}", flush=True)
    print(f"Best train accuracy: {best_rec['train_acc']:.4f}", flush=True)
    print(f"Best test accuracy:  {best_rec['test_acc']:.4f}", flush=True)
    print(f"Saved summary JSON:  {out_json}", flush=True)
    print(f"Saved trials JSONL:  {trials_jsonl}", flush=True)
    print("=" * 72, flush=True)

    ray.shutdown()


if __name__ == "__main__":
    main()
