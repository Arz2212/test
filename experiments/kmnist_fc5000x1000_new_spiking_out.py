#!/usr/bin/env python3
"""Controlled ablation: Standard FC 784 -> 5000 -> 1000 CSDP-Hub SNN on KMNIST,
keeping hidden layers 100% identical to the standard baseline and replacing ONLY
the final spiking output layer with the new 100% spiking LIFNode + clean-pass
softmax-rate + local firing-rate homeostasis update law.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from spikingjelly.activation_based import functional, layer, neuron
from torch.utils.data import DataLoader, TensorDataset

# Exact standard 5000x1000 KMNIST SNN + Hub hyperparameters
dt = 3.0
tau_m = 100.0
v_thr = 0.055
tau_tr = 13.0
R_m = 1.0
inh_R = 0.01
eta = 0.002
weight_bound = 1.0

tau_m_hab = 4.87563
v_thr_hab = 0.249441
tau_hub = 4.39997
hub_power = 1.20313
hub_w_init = 0.0503053

in_dim = 784
hid1 = 5000
hid2 = 1000
out_dim = 10


def nn_param(*shape: int) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.empty(*shape))
    torch.nn.init.uniform_(p, -1.0, 1.0)
    return p


def neg_labels(y_onehot: torch.Tensor, device: torch.device) -> torch.Tensor:
    B = y_onehot.shape[0]
    correct = y_onehot.argmax(dim=1)
    r = torch.randint(0, out_dim - 1, (B,), device=device)
    neg = r + (r >= correct).long()
    return F.one_hot(neg, out_dim).float()


class StandardFCNewSpikingOut(torch.nn.Module):
    def __init__(self, args: argparse.Namespace, device: torch.device):
        super().__init__()
        self.args = args
        self.device = device
        tau_sj = tau_m / dt

        # EXACT standard hidden layers (784 -> 5000 -> 1000)
        self.W1 = nn_param(in_dim, hid1)
        self.M1 = nn_param(hid1, hid1)
        self.V2y = nn_param(out_dim, hid1)

        self.W2 = nn_param(hid1, hid2)
        self.M2 = nn_param(hid2, hid2)
        self.V3y = nn_param(out_dim, hid2)

        self.lif1 = neuron.LIFNode(tau=tau_sj, v_threshold=args.v_thr1, v_reset=0.0).to(device)
        self.lif2 = neuron.LIFNode(tau=tau_sj, v_threshold=args.v_thr2, v_reset=0.0).to(device)

        # EXACT standard Hub Neurons (with configurable hub_w1/hub_w2 to match layer firing rate)
        self.hub_fc1 = layer.Linear(hid1, 1, bias=False).to(device)
        self.hub_fc2 = layer.Linear(hid2, 1, bias=False).to(device)
        self.hub_lif1 = neuron.LIFNode(tau=tau_m_hab, v_threshold=v_thr_hab, v_reset=0.0).to(device)
        self.hub_lif2 = neuron.LIFNode(tau=tau_m_hab, v_threshold=v_thr_hab, v_reset=0.0).to(device)
        torch.nn.init.constant_(self.hub_fc1.weight, args.hub_w1)
        torch.nn.init.constant_(self.hub_fc2.weight, args.hub_w2)
        self.hub_fc1.weight.requires_grad_(False)
        self.hub_fc2.weight.requires_grad_(False)
        self.register_buffer("zmax1", torch.tensor(1.0))
        self.register_buffer("zmax2", torch.tensor(1.0))

        # NEW 100% SPIKING OUTPUT LAYER (only this layer is changed!)
        self.ro_dim = (hid1 + hid2) if args.connect == "z1_z2" else hid2
        self.C_out = torch.nn.Parameter(torch.zeros(self.ro_dim, out_dim))
        self.b_out = torch.nn.Parameter(torch.zeros(out_dim))
        self.lif_out = neuron.LIFNode(tau=tau_sj, v_threshold=v_thr, v_reset=None).to(device)

        self.to(device)

        self.opt_hidden = torch.optim.Adam(
            [self.W1, self.M1, self.V2y, self.W2, self.M2, self.V3y],
            lr=eta,
            fused=(device.type == "cuda"),
        )
        self.opt_out = torch.optim.Adam(
            [self.C_out, self.b_out],
            lr=args.eta_out,
            fused=(device.type == "cuda"),
        )

    @torch.no_grad()
    def simulate(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        learn_hidden: bool = False,
        collect_diag: bool = False,
        T_override: int | None = None,
    ) -> dict[str, torch.Tensor | float]:
        args = self.args
        T_steps = T_override if T_override is not None else args.T
        B = x.shape[0]
        dv = self.device
        use_amp = args.amp_bf16 and dv.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(dv)[0] >= 8) else torch.float16

        functional.reset_net(self.lif1)
        functional.reset_net(self.lif2)
        functional.reset_net(self.lif_out)
        if learn_hidden or collect_diag:
            functional.reset_net(self.hub_lif1)
            functional.reset_net(self.hub_lif2)
            hub1 = torch.zeros(B, 1, device=dv)
            hub2 = torch.zeros(B, 1, device=dv)
        else:
            hub1 = hub2 = None

        tr1 = torch.zeros(B, hid1, device=dv)
        tr2 = torch.zeros(B, hid2, device=dv)
        z1_prev = torch.zeros(B, hid1, device=dv)
        z2_prev = torch.zeros(B, hid2, device=dv)
        cnt_ro = torch.zeros(B, self.ro_dim, device=dv)
        cnt_out = torch.zeros(B, out_dim, device=dv)

        d = dt / tau_tr
        decay_hub = 1.0 / tau_hub
        r1_sum = r2_sum = ry_sum = h1_sum = h2_sum = 0.0

        for _ in range(T_steps):
            # Bernoulli spike input
            z0 = (torch.rand(B, in_dim, device=dv) < x).float()

            # Layer 1 (exact standard 5000)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                I1 = (z0 @ self.W1) * R_m - (z1_prev @ self.M1) * inh_R
                if y is not None:
                    I1 = I1 + (y @ self.V2y) * R_m
            z1 = self.lif1(I1.float())
            tr1 = tr1 + d * (z1 - tr1)

            if learn_hidden or collect_diag:
                h1_spk = self.hub_lif1(self.hub_fc1(z1))
                hub1 = hub1 + decay_hub * (-hub1 + h1_spk.float())
                if collect_diag:
                    h1_sum += h1_spk.float().mean().item()
                if learn_hidden:
                    torch.maximum(self.zmax1, hub1.max(), out=self.zmax1)
                    mod1 = ((hub1 / self.zmax1) ** hub_power - mask) * tr1

            # Layer 2 (exact standard 1000)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                I2 = (z1 @ self.W2) * R_m - (z2_prev @ self.M2) * inh_R
                if y is not None:
                    I2 = I2 + (y @ self.V3y) * R_m
            z2 = self.lif2(I2.float())
            tr2 = tr2 + d * (z2 - tr2)

            if learn_hidden or collect_diag:
                h2_spk = self.hub_lif2(self.hub_fc2(z2))
                hub2 = hub2 + decay_hub * (-hub2 + h2_spk.float())
                if collect_diag:
                    h2_sum += h2_spk.float().mean().item()
                if learn_hidden:
                    torch.maximum(self.zmax2, hub2.max(), out=self.zmax2)
                    mod2 = ((hub2 / self.zmax2) ** hub_power - mask) * tr2

            if learn_hidden:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    self.W1.grad = (z0.T @ (mod1 * R_m)).float()
                    self.M1.grad = (z1_prev.T @ (mod1 * inh_R)).float()
                    self.V2y.grad = (y.T @ (mod1 * R_m)).float()
                    self.W2.grad = (z1.T @ (mod2 * R_m)).float()
                    self.M2.grad = (z2_prev.T @ (mod2 * inh_R)).float()
                    self.V3y.grad = (y.T @ (mod2 * R_m)).float()
                self.opt_hidden.step()
                self.W1.data.clamp_(-weight_bound, weight_bound)
                self.M1.data.fill_diagonal_(0.0)
                self.M1.data.clamp_(0.0, weight_bound)
                self.V2y.data.clamp_(-weight_bound, weight_bound)
                self.W2.data.clamp_(-weight_bound, weight_bound)
                self.M2.data.fill_diagonal_(0.0)
                self.M2.data.clamp_(0.0, weight_bound)
                self.V3y.data.clamp_(-weight_bound, weight_bound)

            # New 100% spiking output LIFNode
            ro_spk = torch.cat([z1, z2], dim=1) if args.connect == "z1_z2" else z2
            cnt_ro = cnt_ro + ro_spk
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                I_out = (ro_spk @ self.C_out + self.b_out) * args.R_out + args.out_v_base
            zy = self.lif_out(I_out.float())
            cnt_out = cnt_out + zy

            if collect_diag:
                r1_sum += z1.mean().item()
                r2_sum += z2.mean().item()
                ry_sum += zy.mean().item()

            z1_prev = z1
            z2_prev = z2

        y_hat = F.softmax(cnt_out / T_steps, dim=1)
        res: dict[str, torch.Tensor | float] = {"y_hat": y_hat, "cnt_ro": cnt_ro, "cnt_out": cnt_out}
        if collect_diag:
            max_cnt = cnt_out.max(dim=1).values
            tie_rate = ((cnt_out == max_cnt.unsqueeze(1)).sum(dim=1) > 1).float().mean().item()
            sat_rate = (cnt_out >= T_steps - 0.5).float().mean().item()
            res.update({
                "r1": r1_sum / T_steps,
                "r2": r2_sum / T_steps,
                "ry": ry_sum / T_steps,
                "h1": h1_sum / T_steps,
                "h2": h2_sum / T_steps,
                "tie": tie_rate,
                "sat": sat_rate,
                "cmax": max_cnt.mean().item(),
            })
        return res

    @torch.no_grad()
    def update_spiking_out(
        self, cnt_ro: torch.Tensor, cnt_out: torch.Tensor, y_onehot: torch.Tensor
    ) -> torch.Tensor:
        B = y_onehot.shape[0]
        rates_ro = cnt_ro / self.args.T
        rates_out = cnt_out / self.args.T
        probs = F.softmax(rates_out / self.args.out_temp, dim=1)
        err = (probs - y_onehot) / B
        if self.args.max_out_rate < 1.0:
            sat_mask = (rates_out >= self.args.max_out_rate) & (err < 0.0)
            err = err.masked_fill(sat_mask, 0.0)
        self.C_out.grad = rates_ro.T @ err + self.args.wd_out * self.C_out.data
        self.b_out.grad = err.sum(dim=0)
        self.opt_out.step()
        self.C_out.data.clamp_(-weight_bound, weight_bound)
        self.b_out.data.clamp_(-weight_bound, weight_bound)
        return F.softmax(rates_out, dim=1)


@torch.no_grad()
def evaluate(model: StandardFCNewSpikingOut, loader: DataLoader, device: torch.device, T_eval: int):
    correct = total = 0
    tie_s = sat_s = cmax_s = ry_s = 0.0
    n_b = 0
    for xb, yb in loader:
        res = model.simulate(xb.to(device), learn_hidden=False, collect_diag=True, T_override=T_eval)
        correct += (res["y_hat"].argmax(dim=1) == yb.argmax(dim=1).to(device)).sum().item()
        total += xb.shape[0]
        tie_s += float(res["tie"])
        sat_s += float(res["sat"])
        cmax_s += float(res["cmax"])
        ry_s += float(res["ry"])
        n_b += 1
    return correct / max(total, 1), {
        "ev_tie": tie_s / n_b,
        "ev_sat": sat_s / n_b,
        "ev_cmax": cmax_s / n_b,
        "ev_ry": ry_s / n_b,
    }


@torch.no_grad()
def train_epoch(model: StandardFCNewSpikingOut, loader: DataLoader, device: torch.device):
    correct = total = 0
    diag = {}
    n_batches = len(loader)
    for i, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(device), yb.float().to(device)
        B = xb.shape[0]
        yn = neg_labels(yb, device)

        X_cat = torch.cat([xb, xb], dim=0)
        Y_cat = torch.cat([yb, yn], dim=0)
        mask = torch.cat([torch.ones(B, 1, device=device), torch.zeros(B, 1, device=device)], dim=0)

        # 1) Exact standard hidden CSDP update
        is_last = i == n_batches - 1
        pos_res = model.simulate(X_cat, y=Y_cat, mask=mask, learn_hidden=True, collect_diag=is_last)
        if is_last:
            for k in ("r1", "r2", "h1", "h2"):
                diag[k] = float(pos_res[k])

        # 2) Clean (y=0) pass + new 100% spiking output update
        out_res = model.simulate(xb, learn_hidden=False)
        y_hat = model.update_spiking_out(out_res["cnt_ro"], out_res["cnt_out"], yb)
        correct += (y_hat.argmax(dim=1) == yb.argmax(dim=1)).sum().item()
        total += B

    return correct / max(total, 1), diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--connect", choices=["z2", "z1_z2"], default="z1_z2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--T", type=int, default=50)
    p.add_argument("--T-eval", type=int, default=100)
    p.add_argument("--R-out", type=float, default=0.06)
    p.add_argument("--out-v-base", type=float, default=0.917)
    p.add_argument("--out-temp", type=float, default=0.033)
    p.add_argument("--max-out-rate", type=float, default=0.85)
    p.add_argument("--eta-out", type=float, default=0.005)
    p.add_argument("--wd-out", type=float, default=1e-4)
    p.add_argument("--v-thr1", type=float, default=v_thr)
    p.add_argument("--v-thr2", type=float, default=v_thr)
    p.add_argument("--hub-w1", type=float, default=hub_w_init)
    p.add_argument("--hub-w2", type=float, default=hub_w_init)
    p.add_argument("--cosine-hidden", action="store_true")
    p.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--amp-bf16", action="store_true", default=True)
    p.add_argument("--save-json", default="")
    p.add_argument("--save-ckpt", default="")
    p.add_argument("--resume-ckpt", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dp = Path(args.data_dir)
    X_tr = torch.from_numpy(np.load(dp / "trainX.npy")).float()
    Y_tr = torch.from_numpy(np.load(dp / "trainY.npy")).float()
    X_te = torch.from_numpy(np.load(dp / "testX.npy")).float()
    Y_te = torch.from_numpy(np.load(dp / "testY.npy")).float()
    tr_ld = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=500, shuffle=True, drop_last=True)
    te_ld = DataLoader(TensorDataset(X_te, Y_te), batch_size=1000, shuffle=False)

    model = StandardFCNewSpikingOut(args, device)
    print(
        f"Standard FC 784->5000->1000 + NEW 100% Spiking Output ({args.connect}: {model.ro_dim}->10) | "
        f"v_thr=({args.v_thr1},{args.v_thr2}) hub_w=({args.hub_w1},{args.hub_w2}) "
        f"T={args.T} T_eval={args.T_eval} R_out={args.R_out} lr_sched={args.lr_schedule} cos_hid={args.cosine_hidden}",
        flush=True,
    )

    t0 = time.time()
    start_ep = 1
    best, best_ep = 0.0, 0
    history = []
    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.opt_hidden.load_state_dict(ck["opt_hidden"])
        model.opt_out.load_state_dict(ck["opt_out"])
        start_ep = int(ck["epoch"]) + 1
        best = float(ck.get("best", 0.0))
        best_ep = int(ck.get("best_ep", 0))
        history = list(ck.get("history", []))
        print(f"Resumed from {args.resume_ckpt} at epoch {start_ep} (best={best:.4f} @ ep {best_ep})", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        if args.lr_schedule == "cosine":
            frac = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(args.epochs - 1, 1)))
            scale = 0.03 + 0.97 * frac
            for pg in model.opt_out.param_groups:
                pg["lr"] = args.eta_out * scale
            if args.cosine_hidden:
                for pg in model.opt_hidden.param_groups:
                    pg["lr"] = eta * scale
        tr_acc, diag = train_epoch(model, tr_ld, device)
        te_acc, ev = evaluate(model, te_ld, device, args.T_eval)
        if te_acc > best:
            best, best_ep = te_acc, ep
        print(
            f"Epoch {ep:2d}/{args.epochs}  Train: {tr_acc:.4f}  Test: {te_acc:.4f}  "
            f"Best: {best:.4f} (ep {best_ep})  [{(time.time()-t0)/60:.2f}m] | "
            f"r=({diag['r1']:.4f},{diag['r2']:.4f}) h=({diag['h1']:.2f},{diag['h2']:.2f}) "
            f"out(ry={ev['ev_ry']:.3f},cmax={ev['ev_cmax']:.1f},tie={ev['ev_tie']:.3f},sat={ev['ev_sat']:.3f})",
            flush=True,
        )
        history.append({"epoch": ep, "train": tr_acc, "test": te_acc, **diag, **ev})
        if args.save_json:
            Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_json).write_text(json.dumps({"config": vars(args), "best": best, "best_ep": best_ep, "history": history}, indent=2))
        if args.save_ckpt:
            Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "epoch": ep,
                "model": model.state_dict(),
                "opt_hidden": model.opt_hidden.state_dict(),
                "opt_out": model.opt_out.state_dict(),
                "best": best,
                "best_ep": best_ep,
                "history": history,
            }, args.save_ckpt)

    print(f"FINAL Best: {best:.4f} at epoch {best_ep} in {(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
