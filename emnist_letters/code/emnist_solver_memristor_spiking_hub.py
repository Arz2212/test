#!/usr/bin/env python3
"""100% Memristor-Native, 100% ALL-SPIKING Multi-Scale CSDP-Hub SNN (EMNIST Letters, 26 classes).

Strict hardware & biological invariants (identical to kmnist_solver_memristor_spiking_hub.py):
1. ZERO convolutional weight sharing: EVERY synaptic weight is an independent physical
   memristor inside a tiled locally-connected mini-crossbar or dense crossbar array:
     - Stage 1 (tile1):         196 independent 5x5 mini-crossbars (25 -> 64) + 2x2 binary OR-pooling (7x7)
     - Stage 2 (tile2):          49 independent 3x3 mini-crossbars (576 -> 80) on 7x7
     - Coarse branch (tc):       25 independent 11x11 mini-crossbars (121 -> 32)
     - Global crossbar (fc):      1 dense crossbar (4720 -> 2000)
     - Spiking output (lif_out):  1 dense crossbar (9856 -> 26) driving SpikingJelly LIFNode neurons!
   ALL synaptic weights strictly bounded in [-1, 1] (lateral M hollow in [0, 1]).
2. 100% ALL-SPIKING FROM INPUT TO OUTPUT (NO linear classifier!):
   - Final layer uses SpikingJelly neuron.LIFNode(tau=100/3, v_threshold=v_thr_out, v_reset=None)
     receiving crossbar current I_out = (ro_spk @ C_out + b_out) * R_out + out_v_base.
   - Classification uses argmax of output LIF spike counts cnt_out!
   - Trained locally on clean (y=0) pass via rate softmax error on output spikes with local
     firing-rate homeostasis (max_out_rate prevents LIF saturation).
3. 100% LOCAL learning under @torch.no_grad() (zero backpropagation / autograd).
4. Preserved Hub-Neuron logic 1-to-1.
5. ZERO zscore / layer normalization and ZERO data augmentation.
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


def nn_param(*shape: int, bound: float = 1.0) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.empty(*shape))
    torch.nn.init.uniform_(p, -bound, bound)
    return p


def uniform_neg_labels(y_onehot: torch.Tensor, out_dim: int) -> torch.Tensor:
    B = y_onehot.shape[0]
    correct = y_onehot.argmax(dim=1)
    r = torch.randint(0, out_dim - 1, (B,), device=y_onehot.device)
    neg = r + (r >= correct).long()
    return F.one_hot(neg, out_dim).float()


def hard_neg_labels(
    y_onehot: torch.Tensor, scores: torch.Tensor, hard_prob: float, temp: float = 2.0
) -> torch.Tensor:
    B, out_dim = y_onehot.shape
    unif = uniform_neg_labels(y_onehot, out_dim)
    if hard_prob <= 0.0:
        return unif
    masked = scores.clone()
    masked[y_onehot > 0.5] = -1e9
    probs = F.softmax(masked / temp, dim=1)
    hard_idx = torch.multinomial(probs, 1).squeeze(1)
    hard = F.one_hot(hard_idx, out_dim).float()
    use_hard = (torch.rand(B, 1, device=y_onehot.device) < hard_prob).float()
    return use_hard * hard + (1.0 - use_hard) * unif


class TiledCrossbarCSDPLayer(torch.nn.Module):
    """Array of L independent locally-connected memristive mini-crossbars (ZERO weight sharing)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        in_hw: int,
        kernel_size: int,
        stride: int,
        padding: int,
        pool_size: int,
        out_dim: int,
        hub_w: float,
        args: argparse.Namespace,
        device: torch.device,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.pool_size = pool_size
        self.args = args

        self.out_hw = (in_hw + 2 * padding - kernel_size) // stride + 1
        self.n_tiles = self.out_hw * self.out_hw
        self.patch_dim = in_ch * kernel_size * kernel_size
        self.n_units = self.n_tiles * out_ch
        self.pool_hw = self.out_hw // pool_size if pool_size > 1 else self.out_hw
        self.pool_dim = self.pool_hw * self.pool_hw * out_ch

        b = args.tile_init_scale
        self.W = nn_param(self.n_tiles, self.patch_dim, out_ch, bound=b)
        self.M = nn_param(self.n_tiles, out_ch, out_ch, bound=b)
        self.Vy = nn_param(self.n_tiles, out_dim, out_ch, bound=b)

        self.lif = neuron.LIFNode(tau=args.tau_m / args.dt, v_threshold=args.v_thr, v_reset=0.0)

        # Preserved Hub-Neuron logic (1-to-1)
        self.hub_fc = layer.Linear(self.n_units, 1, bias=False)
        self.hub_lif = neuron.LIFNode(
            tau=args.tau_m_hab, v_threshold=args.v_thr_hab, v_reset=0.0
        )
        torch.nn.init.constant_(self.hub_fc.weight, hub_w)
        self.hub_fc.weight.requires_grad_(False)
        self.register_buffer("zmax", torch.tensor(1.0))

        self.to(device)

    def params(self) -> list[torch.nn.Parameter]:
        return [self.W, self.M, self.Vy]

    def zero_m_diag(self) -> None:
        self.M.data.diagonal(dim1=-2, dim2=-1).zero_()

    def step(
        self,
        x_img: torch.Tensor,
        z_prev: torch.Tensor | None,
        tr: torch.Tensor | None,
        hub: torch.Tensor | None,
        y_l: torch.Tensor | None,
        mask: torch.Tensor | None,
        learn: bool,
        collect_diag: bool,
        d: float,
        decay_hub: float,
        mm_dtype: torch.dtype,
        W_c: torch.Tensor | None = None,
        M_c: torch.Tensor | None = None,
    ):
        B = x_img.shape[0]
        C = self.out_ch

        # x_img is binary {0, 1} already in mm_dtype (100% bit-exact)
        x_p = F.unfold(
            x_img,
            kernel_size=self.kernel_size,
            padding=self.padding,
            stride=self.stride,
        ).permute(2, 0, 1).contiguous()

        if W_c is None:
            W_c = self.W.to(mm_dtype)
        I = torch.bmm(x_p, W_c).float() * self.args.R_m
        if z_prev is not None:
            if M_c is None:
                M_c = self.M.to(mm_dtype)
            I.add_(torch.bmm(z_prev, M_c).float(), alpha=-self.args.inh_R_tile)
        if y_l is not None:
            Vy_c = self.Vy.to(mm_dtype)
            I.add_(torch.bmm(y_l, Vy_c).float(), alpha=self.args.R_y)

        z_f = self.lif(I)
        if tr is not None:
            tr.add_(z_f - tr, alpha=d)

        h_spk_val = 0.0
        if learn or collect_diag:
            z_flat = z_f.permute(1, 0, 2).reshape(B, self.n_units)
            h_spk = self.hub_lif(self.hub_fc(z_flat))
            hub.add_(h_spk.float() - hub, alpha=decay_hub)
            if collect_diag:
                h_spk_val = h_spk.float().mean().item()
            if learn:
                torch.maximum(self.zmax, hub.max(), out=self.zmax)
                factor = (hub / self.zmax) ** self.args.hub_power - mask
                mod_c = (factor.unsqueeze(0) * tr).to(mm_dtype)
                self.W.grad = torch.bmm(x_p.transpose(1, 2), mod_c).float().mul_(self.args.R_m)
                if z_prev is not None:
                    self.M.grad = torch.bmm(z_prev.transpose(1, 2), mod_c).float().mul_(self.args.inh_R_tile)
                else:
                    self.M.grad = torch.zeros_like(self.M)
                self.Vy.grad = torch.bmm(y_l.transpose(1, 2), mod_c).float().mul_(self.args.R_y)

        z_c = z_f.to(mm_dtype)
        z_img = z_c.permute(1, 2, 0).reshape(B, C, self.out_hw, self.out_hw)
        p_img = F.max_pool2d(z_img, self.pool_size, self.pool_size) if self.pool_size > 1 else z_img
        return z_c, p_img, tr, hub, h_spk_val, z_f


class FCCrossbarCSDPLayer(torch.nn.Module):
    """Dense physical memristor crossbar layer with preserved Hub-Neuron logic."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        hub_w: float,
        args: argparse.Namespace,
        device: torch.device,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.args = args

        self.W = nn_param(in_dim, hid_dim, bound=args.fc_init_scale)
        self.M = nn_param(hid_dim, hid_dim, bound=args.fc_init_scale)
        self.Vy = nn_param(out_dim, hid_dim, bound=args.fc_init_scale)

        self.lif = neuron.LIFNode(tau=args.tau_m / args.dt, v_threshold=args.v_thr, v_reset=0.0)

        self.hub_fc = layer.Linear(hid_dim, 1, bias=False)
        self.hub_lif = neuron.LIFNode(
            tau=args.tau_m_hab, v_threshold=args.v_thr_hab, v_reset=0.0
        )
        torch.nn.init.constant_(self.hub_fc.weight, hub_w)
        self.hub_fc.weight.requires_grad_(False)
        self.register_buffer("zmax", torch.tensor(1.0))

        self.to(device)

    def params(self) -> list[torch.nn.Parameter]:
        return [self.W, self.M, self.Vy]

    def zero_m_diag(self) -> None:
        self.M.data.fill_diagonal_(0.0)

    def step(
        self,
        x_in: torch.Tensor,
        z_prev: torch.Tensor | None,
        tr: torch.Tensor | None,
        hub: torch.Tensor | None,
        y_c: torch.Tensor | None,
        mask: torch.Tensor | None,
        learn: bool,
        collect_diag: bool,
        d: float,
        decay_hub: float,
        mm_dtype: torch.dtype,
        W_c: torch.Tensor | None = None,
        M_c: torch.Tensor | None = None,
    ):
        if W_c is None:
            W_c = self.W.to(mm_dtype)
        I = (x_in @ W_c).float() * self.args.R_m
        if z_prev is not None:
            if M_c is None:
                M_c = self.M.to(mm_dtype)
            I.add_((z_prev @ M_c).float(), alpha=-self.args.inh_R_fc)
        if y_c is not None:
            Vy_c = self.Vy.to(mm_dtype)
            I.add_((y_c @ Vy_c).float(), alpha=self.args.R_y)

        z_f = self.lif(I)
        if tr is not None:
            tr.add_(z_f - tr, alpha=d)

        h_spk_val = 0.0
        if learn or collect_diag:
            h_spk = self.hub_lif(self.hub_fc(z_f))
            hub.add_(h_spk.float() - hub, alpha=decay_hub)
            if collect_diag:
                h_spk_val = h_spk.float().mean().item()
            if learn:
                torch.maximum(self.zmax, hub.max(), out=self.zmax)
                factor = (hub / self.zmax) ** self.args.hub_power - mask
                mod_c = (factor * tr).to(mm_dtype)
                self.W.grad = (x_in.T @ mod_c).float().mul_(self.args.R_m)
                if z_prev is not None:
                    self.M.grad = (z_prev.T @ mod_c).float().mul_(self.args.inh_R_fc)
                else:
                    self.M.grad = torch.zeros_like(self.M)
                self.Vy.grad = (y_c.T @ mod_c).float().mul_(self.args.R_y)

        z_c = z_f.to(mm_dtype)
        return z_c, tr, hub, h_spk_val, z_f


class AllSpikingMemristorCSDPHubSNN(torch.nn.Module):
    """100% ALL-SPIKING Memristor-Native Multi-Scale CSDP-Hub SNN (SpikingJelly LIFNode Output)."""

    def __init__(self, args: argparse.Namespace, device: torch.device, out_dim: int = 26):
        super().__init__()
        self.args = args
        self.device = device
        self.out_dim = out_dim
        if args.amp_bf16 and device.type == "cuda":
            self.mm_dtype = (
                torch.bfloat16
                if torch.cuda.get_device_capability(device)[0] >= 8
                else torch.float16
            )
        else:
            self.mm_dtype = torch.float32

        self.tile1 = TiledCrossbarCSDPLayer(
            in_ch=1,
            out_ch=args.c1,
            in_hw=28,
            kernel_size=args.k1,
            stride=args.s1,
            padding=args.pad1,
            pool_size=args.p1,
            out_dim=self.out_dim,
            hub_w=args.hub_w_t1,
            args=args,
            device=device,
        )

        self.tile2 = TiledCrossbarCSDPLayer(
            in_ch=args.c1,
            out_ch=args.c2,
            in_hw=self.tile1.pool_hw,
            kernel_size=args.k2,
            stride=args.s2,
            padding=args.pad2,
            pool_size=args.p2,
            out_dim=self.out_dim,
            hub_w=args.hub_w_t2,
            args=args,
            device=device,
        )

        self.tile_coarse = TiledCrossbarCSDPLayer(
            in_ch=1,
            out_ch=args.c_coarse,
            in_hw=28,
            kernel_size=args.k_coarse,
            stride=args.s_coarse,
            padding=args.pad_coarse,
            pool_size=1,
            out_dim=self.out_dim,
            hub_w=args.hub_w_coarse,
            args=args,
            device=device,
        )

        fc_in = self.tile2.pool_dim + self.tile_coarse.pool_dim
        self.fc = FCCrossbarCSDPLayer(
            in_dim=fc_in,
            hid_dim=args.hid_fc,
            out_dim=self.out_dim,
            hub_w=args.hub_w_fc,
            args=args,
            device=device,
        )

        # 100% SPIKING OUTPUT LAYER (SpikingJelly LIFNode!)
        self.total_ro_dim = (
            self.tile1.pool_dim + self.tile2.pool_dim + self.tile_coarse.pool_dim + args.hid_fc
        )
        self.C_out = torch.nn.Parameter(torch.zeros(self.total_ro_dim, self.out_dim))
        self.b_out = torch.nn.Parameter(torch.zeros(self.out_dim))
        self.lif_out = neuron.LIFNode(
            tau=args.tau_m / args.dt, v_threshold=args.v_thr_out, v_reset=None
        )

        self.to(device)

        self._sym_params = [
            self.tile1.W, self.tile1.Vy,
            self.tile2.W, self.tile2.Vy,
            self.tile_coarse.W, self.tile_coarse.Vy,
            self.fc.W, self.fc.Vy,
        ]
        self._pos_params = [
            self.tile1.M, self.tile2.M, self.tile_coarse.M, self.fc.M,
        ]

        hidden_params = (
            self.tile1.params()
            + self.tile2.params()
            + self.tile_coarse.params()
            + self.fc.params()
        )
        self.opt_hidden = torch.optim.Adam(
            hidden_params, lr=args.eta, fused=(device.type == "cuda")
        )
        self.opt_out = torch.optim.Adam(
            [self.C_out, self.b_out], lr=args.eta_out, fused=(device.type == "cuda")
        )

    @torch.no_grad()
    def clamp_hidden(self) -> None:
        wb = self.args.weight_bound
        for p in self._sym_params:
            p.data.clamp_(-wb, wb)
        self.tile1.zero_m_diag()
        self.tile2.zero_m_diag()
        self.tile_coarse.zero_m_diag()
        self.fc.zero_m_diag()
        for p in self._pos_params:
            p.data.clamp_(0.0, wb)

    @torch.no_grad()
    def simulate(
        self,
        x_flat: torch.Tensor,
        y: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        learn_hidden: bool = False,
        collect_diag: bool = False,
        T_override: int | None = None,
        need_out: bool = True,
        need_ro: bool = True,
    ) -> dict[str, torch.Tensor | float]:
        args = self.args
        T_steps = T_override if T_override is not None else args.T
        B = x_flat.shape[0]
        dv = self.device
        x_img = x_flat.view(B, 1, 28, 28)
        mm_dtype = self.mm_dtype

        functional.reset_net(self.tile1.lif)
        functional.reset_net(self.tile2.lif)
        functional.reset_net(self.tile_coarse.lif)
        functional.reset_net(self.fc.lif)
        if need_out:
            functional.reset_net(self.lif_out)

        if learn_hidden or collect_diag:
            functional.reset_net(self.tile1.hub_lif)
            functional.reset_net(self.tile2.hub_lif)
            functional.reset_net(self.tile_coarse.hub_lif)
            functional.reset_net(self.fc.hub_lif)
            hub1 = torch.zeros(B, 1, device=dv)
            hub2 = torch.zeros(B, 1, device=dv)
            hub_c = torch.zeros(B, 1, device=dv)
            hub_fc = torch.zeros(B, 1, device=dv)
        else:
            hub1 = hub2 = hub_c = hub_fc = None

        # Pre-cast frozen weights ONCE per simulate() call when hidden weights don't change
        if not learn_hidden:
            t1_Wc, t1_Mc = self.tile1.W.to(mm_dtype), self.tile1.M.to(mm_dtype)
            t2_Wc, t2_Mc = self.tile2.W.to(mm_dtype), self.tile2.M.to(mm_dtype)
            tc_Wc, tc_Mc = self.tile_coarse.W.to(mm_dtype), self.tile_coarse.M.to(mm_dtype)
            fc_Wc, fc_Mc = self.fc.W.to(mm_dtype), self.fc.M.to(mm_dtype)
        else:
            t1_Wc = t1_Mc = t2_Wc = t2_Mc = tc_Wc = tc_Mc = fc_Wc = fc_Mc = None

        C_out_c = self.C_out.to(mm_dtype) if need_out else None

        # Pre-cast label tensors ONCE (labels stay constant over T_steps)
        if y is not None:
            y_c = y.to(mm_dtype)
            y_l1 = y_c.unsqueeze(0).expand(self.tile1.n_tiles, B, -1)
            y_l2 = y_c.unsqueeze(0).expand(self.tile2.n_tiles, B, -1)
            y_lc = y_c.unsqueeze(0).expand(self.tile_coarse.n_tiles, B, -1)
        else:
            y_c = y_l1 = y_l2 = y_lc = None

        z1_prev = z2_prev = zc_prev = zfc_prev = None
        if learn_hidden:
            tr1 = torch.zeros(self.tile1.n_tiles, B, self.tile1.out_ch, device=dv)
            tr2 = torch.zeros(self.tile2.n_tiles, B, self.tile2.out_ch, device=dv)
            trc = torch.zeros(self.tile_coarse.n_tiles, B, self.tile_coarse.out_ch, device=dv)
            tr_fc = torch.zeros(B, self.fc.hid_dim, device=dv)
        else:
            tr1 = tr2 = trc = tr_fc = None

        cnt_ro = torch.zeros(B, self.total_ro_dim, device=dv) if (need_out and need_ro) else None
        cnt_out = torch.zeros(B, self.out_dim, device=dv) if need_out else None
        rand_buf = torch.empty_like(x_img)

        d = args.dt / args.tau_tr
        decay_hub = 1.0 / args.tau_hub
        r1_sum = r2_sum = rc_sum = rfc_sum = ry_sum = h1_sum = h2_sum = hc_sum = hfc_sum = 0.0

        for _ in range(T_steps):
            rand_buf.uniform_()
            z0_img = (rand_buf < x_img).to(mm_dtype)

            z1, p1_img, tr1, hub1, h1_v, z1_f = self.tile1.step(
                z0_img, z1_prev, tr1, hub1, y_l1, mask,
                learn_hidden, collect_diag, d, decay_hub, mm_dtype, t1_Wc, t1_Mc,
            )
            p1_flat = p1_img.reshape(B, -1)

            z2, p2_img, tr2, hub2, h2_v, z2_f = self.tile2.step(
                p1_img, z2_prev, tr2, hub2, y_l2, mask,
                learn_hidden, collect_diag, d, decay_hub, mm_dtype, t2_Wc, t2_Mc,
            )
            p2_flat = p2_img.reshape(B, -1)

            zc, pc_img, trc, hub_c, hc_v, zc_f = self.tile_coarse.step(
                z0_img, zc_prev, trc, hub_c, y_lc, mask,
                learn_hidden, collect_diag, d, decay_hub, mm_dtype, tc_Wc, tc_Mc,
            )
            pc_flat = pc_img.reshape(B, -1)

            fc_in = torch.cat([p2_flat, pc_flat], dim=1)
            zfc, tr_fc, hub_fc, hfc_v, zfc_f = self.fc.step(
                fc_in, zfc_prev, tr_fc, hub_fc, y_c, mask,
                learn_hidden, collect_diag, d, decay_hub, mm_dtype, fc_Wc, fc_Mc,
            )

            if learn_hidden:
                self.opt_hidden.step()
                self.clamp_hidden()

            if need_out:
                ro_spk = torch.cat([p1_flat, p2_flat, pc_flat, zfc], dim=1)
                if need_ro:
                    cnt_ro.add_(ro_spk)

                # 100% SPIKING OUTPUT LAYER (SpikingJelly LIFNode!)
                I_out = ((ro_spk @ C_out_c).float() + self.b_out) * args.R_out + args.out_v_base
                zy = self.lif_out(I_out)
                cnt_out.add_(zy)
                if collect_diag:
                    ry_sum += zy.mean().item()

            if collect_diag:
                r1_sum += z1_f.mean().item()
                r2_sum += z2_f.mean().item()
                rc_sum += zc_f.mean().item()
                rfc_sum += zfc_f.mean().item()
                h1_sum += h1_v
                h2_sum += h2_v
                hc_sum += hc_v
                hfc_sum += hfc_v

            z1_prev, z2_prev, zc_prev, zfc_prev = z1, z2, zc, zfc

        res: dict[str, torch.Tensor | float] = {}
        if need_out:
            res["y_hat"] = F.softmax(cnt_out / T_steps, dim=1)
            res["cnt_out"] = cnt_out
            if need_ro:
                res["cnt_ro"] = cnt_ro
        if collect_diag:
            res.update({
                "r1": r1_sum / T_steps,
                "r2": r2_sum / T_steps,
                "rc": rc_sum / T_steps,
                "rfc": rfc_sum / T_steps,
                "h1": h1_sum / T_steps,
                "h2": h2_sum / T_steps,
                "hc": hc_sum / T_steps,
                "hfc": hfc_sum / T_steps,
                "zm1": self.tile1.zmax.item(),
                "zm2": self.tile2.zmax.item(),
                "zmc": self.tile_coarse.zmax.item(),
                "zmfc": self.fc.zmax.item(),
            })
            if need_out:
                max_cnt = cnt_out.max(dim=1).values
                tie_rate = ((cnt_out == max_cnt.unsqueeze(1)).sum(dim=1) > 1).float().mean().item()
                sat_rate = (cnt_out >= T_steps - 0.5).float().mean().item()
                res.update({
                    "ry": ry_sum / T_steps,
                    "tie": tie_rate,
                    "sat": sat_rate,
                    "cmax": max_cnt.mean().item(),
                })
        return res

    @torch.no_grad()
    def update_spiking_out(
        self, cnt_ro: torch.Tensor, cnt_out: torch.Tensor, y_onehot: torch.Tensor
    ) -> torch.Tensor:
        """Local spike-rate softmax update on SPIKING lif_out crossbar with local homeostasis."""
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
        wb = self.args.weight_bound
        self.C_out.data.clamp_(-wb, wb)
        self.b_out.data.clamp_(-wb, wb)
        return F.softmax(rates_out, dim=1)

    @torch.no_grad()
    def predict(
        self, x_flat: torch.Tensor, T_override: int | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        T_use = T_override if T_override is not None else self.args.T_eval
        res = self.simulate(
            x_flat, learn_hidden=False, collect_diag=True, T_override=T_use,
            need_out=True, need_ro=False,
        )
        return res["y_hat"], {
            "tie": float(res["tie"]),
            "sat": float(res["sat"]),
            "cmax": float(res["cmax"]),
            "ry": float(res["ry"]),
        }


@torch.no_grad()
def evaluate(
    model: AllSpikingMemristorCSDPHubSNN,
    loader: DataLoader,
    device: torch.device,
    T_override: int | None = None,
    return_confusion: bool = False,
) -> tuple[float, dict[str, float], np.ndarray | None]:
    correct = total = 0
    tie_s = sat_s = cmax_s = ry_s = 0.0
    n_b = 0
    conf = np.zeros((model.out_dim, model.out_dim), dtype=np.int64) if return_confusion else None
    for xb, yb in loader:
        y_hat, ed = model.predict(xb.to(device), T_override=T_override)
        preds = y_hat.argmax(dim=1)
        targets = yb.argmax(dim=1).to(device)
        correct += (preds == targets).sum().item()
        total += xb.shape[0]
        if conf is not None:
            p_np = preds.cpu().numpy()
            t_np = targets.cpu().numpy()
            np.add.at(conf, (t_np, p_np), 1)
        tie_s += ed["tie"]
        sat_s += ed["sat"]
        cmax_s += ed["cmax"]
        ry_s += ed["ry"]
        n_b += 1
    ev_diag = {
        "ev_tie": tie_s / max(n_b, 1),
        "ev_sat": sat_s / max(n_b, 1),
        "ev_cmax": cmax_s / max(n_b, 1),
        "ev_ry": ry_s / max(n_b, 1),
    }
    return correct / max(total, 1), ev_diag, conf


@torch.no_grad()
def train_epoch(
    model: AllSpikingMemristorCSDPHubSNN,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    ep: int = 1,
) -> tuple[float, dict[str, float]]:
    correct = total = 0
    diag: dict[str, float] = {}
    n_batches = len(loader)
    t_ep0 = time.time()
    for i, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(device), yb.float().to(device)
        B = xb.shape[0]

        if args.hard_neg_prob > 0.0:
            res_hn = model.simulate(
                xb, learn_hidden=False, T_override=min(args.hn_T, args.T),
                need_out=True, need_ro=False,
            )
            yn = hard_neg_labels(yb, res_hn["cnt_out"], args.hard_neg_prob, temp=args.hard_neg_temp)
        else:
            yn = uniform_neg_labels(yb, model.out_dim)

        X_cat = torch.cat([xb, xb], dim=0)
        Y_cat = torch.cat([yb, yn], dim=0)
        mask = torch.cat(
            [torch.ones(B, 1, device=device), torch.zeros(B, 1, device=device)], dim=0
        )

        # 1) Local CSDP training of hidden memristor crossbars (with preserved Hub Neurons)
        is_last = args.diag and (i == n_batches - 1)
        pos_res = model.simulate(
            X_cat, y=Y_cat, mask=mask, learn_hidden=True, collect_diag=is_last,
            need_out=False, need_ro=False,
        )
        if is_last:
            for k in ("r1", "r2", "rc", "rfc", "h1", "h2", "hc", "hfc", "zm1", "zm2", "zmc", "zmfc"):
                diag[k] = float(pos_res[k])

        # 2) Clean (y=0) pass + local update on 100% SPIKING lif_out crossbar
        out_res = model.simulate(xb, learn_hidden=False, need_out=True, need_ro=True)
        y_hat = model.update_spiking_out(out_res["cnt_ro"], out_res["cnt_out"], yb)

        correct += (y_hat.argmax(dim=1) == yb.argmax(dim=1)).sum().item()
        total += B

        if ep == 1 and i == 19:
            dt20 = time.time() - t_ep0
            est_ep_min = (dt20 / 20.0) * n_batches / 60.0
            print(
                f"  [speed] 20 batches in {dt20:.1f}s ({dt20/20:.2f}s/b) -> est ~{est_ep_min:.1f}m/epoch",
                flush=True,
            )

    return correct / max(total, 1), diag


def load_dataset(
    data_dir: str, batch_size: int, dev_batch_size: int
) -> tuple[DataLoader, DataLoader, int]:
    p = Path(data_dir).expanduser()
    X_tr = torch.from_numpy(np.load(p / "trainX.npy")).float()
    Y_tr = torch.from_numpy(np.load(p / "trainY.npy")).float()
    X_te = torch.from_numpy(np.load(p / "testX.npy")).float()
    Y_te = torch.from_numpy(np.load(p / "testY.npy")).float()
    out_dim = int(Y_tr.shape[1])
    tr_ld = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True, drop_last=True)
    te_ld = DataLoader(TensorDataset(X_te, Y_te), batch_size=dev_batch_size, shuffle=False, drop_last=False)
    return tr_ld, te_ld, out_dim


def parse_args() -> argparse.Namespace:
    default_data = str(Path(__file__).resolve().parent.parent / "data" / "emnist_letters")
    p = argparse.ArgumentParser(
        description="100% ALL-SPIKING Memristor-Native CSDP-Hub SNN (EMNIST Letters)"
    )
    p.add_argument("--data-dir", default=default_data)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=480)
    p.add_argument("--dev-batch-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Architecture (ZERO weight sharing — exact KMNIST tiles preserved by default)
    p.add_argument("--c1", type=int, default=64)
    p.add_argument("--k1", type=int, default=5)
    p.add_argument("--s1", type=int, default=2)
    p.add_argument("--pad1", type=int, default=2)
    p.add_argument("--p1", type=int, default=2)
    p.add_argument("--c2", type=int, default=80)
    p.add_argument("--k2", type=int, default=3)
    p.add_argument("--s2", type=int, default=1)
    p.add_argument("--pad2", type=int, default=1)
    p.add_argument("--p2", type=int, default=1)
    p.add_argument("--c-coarse", type=int, default=32)
    p.add_argument("--k-coarse", type=int, default=11)
    p.add_argument("--s-coarse", type=int, default=5)
    p.add_argument("--pad-coarse", type=int, default=2)
    p.add_argument("--hid-fc", type=int, default=2000)

    # SNN dynamics + 100% spiking LIFNode output
    p.add_argument("--T", type=int, default=30)
    p.add_argument("--T-eval", type=int, default=100)
    p.add_argument("--hn-T", type=int, default=20)
    p.add_argument("--dt", type=float, default=3.0)
    p.add_argument("--tau-m", type=float, default=100.0)
    p.add_argument("--v-thr", type=float, default=0.055)
    p.add_argument("--v-thr-out", type=float, default=0.055)
    p.add_argument("--tau-tr", type=float, default=13.0)
    p.add_argument("--R-m", type=float, default=1.0)
    p.add_argument("--R-y", type=float, default=1.0)
    p.add_argument("--R-out", type=float, default=0.06)
    p.add_argument("--out-v-base", type=float, default=0.917)
    p.add_argument("--out-temp", type=float, default=0.033)
    p.add_argument("--max-out-rate", type=float, default=0.85)
    p.add_argument("--inh-R-tile", type=float, default=0.05)
    p.add_argument("--inh-R-fc", type=float, default=0.002)
    p.add_argument("--tile-init-scale", type=float, default=0.5)
    p.add_argument("--fc-init-scale", type=float, default=1.0)

    # Local plasticity & schedules
    p.add_argument("--eta", type=float, default=0.002)
    p.add_argument("--eta-out", type=float, default=0.004)
    p.add_argument("--eta-min-ratio", type=float, default=0.03)
    p.add_argument("--wd-out", type=float, default=1e-4)
    p.add_argument("--weight-bound", type=float, default=1.0)
    p.add_argument("--hard-neg-prob", type=float, default=0.75)
    p.add_argument("--hard-neg-temp", type=float, default=1.0)

    # Preserved Hub-Neuron parameters
    p.add_argument("--tau-m-hab", type=float, default=4.87563)
    p.add_argument("--v-thr-hab", type=float, default=0.249441)
    p.add_argument("--tau-hub", type=float, default=4.39997)
    p.add_argument("--hub-power", type=float, default=1.20313)
    p.add_argument("--hub-w-t1", type=float, default=0.003)
    p.add_argument("--hub-w-t2", type=float, default=0.0065)
    p.add_argument("--hub-w-coarse", type=float, default=0.015)
    p.add_argument("--hub-w-fc", type=float, default=0.038)

    p.add_argument("--amp-bf16", action="store_true", default=True)
    p.add_argument("--no-amp-bf16", dest="amp_bf16", action="store_false")
    p.add_argument("--diag", action="store_true", default=True)
    p.add_argument("--save-json", default="")
    p.add_argument("--save-ckpt", default="")
    p.add_argument("--resume-ckpt", default="")
    p.add_argument("--eval-confusion", action="store_true", default=False)
    return p.parse_args()


def _format_top_confusions(conf: np.ndarray, top_k: int = 12) -> list[dict[str, object]]:
    pairs = []
    n = conf.shape[0]
    for t in range(n):
        row_sum = int(conf[t].sum())
        for p in range(n):
            if t != p and conf[t, p] > 0:
                pairs.append((int(conf[t, p]), t, p, row_sum))
    pairs.sort(reverse=True)
    out = []
    for cnt, t, p, row_sum in pairs[:top_k]:
        out.append({
            "true": chr(ord("A") + t),
            "pred": chr(ord("A") + p),
            "count": cnt,
            "pct_of_true": round(100.0 * cnt / max(row_sum, 1), 2),
        })
    return out


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr_ld, te_ld, out_dim = load_dataset(args.data_dir, args.batch_size, args.dev_batch_size)
    model = AllSpikingMemristorCSDPHubSNN(args, device, out_dim=out_dim)
    n_mem = sum(p.numel() for p in model.parameters() if p.requires_grad)

    start_ep = 1
    best = 0.0
    best_ep = 0
    history: list[dict[str, float | int]] = []

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.opt_hidden.load_state_dict(ckpt["opt_hidden"])
        model.opt_out.load_state_dict(ckpt["opt_out"])
        start_ep = int(ckpt["epoch"]) + 1
        best = float(ckpt.get("best", 0.0))
        best_ep = int(ckpt.get("best_ep", 0))
        history = list(ckpt.get("history", []))
        print(f"Resumed from {args.resume_ckpt} at epoch {start_ep} (best={best:.4f} @ ep {best_ep})", flush=True)

    amp_name = str(model.mm_dtype).replace("torch.", "")
    print(
        f"[EMNIST-Letters ({out_dim} cls)] AllSpikingMemristorCSDPHubSNN "
        f"(100% SPIKING LIFNode output, ZERO weight sharing, NO zscore, mm={amp_name}) | "
        f"t1={model.tile1.n_tiles}x({model.tile1.patch_dim}->{args.c1})->p{model.tile1.pool_hw} "
        f"t2={model.tile2.n_tiles}x({model.tile2.patch_dim}->{args.c2})->p{model.tile2.pool_hw} "
        f"tc={model.tile_coarse.n_tiles}x({model.tile_coarse.patch_dim}->{args.c_coarse}) "
        f"fc={args.hid_fc} | lif_out={model.total_ro_dim}->{out_dim} "
        f"(R_out={args.R_out}, v_base={args.out_v_base}, temp={args.out_temp}, v_thr={args.v_thr_out}) | "
        f"T={args.T} T_eval={args.T_eval} hard_neg={args.hard_neg_prob}@{args.hard_neg_temp} | "
        f"bs={args.batch_size} ({len(tr_ld)} b/ep) | memristors={n_mem / 1e6:.2f}M",
        flush=True,
    )

    t0 = time.time()
    last_conf: np.ndarray | None = None
    for ep in range(start_ep, args.epochs + 1):
        frac = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(args.epochs - 1, 1)))
        scale = args.eta_min_ratio + (1.0 - args.eta_min_ratio) * frac
        for pg in model.opt_hidden.param_groups:
            pg["lr"] = args.eta * scale
        for pg in model.opt_out.param_groups:
            pg["lr"] = args.eta_out * scale

        tr_acc, diag = train_epoch(model, tr_ld, device, args, ep=ep)
        want_conf = args.eval_confusion and (ep == args.epochs)
        te_acc, ev_diag, conf = evaluate(model, te_ld, device, return_confusion=want_conf)
        if conf is not None:
            last_conf = conf
        is_best = te_acc > best
        if is_best:
            best = te_acc
            best_ep = ep
        elapsed = time.time() - t0
        diag_str = (
            f" | r=({diag['r1']:.3f},{diag['r2']:.3f},{diag['rc']:.3f},{diag['rfc']:.3f}) "
            f"h=({diag['h1']:.2f},{diag['h2']:.2f},{diag['hc']:.2f},{diag['hfc']:.2f}) "
            f"zm=({diag['zm1']:.2f},{diag['zm2']:.2f},{diag['zmfc']:.2f}) "
            f"out(ry={ev_diag['ev_ry']:.3f},cmax={ev_diag['ev_cmax']:.1f},tie={ev_diag['ev_tie']:.3f},sat={ev_diag['ev_sat']:.3f})"
            if diag
            else ""
        )
        print(
            f"Epoch {ep:2d}/{args.epochs}  Train: {tr_acc:.4f}  Test: {te_acc:.4f}  "
            f"Best: {best:.4f} (ep {best_ep})  [{elapsed / 60:.2f}m]{diag_str}",
            flush=True,
        )
        history.append({"epoch": ep, "train": tr_acc, "test": te_acc, **diag, **ev_diag})

        if args.save_ckpt and (is_best or ep == args.epochs):
            ckpt_path = Path(args.save_ckpt)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": ep,
                    "best": best,
                    "best_ep": best_ep,
                    "model": model.state_dict(),
                    "opt_hidden": model.opt_hidden.state_dict(),
                    "opt_out": model.opt_out.state_dict(),
                    "history": history,
                    "config": vars(args),
                },
                ckpt_path,
            )

        if args.save_json:
            payload: dict[str, object] = {
                "config": vars(args),
                "memristors": n_mem,
                "best": best,
                "best_ep": best_ep,
                "history": history,
            }
            if last_conf is not None:
                per_class = {
                    chr(ord("A") + i): round(float(last_conf[i, i]) / max(int(last_conf[i].sum()), 1), 4)
                    for i in range(out_dim)
                }
                payload["per_class_acc"] = per_class
                payload["top_confusions"] = _format_top_confusions(last_conf)
            Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_json).write_text(json.dumps(payload, indent=2))

    if last_conf is not None:
        top_c = _format_top_confusions(last_conf, top_k=10)
        print("Top confusions (final epoch):", flush=True)
        for item in top_c:
            print(f"  {item['true']} -> {item['pred']}: {item['count']} ({item['pct_of_true']}%)", flush=True)

    print(f"FINAL Best: {best:.4f} at epoch {best_ep} in {(time.time() - t0) / 60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
