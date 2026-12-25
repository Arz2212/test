#!/usr/bin/env python3
"""100% Memristor-Native, 100% ALL-SPIKING Multi-Scale CSDP-Hub SNN (CIFAR-10).

Strict hardware & biological invariants (matching MNIST/KMNIST AllSpikingMemristorCSDPHubSNN):
1. ZERO convolutional weight sharing: EVERY synaptic weight is an independent physical
   memristor inside a tiled locally-connected mini-crossbar or dense crossbar array:
     - Stage 1 (tile1):       256 independent 5x5 mini-crossbars (in_ch*25 -> 64) + 2x2 binary OR-pooling (8x8)
     - Stage 2 (tile2):        64 independent 3x3 mini-crossbars (576 -> 80) on 8x8
     - Coarse branch (tc):     25 independent 11x11 mini-crossbars (in_ch*121 -> 32) on 32x32
     - Global crossbar (fc):    1 dense crossbar (5920 -> 2000)
     - Spiking output (lif_out): 1 dense crossbar (12016 -> 10) driving SpikingJelly LIFNode neurons!
   ALL synaptic conductances strictly bounded in [-1, 1] (lateral M hollow in [0, 1]).
2. 100% ALL-SPIKING FROM INPUT TO OUTPUT (NO linear classifier!):
   - Final layer uses SpikingJelly neuron.LIFNode(tau=100/3, v_threshold=0.055, v_reset=None)
     receiving crossbar current I_out = (ro_spk @ C_out + b_out) * R_out + out_v_base.
   - Inference strictly via argmax of output LIF spike counts (cnt_out).
   - Trained locally on clean (y=0) pass via rate softmax error on output spikes with local
     firing-rate homeostasis (max_out_rate=0.85 prevents LIF saturation).
3. 100% LOCAL learning under @torch.no_grad() (zero backpropagation / autograd).
4. Preserved Hub-Neuron logic 1-to-1 (1 hub neuron per layer, zmax updated ONLY during learn).
5. ZERO zscore / dataset statistics / global normalization.
6. Local hardware-plausible color spike encoding options (--color-mode):
   - rgb:          3 ch  [R, G, B]
   - opponent:     6 ch  pixel-wise 1x1 retinal opponent [L_on, L_off, RG+, RG-, BY+, BY-]
   - opponent_dog: 6 ch  3x3 local DoG luminance ON/OFF + pixel-wise [RG+, RG-, BY+, BY-]
   - opponent_8ch: 8 ch  pixel-wise [L_on, L_off, RG+, RG-, BY+, BY-] + 3x3 DoG [dL_on, dL_off]
   - opponent_lum: 6 ch  pixel-wise [L, 1-L, RG+, RG-, BY+, BY-] (no 0.5 deadzone)
   - rgb_onoff:    6 ch  pixel-wise [R, G, B, 1-R, 1-G, 1-B]
   - rgb_dog:      6 ch  per-channel 3x3 local DoG [dR+, dR-, dG+, dG-, dB+, dB-]
   - rgb_plus_dog: 9 ch  [R, G, B] + per-channel 3x3 DoG [dR+, dR-, dG+, dG-, dB+, dB-]
   - opp_dog_rgb:  9 ch  pixel-wise [R, G, B] + opponent_dog [dL_on, dL_off, RG+, RG-, BY+, BY-]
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


COLOR_CHANNELS: dict[str, int] = {
    "rgb": 3,
    "opponent": 6,
    "opponent_dog": 6,
    "opponent_8ch": 8,
    "opponent_lum": 6,
    "rgb_onoff": 6,
    "rgb_dog": 6,
    "rgb_plus_dog": 9,
    "opp_dog_rgb": 9,
}


def _local_blur(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Fixed local box/center-surround average (passive resistive grid model, zero params)."""
    pad = k // 2
    return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1)


def encode_color_rates(
    x_rgb: torch.Tensor,
    mode: str,
    alpha: float = 2.0,
    beta: float = 4.0,
    lum_gain: float = 2.0,
    dog_k: int = 3,
) -> torch.Tensor:
    """Convert (B, 3, 32, 32) RGB in [0, 1] into local spike-firing probabilities in [0, 1]."""
    if mode == "rgb":
        return x_rgb.clamp(0.0, 1.0)

    R = x_rgb[:, 0:1]
    G = x_rgb[:, 1:2]
    B = x_rgb[:, 2:3]

    if mode == "rgb_onoff":
        return torch.cat([x_rgb, 1.0 - x_rgb], dim=1).clamp(0.0, 1.0)

    if mode == "rgb_dog":
        diff = x_rgb - _local_blur(x_rgb, k=dog_k)
        pos = (beta * diff).clamp(0.0, 1.0)
        neg = (beta * (-diff)).clamp(0.0, 1.0)
        return torch.cat([pos, neg], dim=1)

    if mode == "rgb_plus_dog":
        diff = x_rgb - _local_blur(x_rgb, k=dog_k)
        pos = (beta * diff).clamp(0.0, 1.0)
        neg = (beta * (-diff)).clamp(0.0, 1.0)
        return torch.cat([x_rgb.clamp(0.0, 1.0), pos, neg], dim=1)

    L = (R + G + B) / 3.0
    Y = 0.5 * (R + G)
    rg_pos = (alpha * (R - G)).clamp(0.0, 1.0)
    rg_neg = (alpha * (G - R)).clamp(0.0, 1.0)
    by_pos = (alpha * (B - Y)).clamp(0.0, 1.0)
    by_neg = (alpha * (Y - B)).clamp(0.0, 1.0)

    if mode == "opponent":
        l_on = (lum_gain * (L - 0.5)).clamp(0.0, 1.0)
        l_off = (lum_gain * (0.5 - L)).clamp(0.0, 1.0)
        return torch.cat([l_on, l_off, rg_pos, rg_neg, by_pos, by_neg], dim=1)

    if mode == "opponent_lum":
        return torch.cat([L.clamp(0.0, 1.0), (1.0 - L).clamp(0.0, 1.0), rg_pos, rg_neg, by_pos, by_neg], dim=1)

    dL = L - _local_blur(L, k=dog_k)
    dl_on = (beta * dL).clamp(0.0, 1.0)
    dl_off = (beta * (-dL)).clamp(0.0, 1.0)

    if mode == "opponent_dog":
        return torch.cat([dl_on, dl_off, rg_pos, rg_neg, by_pos, by_neg], dim=1)

    if mode == "opponent_8ch":
        l_on = (lum_gain * (L - 0.5)).clamp(0.0, 1.0)
        l_off = (lum_gain * (0.5 - L)).clamp(0.0, 1.0)
        return torch.cat([l_on, l_off, dl_on, dl_off, rg_pos, rg_neg, by_pos, by_neg], dim=1)

    if mode == "opp_dog_rgb":
        return torch.cat([x_rgb.clamp(0.0, 1.0), dl_on, dl_off, rg_pos, rg_neg, by_pos, by_neg], dim=1)

    raise ValueError(f"Unknown color mode: {mode}")


def nn_param(*shape: int, bound: float = 1.0) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.empty(*shape))
    torch.nn.init.uniform_(p, -bound, bound)
    return p


def uniform_neg_labels(y_onehot: torch.Tensor, out_dim: int = 10) -> torch.Tensor:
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
        self.register_buffer("m_hollow", (1.0 - torch.eye(out_ch, device=device)).unsqueeze(0))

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

    def clamp_weights(self) -> None:
        wb = self.args.weight_bound
        self.W.data.clamp_(-wb, wb)
        self.M.data.mul_(self.m_hollow)
        self.M.data.clamp_(0.0, wb)
        self.Vy.data.clamp_(-wb, wb)

    def step(
        self,
        x_img: torch.Tensor,
        z_prev: torch.Tensor,
        tr: torch.Tensor,
        hub: torch.Tensor | None,
        y: torch.Tensor | None,
        mask: torch.Tensor | None,
        learn: bool,
        collect_diag: bool,
        d: float,
        decay_hub: float,
        use_amp: bool,
        amp_dtype: torch.dtype,
    ):
        B = x_img.shape[0]
        L = self.n_tiles
        C = self.out_ch

        x_p = F.unfold(
            x_img,
            kernel_size=self.kernel_size,
            padding=self.padding,
            stride=self.stride,
        ).permute(2, 0, 1).contiguous()

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            I = torch.bmm(x_p, self.W) * self.args.R_m - torch.bmm(z_prev, self.M) * self.args.inh_R_tile
            if y is not None:
                y_l = y.unsqueeze(0).expand(L, B, -1)
                I = I + torch.bmm(y_l, self.Vy) * self.args.R_y

        z = self.lif(I.float())
        tr = tr + d * (z - tr)

        h_spk_val = 0.0
        if learn or collect_diag:
            z_flat = z.permute(1, 0, 2).reshape(B, self.n_units)
            h_spk = self.hub_lif(self.hub_fc(z_flat))
            hub = hub + decay_hub * (-hub + h_spk.float())
            if collect_diag:
                h_spk_val = h_spk.float().mean().item()
            if learn:
                torch.maximum(self.zmax, hub.max(), out=self.zmax)
                factor = (hub / self.zmax) ** self.args.hub_power - mask
                mod = factor.unsqueeze(0) * tr
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    gW = torch.bmm(x_p.transpose(1, 2), mod * self.args.R_m)
                    gM = torch.bmm(z_prev.transpose(1, 2), mod * self.args.inh_R_tile)
                    y_l = y.unsqueeze(0).expand(L, B, -1)
                    gVy = torch.bmm(y_l.transpose(1, 2), mod * self.args.R_y)
                self.W.grad = gW.float()
                self.M.grad = gM.float()
                self.Vy.grad = gVy.float()

        z_img = z.permute(1, 2, 0).reshape(B, C, self.out_hw, self.out_hw)
        p_img = F.max_pool2d(z_img, self.pool_size, self.pool_size) if self.pool_size > 1 else z_img
        return z, p_img, tr, hub, h_spk_val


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

    def clamp_weights(self) -> None:
        wb = self.args.weight_bound
        self.W.data.clamp_(-wb, wb)
        self.M.data.fill_diagonal_(0.0)
        self.M.data.clamp_(0.0, wb)
        self.Vy.data.clamp_(-wb, wb)

    def step(
        self,
        x_in: torch.Tensor,
        z_prev: torch.Tensor,
        tr: torch.Tensor,
        hub: torch.Tensor | None,
        y: torch.Tensor | None,
        mask: torch.Tensor | None,
        learn: bool,
        collect_diag: bool,
        d: float,
        decay_hub: float,
        use_amp: bool,
        amp_dtype: torch.dtype,
    ):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            I = (x_in @ self.W) * self.args.R_m - (z_prev @ self.M) * self.args.inh_R_fc
            if y is not None:
                I = I + (y @ self.Vy) * self.args.R_y

        z = self.lif(I.float())
        tr = tr + d * (z - tr)

        h_spk_val = 0.0
        if learn or collect_diag:
            h_spk = self.hub_lif(self.hub_fc(z))
            hub = hub + decay_hub * (-hub + h_spk.float())
            if collect_diag:
                h_spk_val = h_spk.float().mean().item()
            if learn:
                torch.maximum(self.zmax, hub.max(), out=self.zmax)
                factor = (hub / self.zmax) ** self.args.hub_power - mask
                mod = factor * tr
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    gW = x_in.T @ (mod * self.args.R_m)
                    gM = z_prev.T @ (mod * self.args.inh_R_fc)
                    gVy = y.T @ (mod * self.args.R_y)
                self.W.grad = gW.float()
                self.M.grad = gM.float()
                self.Vy.grad = gVy.float()

        return z, tr, hub, h_spk_val


class CIFAR10AllSpikingMemristorCSDPHubSNN(torch.nn.Module):
    """100% ALL-SPIKING Memristor-Native Multi-Scale CSDP-Hub SNN for 32x32 Color Images."""

    def __init__(self, args: argparse.Namespace, device: torch.device):
        super().__init__()
        self.args = args
        self.device = device
        self.out_dim = 10
        self.in_ch = COLOR_CHANNELS[args.color_mode]

        if device.type == "cuda":
            self.amp_dtype = (
                torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
            )
        else:
            self.amp_dtype = torch.float32

        self.tile1 = TiledCrossbarCSDPLayer(
            in_ch=self.in_ch,
            out_ch=args.c1,
            in_hw=32,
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
            in_ch=self.in_ch,
            out_ch=args.c_coarse,
            in_hw=32,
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
    def simulate(
        self,
        x_rgb: torch.Tensor,
        y: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        learn_hidden: bool = False,
        collect_diag: bool = False,
        T_override: int | None = None,
    ) -> dict[str, torch.Tensor | float]:
        args = self.args
        T_steps = T_override if T_override is not None else args.T
        B = x_rgb.shape[0]
        dv = self.device
        x_rates = encode_color_rates(
            x_rgb,
            mode=args.color_mode,
            alpha=args.color_alpha,
            beta=args.dog_beta,
            lum_gain=args.lum_gain,
            dog_k=args.dog_k,
        )
        use_amp = args.amp and dv.type == "cuda"
        amp_dtype = self.amp_dtype

        functional.reset_net(self.tile1.lif)
        functional.reset_net(self.tile2.lif)
        functional.reset_net(self.tile_coarse.lif)
        functional.reset_net(self.fc.lif)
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

        z1_prev = torch.zeros(self.tile1.n_tiles, B, self.tile1.out_ch, device=dv)
        tr1 = torch.zeros_like(z1_prev)
        z2_prev = torch.zeros(self.tile2.n_tiles, B, self.tile2.out_ch, device=dv)
        tr2 = torch.zeros_like(z2_prev)
        zc_prev = torch.zeros(self.tile_coarse.n_tiles, B, self.tile_coarse.out_ch, device=dv)
        trc = torch.zeros_like(zc_prev)
        zfc_prev = torch.zeros(B, self.fc.hid_dim, device=dv)
        tr_fc = torch.zeros_like(zfc_prev)

        cnt_ro = torch.zeros(B, self.total_ro_dim, device=dv)
        cnt_out = torch.zeros(B, self.out_dim, device=dv)

        d = args.dt / args.tau_tr
        decay_hub = 1.0 / args.tau_hub
        r1_sum = r2_sum = rc_sum = rfc_sum = ry_sum = 0.0
        h1_sum = h2_sum = hc_sum = hfc_sum = 0.0

        for _ in range(T_steps):
            z0_img = (torch.rand_like(x_rates) < x_rates).float()

            z1, p1_img, tr1, hub1, h1_v = self.tile1.step(
                z0_img, z1_prev, tr1, hub1, y, mask,
                learn_hidden, collect_diag, d, decay_hub, use_amp, amp_dtype,
            )
            p1_flat = p1_img.reshape(B, -1)

            z2, p2_img, tr2, hub2, h2_v = self.tile2.step(
                p1_img, z2_prev, tr2, hub2, y, mask,
                learn_hidden, collect_diag, d, decay_hub, use_amp, amp_dtype,
            )
            p2_flat = p2_img.reshape(B, -1)

            zc, pc_img, trc, hub_c, hc_v = self.tile_coarse.step(
                z0_img, zc_prev, trc, hub_c, y, mask,
                learn_hidden, collect_diag, d, decay_hub, use_amp, amp_dtype,
            )
            pc_flat = pc_img.reshape(B, -1)

            fc_in = torch.cat([p2_flat, pc_flat], dim=1)
            zfc, tr_fc, hub_fc, hfc_v = self.fc.step(
                fc_in, zfc_prev, tr_fc, hub_fc, y, mask,
                learn_hidden, collect_diag, d, decay_hub, use_amp, amp_dtype,
            )

            if learn_hidden:
                self.opt_hidden.step()
                self.tile1.clamp_weights()
                self.tile2.clamp_weights()
                self.tile_coarse.clamp_weights()
                self.fc.clamp_weights()

            ro_spk = torch.cat([p1_flat, p2_flat, pc_flat, zfc], dim=1)
            cnt_ro = cnt_ro + ro_spk

            # 100% SPIKING OUTPUT LAYER (SpikingJelly LIFNode!)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                I_out = (ro_spk @ self.C_out + self.b_out) * args.R_out + args.out_v_base
            zy = self.lif_out(I_out.float())
            cnt_out = cnt_out + zy

            if collect_diag:
                r1_sum += z1.mean().item()
                r2_sum += z2.mean().item()
                rc_sum += zc.mean().item()
                rfc_sum += zfc.mean().item()
                ry_sum += zy.mean().item()
                h1_sum += h1_v
                h2_sum += h2_v
                hc_sum += hc_v
                hfc_sum += hfc_v

            z1_prev, z2_prev, zc_prev, zfc_prev = z1, z2, zc, zfc

        y_hat = F.softmax(cnt_out / T_steps, dim=1)
        res: dict[str, torch.Tensor | float] = {
            "y_hat": y_hat,
            "cnt_out": cnt_out,
            "cnt_ro": cnt_ro,
        }
        if collect_diag:
            max_cnt = cnt_out.max(dim=1).values
            tie_rate = ((cnt_out == max_cnt.unsqueeze(1)).sum(dim=1) > 1).float().mean().item()
            sat_rate = (cnt_out >= T_steps - 0.5).float().mean().item()
            res.update({
                "r1": r1_sum / T_steps,
                "r2": r2_sum / T_steps,
                "rc": rc_sum / T_steps,
                "rfc": rfc_sum / T_steps,
                "ry": ry_sum / T_steps,
                "h1": h1_sum / T_steps,
                "h2": h2_sum / T_steps,
                "hc": hc_sum / T_steps,
                "hfc": hfc_sum / T_steps,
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
    def predict(self, x_rgb: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        res = self.simulate(x_rgb, learn_hidden=False, collect_diag=True, T_override=self.args.T_eval)
        return res["y_hat"], {
            "tie": float(res["tie"]),
            "sat": float(res["sat"]),
            "cmax": float(res["cmax"]),
            "ry": float(res["ry"]),
        }


@torch.no_grad()
def evaluate(
    model: CIFAR10AllSpikingMemristorCSDPHubSNN, loader: DataLoader, device: torch.device
) -> tuple[float, dict[str, float]]:
    correct = total = 0
    tie_s = sat_s = cmax_s = ry_s = 0.0
    n_b = 0
    for xb, yb in loader:
        y_hat, ed = model.predict(xb.to(device))
        correct += (y_hat.argmax(dim=1) == yb.argmax(dim=1).to(device)).sum().item()
        total += xb.shape[0]
        tie_s += ed["tie"]
        sat_s += ed["sat"]
        cmax_s += ed["cmax"]
        ry_s += ed["ry"]
        n_b += 1
    return correct / max(total, 1), {
        "ev_tie": tie_s / max(n_b, 1),
        "ev_sat": sat_s / max(n_b, 1),
        "ev_cmax": cmax_s / max(n_b, 1),
        "ev_ry": ry_s / max(n_b, 1),
    }


@torch.no_grad()
def train_epoch(
    model: CIFAR10AllSpikingMemristorCSDPHubSNN,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[float, dict[str, float]]:
    correct = total = 0
    diag: dict[str, float] = {}
    n_batches = len(loader)
    for i, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(device), yb.float().to(device)
        B = xb.shape[0]

        if args.hard_neg_prob > 0.0:
            res_hn = model.simulate(xb, learn_hidden=False, T_override=min(20, args.T))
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
            X_cat, y=Y_cat, mask=mask, learn_hidden=True, collect_diag=is_last
        )
        if is_last:
            for k in ("r1", "r2", "rc", "rfc", "h1", "h2", "hc", "hfc"):
                diag[k] = float(pos_res[k])

        # 2) Clean (y=0) pass + local update on 100% SPIKING lif_out crossbar
        out_res = model.simulate(xb, learn_hidden=False)
        y_hat = model.update_spiking_out(out_res["cnt_ro"], out_res["cnt_out"], yb)

        correct += (y_hat.argmax(dim=1) == yb.argmax(dim=1)).sum().item()
        total += B

    return correct / max(total, 1), diag


def load_dataset(
    data_dir: str, batch_size: int, dev_batch_size: int
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    p = Path(data_dir).expanduser()
    X_tr = torch.from_numpy(np.load(p / "trainX.npy")).float()
    Y_tr = torch.from_numpy(np.load(p / "trainY.npy")).float()
    X_te = torch.from_numpy(np.load(p / "testX.npy")).float()
    Y_te = torch.from_numpy(np.load(p / "testY.npy")).float()
    if X_tr.ndim == 2:
        X_tr = X_tr.view(-1, 3, 32, 32)
        X_te = X_te.view(-1, 3, 32, 32)
    tr_ld = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True, drop_last=True)
    te_ld = DataLoader(TensorDataset(X_te, Y_te), batch_size=dev_batch_size, shuffle=False, drop_last=False)
    return tr_ld, te_ld, X_tr[:2000]


def parse_args() -> argparse.Namespace:
    default_data = str(Path(__file__).resolve().parents[2] / "data" / "cifar10")
    p = argparse.ArgumentParser(description="100% ALL-SPIKING Memristor-Native CSDP-Hub SNN (CIFAR-10)")
    p.add_argument("--data-dir", default=default_data)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--dev-batch-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Color spike encoding (100% local, zero dataset stats)
    p.add_argument("--color-mode", default="opponent", choices=list(COLOR_CHANNELS.keys()))
    p.add_argument("--color-alpha", type=float, default=3.0, help="Gain for R-G and B-Y opponent channels")
    p.add_argument("--dog-beta", type=float, default=4.0, help="Gain for 3x3 local DoG channels")
    p.add_argument("--lum-gain", type=float, default=2.0, help="Gain for pixel-wise L-0.5 ON/OFF channels")
    p.add_argument("--dog-k", type=int, default=3, help="Local surround window size for DoG (3 or 5)")

    # Architecture (ZERO weight sharing, 32x32)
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
    p.add_argument("--pad-coarse", type=int, default=1)
    p.add_argument("--hid-fc", type=int, default=2000)

    # SNN dynamics + 100% spiking LIFNode output
    p.add_argument("--T", type=int, default=30)
    p.add_argument("--T-eval", type=int, default=100)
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
    p.add_argument("--inh-R-fc", type=float, default=0.01)
    p.add_argument("--tile-init-scale", type=float, default=0.5)
    p.add_argument("--fc-init-scale", type=float, default=1.0)

    # Local plasticity & schedules
    p.add_argument("--eta", type=float, default=0.002)
    p.add_argument("--eta-out", type=float, default=0.004)
    p.add_argument("--eta-min-ratio", type=float, default=0.03)
    p.add_argument("--wd-out", type=float, default=1e-4)
    p.add_argument("--weight-bound", type=float, default=1.0)
    p.add_argument("--hard-neg-prob", type=float, default=0.5)
    p.add_argument("--hard-neg-temp", type=float, default=2.0)

    # Preserved Hub-Neuron parameters (scaled for 16x16 tile1 & 8x8 tile2 on 32x32)
    p.add_argument("--tau-m-hab", type=float, default=4.87563)
    p.add_argument("--v-thr-hab", type=float, default=0.249441)
    p.add_argument("--tau-hub", type=float, default=4.39997)
    p.add_argument("--hub-power", type=float, default=1.20313)
    p.add_argument("--hub-w-t1", type=float, default=0.0023)
    p.add_argument("--hub-w-t2", type=float, default=0.0050)
    p.add_argument("--hub-w-coarse", type=float, default=0.015)
    p.add_argument("--hub-w-fc", type=float, default=0.038)

    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--diag", action="store_true", default=True)
    p.add_argument("--save-json", default="")
    p.add_argument("--save-ckpt", default="")
    p.add_argument("--resume-ckpt", default="")
    return p.parse_args()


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

    tr_ld, te_ld, sample_x = load_dataset(args.data_dir, args.batch_size, args.dev_batch_size)
    with torch.no_grad():
        sample_rates = encode_color_rates(
            sample_x,
            mode=args.color_mode,
            alpha=args.color_alpha,
            beta=args.dog_beta,
            lum_gain=args.lum_gain,
            dog_k=args.dog_k,
        )
        ch_means = [round(float(v), 3) for v in sample_rates.mean(dim=(0, 2, 3)).tolist()]
        mean_density = float(sample_rates.mean().item())

    model = CIFAR10AllSpikingMemristorCSDPHubSNN(args, device)
    n_mem = sum(p.numel() for p in model.parameters() if p.requires_grad)

    start_ep = 1
    best = 0.0
    best_ep = 0
    history: list[dict] = []
    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.opt_hidden.load_state_dict(ckpt["opt_hidden"])
        model.opt_out.load_state_dict(ckpt["opt_out"])
        start_ep = int(ckpt["epoch"]) + 1
        best = float(ckpt["best"])
        best_ep = int(ckpt["best_ep"])
        history = list(ckpt["history"])
        print(f"[RESUME] Loaded {args.resume_ckpt} at epoch {start_ep - 1}, best={best:.4f}", flush=True)

    print(
        f"[CIFAR-10] AllSpikingMemristorCSDPHubSNN (100% SPIKING LIFNode output, ZERO weight sharing, NO zscore, ZERO aug) | "
        f"color={args.color_mode}({model.in_ch}ch, alpha={args.color_alpha}, beta={args.dog_beta}, lum={args.lum_gain}, k={args.dog_k}) "
        f"ch_means={ch_means} (avg={mean_density:.3f}) | "
        f"t1={model.tile1.n_tiles}x({model.tile1.patch_dim}->{args.c1})->p{model.tile1.pool_hw} "
        f"t2={model.tile2.n_tiles}x({model.tile2.patch_dim}->{args.c2})->p{model.tile2.pool_hw} "
        f"tc={model.tile_coarse.n_tiles}x({model.tile_coarse.patch_dim}->{args.c_coarse}) "
        f"fc={args.hid_fc} | lif_out={model.total_ro_dim}->10 (R_out={args.R_out}, v_thr={args.v_thr_out}) | "
        f"hub_w=({args.hub_w_t1},{args.hub_w_t2},{args.hub_w_coarse},{args.hub_w_fc}) | "
        f"T={args.T} T_eval={args.T_eval} hard_neg={args.hard_neg_prob} amp={model.amp_dtype} | "
        f"memristors={n_mem/1e6:.2f}M",
        flush=True,
    )

    t0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        frac = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(args.epochs - 1, 1)))
        scale = args.eta_min_ratio + (1.0 - args.eta_min_ratio) * frac
        for pg in model.opt_hidden.param_groups:
            pg["lr"] = args.eta * scale
        for pg in model.opt_out.param_groups:
            pg["lr"] = args.eta_out * scale

        tr_acc, diag = train_epoch(model, tr_ld, device, args)
        te_acc, ev_diag = evaluate(model, te_ld, device)
        if te_acc > best:
            best = te_acc
            best_ep = ep
        elapsed = time.time() - t0
        diag_str = (
            f" | r=({diag['r1']:.3f},{diag['r2']:.3f},{diag['rc']:.3f},{diag['rfc']:.3f}) "
            f"h=({diag['h1']:.2f},{diag['h2']:.2f},{diag['hc']:.2f},{diag['hfc']:.2f}) "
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
        if args.save_json:
            Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_json).write_text(
                json.dumps(
                    {
                        "config": vars(args),
                        "in_ch": model.in_ch,
                        "ch_means": ch_means,
                        "mean_density": mean_density,
                        "memristors": n_mem,
                        "best": best,
                        "best_ep": best_ep,
                        "history": history,
                    },
                    indent=2,
                )
            )
        if args.save_ckpt:
            Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": ep,
                    "best": best,
                    "best_ep": best_ep,
                    "history": history,
                    "model": model.state_dict(),
                    "opt_hidden": model.opt_hidden.state_dict(),
                    "opt_out": model.opt_out.state_dict(),
                },
                args.save_ckpt,
            )

    print(f"FINAL Best: {best:.4f} at epoch {best_ep} in {(time.time() - t0) / 60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
