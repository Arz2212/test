> [!IMPORTANT]
> **Обновлено 2026-12-02:** Полная актуальная версия контекста, включающая все эксперименты, абляции стандартной FC `5000×1000`, расширенный каталог неудачных попыток/багов (включая ловушку BF16 на Tesla T4) и идеи упрощения чипа (`Adam`, `softmax`, провода `Vy`, `unsupervised CSDP`), находится в новом файле **[`AI_AGENT_FULL_CONTEXT.md`](./AI_AGENT_FULL_CONTEXT.md)**. Читай в первую очередь его!

# AI Agent Full Context & Project Handoff (`AI_HANDOFF.md`)

> **Purpose of this file:** Complete, self-contained technical & scientific memory transfer for a fresh AI agent running on a new server. Read this file first before making any changes or launching experiments.
>
> **Repository:** `https://github.com/Arz2212/test`
> **Canonical Active Branch:** `memristor-spiking-out-csdp`
> **User language:** Russian (always respond concisely in Russian unless asked otherwise).
> **Last verified state:** All targets beaten on both MNIST and KMNIST using a **100% all-spiking, 100% local, zero-weight-sharing memristor-native CSDP-Hub SNN**. Zero Colab sessions currently running.

---

## 1. Repository Branch Map & Verified Benchmarks

Do **NOT** overwrite historical branches (`main`, `local-hub-csdp-opt`, `memristor-native-csdp`). Continue from `memristor-spiking-out-csdp` (or branch off it for new paper experiments).

| Branch | Head Commit | Architecture / Key Property | MNIST (30 ep) | KMNIST (30 ep) | CIFAR-10 (30 ep) | Chip-Transferable? |
|---|---|---|---:|---:|---:|---|
| **JAX Paper Reference** (`Ororbia 2024, Science Advances`, Table 13) | submodule `ea5ea98` | FC `5000×1000` CSDP (`SLIFCell` output, `ngc-learn`) | `97.46%` | `91.14%` | — | Reference target |
| `main` | `2314835` | Original PyTorch + SpikingJelly Hub-Neuron CSDP (`5000×1000` FC) | `95.56%` (spiking) / `96.98%` (zscore linear) | `87.06%` | — | Baseline |
| `local-hub-csdp-opt` | `3502cb4` | Local Conv+FC CSDP-Hub SNN (**uses CNN weight sharing + zscore**) | `98.73%` | `93.43%` | `55.63%` (3 RGB neurons/px) | **NO** (CNN weight sharing cannot be trained on-chip on memristors) |
| `memristor-native-csdp` | `c1e3637` | Multi-scale tiled mini-crossbars (`17.54M`), **ZERO weight sharing, ZERO `zscore`**, linear crossbar readout `C_out` (`rates @ C_out + b_out`) | `98.65%` | `91.71%` | — | Partially (readout was non-spiking linear classifier; user rejected linear readout) |
| **`memristor-spiking-out-csdp` (CURRENT CANONICAL)** | **`5327da0`+** | **100% ALL-SPIKING (`SpikingJelly` `LIFNode` in EVERY layer including output!)**, multi-scale tiled mini-crossbars (`17.54M`), **ZERO weight sharing, ZERO `zscore`, ZERO backprop, ZERO augmentation** | **`98.67%`** (ep 29; ep 30: `98.66%`) | **`91.38%`** (ep 30) | — | **YES** (inference 100% chip-ready; for autonomous on-chip training, see Section 7: replace Adam → pulse-SGD & test RRAM non-idealities) |

---

## 2. Non-Negotiable User Constraints & Design Invariants

Never violate any of these unless the user explicitly relaxes them:

1. **ZERO convolutional weight sharing:** Every synaptic weight MUST be an independent physical memristor conductance (no `nn.Conv2d` gradient averaging across spatial positions). Spatial feature extraction is done strictly via **locally-connected tiled mini-crossbars (`TiledCrossbarCSDPLayer`)**, where tile `l` owns its own independent `W[l]`, `M[l]`, `Vy[l]` updated via `torch.bmm`.
2. **100% LOCAL learning (`@torch.no_grad()`):** Zero backpropagation, zero `loss.backward()`, zero autograd graphs across layers. Every memristor conductance updates solely from its local pre-synaptic input wire and local post-synaptic modulated trace/error.
3. **100% ALL-SPIKING FROM INPUT TO OUTPUT (including final layer!):**
   - **NO linear classifier** at the output!
   - Final layer MUST be spiking `SpikingJelly` `neuron.LIFNode` (like JAX `SLIFCell zy`), and classification MUST be purely from output spike counts `F.softmax(cnt_out / T_eval, dim=1)` (`argmax(cnt_out)`).
4. **Preserve Hub-Neuron logic 1-to-1:**
   - Each hidden layer has a frozen constant-weight summation bus `hub_fc` (`requires_grad=False`, constant `hub_w`) → `hub_lif` (`tau_m_hab=4.87563, v_thr_hab=0.249441, v_reset=0.0`) → `hub` trace (`tau_hub=4.39997`) → local modulator:
     $$\text{mod} = \left(\left(\frac{\text{hub}}{z_{\max}}\right)^{1.20313} - \text{phase}\right) \cdot \text{tr}$$
   - `zmax` MUST NOT mutate during `evaluate()` (only update `zmax` when `learn=True`).
5. **ZERO `zscore` / global-std layer normalization.**
6. **Physical conductance bounds on ALL memristors:** Every `W`, `Vy`, `C_out`, `b_out` clamped in `[-1.0, 1.0]`; lateral inhibitory `M` is hollow (`diag = 0`) and clamped in `[0.0, 1.0]`.
7. **ZERO data augmentation** on MNIST/KMNIST (apples-to-apples comparison with Ororbia 2024 JAX paper).
8. **Current user allowance:** `torch.optim.Adam`, `spikingjelly`, and `softmax` over the 10 output spike rates are explicitly approved for the current milestone (*"пока оставь адам и софтмакс"*). Replacing `Adam` with hardware-native SGD/pulse-update is the #1 planned next step for the scientific paper.

---

## 3. Exact Files in `memristor-spiking-out-csdp`

- **Final standalone 100% all-spiking solvers (identical model, only default `--data-dir` differs):**
  - `mnist/code/mnist_solver_memristor_spiking_hub.py`
  - `kmnist/code/kmnist_solver_memristor_spiking_hub.py`
- **Experimental ablation harness (supports `jax_dmu`, `jax_sm_online`, `jax_sm_rate`, `soft_reset`, `max_out_rate`, etc.):**
  - `experiments/memristor_spiking_out_hub.py`
- **Full report & 2-page vector architecture diagram:**
  - `results_memristor_spiking_hub.md`
  - `memristor_spiking_architecture.pdf` (Page 1: full spike-flow diagram; Page 2: physical mini-crossbar layout, Hub Neuron, and 3-step local training cycle)
- **All verified experiment logs & per-epoch JSON histories (`experiments/results_spk/`):**
  - `mnist_allspiking_final_30ep.json` & `.log` — Final 17.54M model on MNIST: **98.67%** (ep 29; ep 30: `98.66%`; **97.48% already on Epoch 1!**)
  - `kmnist_allspiking_win_30ep.json` & `.log` — Final 17.54M model on KMNIST: **91.38%** (ep 30; last 7 consecutive epochs all `>= 91.21%`)
  - `mnist_allspiking_2stage_30ep.json` & `.log` — Compact 9.41M 2-stage model on MNIST: **98.23%** (ep 25)
  - `spk1..spk4`, `spka..spkd` — 5-epoch output-layer physics ablations on MNIST
- **Dataset downloaders (NOTE CLI FLAG IS `--out-dir`, NOT `--data-dir`!):**
  - `mnist/code/download_mnist.py` (`python3 download_mnist.py --out-dir /path/to/mnist`)
  - `kmnist/code/download_kmnist.py` (`python3 download_kmnist.py --out-dir /path/to/kmnist`)
  - Saved `.npy` format: `trainX.npy (60000, 784) float32 [0,1]`, `trainY.npy (60000, 10) float32 one-hot`, `testX.npy (10000, 784)`, `testY.npy (10000, 10)`.
- **Original JAX paper submodule:** `contrastive-signal-dependent-plasticity/` (init with `git submodule update --init --depth 1`).

---

## 4. Exact Architecture & Physics of the Winning Model (`AllSpikingMemristorCSDPHubSNN`)

### 4.1 Layer Topology (`17.54M` independent physical memristors)

1. **Input:** `28×28` image → Poisson binary spikes `z0 = (rand < x).float() ∈ {0, 1}`.
2. **Branch 1 — Fine-to-Mid Hierarchy:**
   - **`tile1` (`TiledCrossbarCSDPLayer`):** `k1=5, s1=2, pad1=2` → `14×14 = 196` independent mini-crossbars (`25 → 64` LIF neurons each), `W: (196, 25, 64)`, `M: (196, 64, 64)`, `Vy: (196, 10, 64)` (`1.24M` memristors). Layer Hub Neuron `hub_w_t1 = 0.003` (`h1 ≈ 0.65–0.66`).
   - **Hardware 2×2 Binary OR-Pooling:** `F.max_pool2d(z_img, 2, 2)` on binary `{0, 1}` spikes = 4-input logical OR gate → `7×7×64 = 3136` binary spikes.
   - **`tile2` (`TiledCrossbarCSDPLayer`):** `k2=3, s2=1, pad2=1` → `7×7 = 49` independent mini-crossbars (`576 → 80` LIF neurons each), `W: (49, 576, 80)`, `M: (49, 80, 80)`, `Vy: (49, 10, 80)` (`2.61M` memristors). Layer Hub Neuron `hub_w_t2 = 0.0065` (`h2 ≈ 0.67–0.69`). Output: `7×7×80 = 3920` spikes.
3. **Branch 2 — Parallel Coarse Receptive Fields:**
   - **`tile_coarse` (`TiledCrossbarCSDPLayer`):** `k=11, s=5, pad=2, p=1` → `5×5 = 25` independent mini-crossbars (`121 → 32` LIF neurons each), `W: (25, 121, 32)`, `M: (25, 32, 32)`, `Vy: (25, 10, 32)` (`0.13M` memristors). Layer Hub Neuron `hub_w_coarse = 0.015`. Output: `5×5×32 = 800` spikes.
4. **Global Associative Crossbar (`fc`, `FCCrossbarCSDPLayer`):**
   - Input: `concat(tile2, tile_coarse) = 3920 + 800 = 4720` spikes → `2000` LIF neurons (`W: 4720×2000`, `M: 2000×2000`, `Vy: 10×2000`, `13.46M` memristors). Layer Hub Neuron `hub_w_fc = 0.038` (`hfc ≈ 0.64–0.66`).
5. **Multi-Scale Spiking Readout Bus:**
   - `ro_spk = concat(tile1_pool[3136], tile2[3920], tile_coarse[800], fc[2000])` = `9856` binary spikes `{0, 1}`.
6. **100% Spiking Output Layer (`lif_out`):**
   - Crossbar `C_out: (9856, 10)` + `b_out: (10,)` (`0.10M` memristors, clamped to `[-1, 1]`).
   - Neurons: `neuron.LIFNode(tau=100.0/3.0, v_threshold=0.055, v_reset=None)` (SpikingJelly soft reset `v = v - v_thr`).
   - Current: `I_out = (ro_spk @ C_out + b_out) * R_out + out_v_base`, with `R_out = 0.06`, `out_v_base = 0.917`.

### 4.2 CRITICAL SpikingJelly `LIFNode` Output Physics (DO NOT BREAK!)

Why those exact numbers (`R_out = 0.06`, `out_v_base = 0.917`, `out_temp = 0.033`, `v_reset = None`, `max_out_rate = 0.85`) work:
- In SpikingJelly, `neuron.LIFNode(tau=33.33, decay_input=True)` (default) updates membrane voltage as:
  $$v(t) = \left(1 - \frac{1}{\tau}\right)v(t-1) + \frac{1}{\tau} I(t)$$
  Notice `I(t)` is **divided by `tau = 33.33`!** Thus the saturation current for `v_thr = 0.055` is $I_{\text{sat}} = v_{\text{thr}} \cdot \tau = 0.055 \times 33.33 = 1.833$.
- Setting `out_v_base = 0.917` ($= 0.5 \cdot I_{\text{sat}}$) places all 10 output `LIFNode` neurons at a **50% tonic resting rate** when `C_out = 0`, eliminating the dead zero-gradient zone for negative currents AND the ceiling saturation zone for positive currents.
- With `R_out = 0.06` and soft reset (`v_reset = None`), the steady-state firing rate is linear across synaptic currents `[-15, +15]`:
  $$r_k = \frac{\text{cnt}_{\text{out}, k}}{T} \approx \text{clip}\!\left(0.50 + \frac{(\text{rates}_{\text{ro}} \cdot C_{\text{out}} + b_{\text{out}})_k}{30.55},\; 0,\; 1\right)$$
  so `out_temp = 1 / 30.55 ≈ 0.033` matches `softmax(r_k / 0.033)` directly to the synaptic current without ever exposing logits!
- **Local Firing-Rate Homeostasis (`max_out_rate = 0.85`):** During `update_spiking_out`, if `rates_out[b, k] >= 0.85` and `err[b, k] < 0` (trying to potentiate an already-high-rate neuron), we mask `err[b, k] = 0`. Without this, over 30 epochs `lif_out` drifts to `99.9/100` saturation (`sat → 0.10`, `tie → 0.035`), collapsing test accuracy by ~2%. With homeostasis, across all 30 epochs: `cmax ≈ 74–83 / 100`, `sat ≈ 0.003–0.005`, `tie ≈ 0.002–0.013`.

### 4.3 Exact 3-Step Local Training Cycle (`train_epoch`)

All steps run under `@torch.no_grad()` (`batch_size = 500`, `epochs = 30`, cosine LR decay `1.0 → 0.03`):
1. **Hard-Negative Mining (`hard_neg_prob = 0.5`, `T = 20`):** Forward pass with `y = 0`, no learning → sample confusing wrong class `yn` from `softmax(cnt_out / 2.0)` with 50% probability (else uniform wrong class). Pure `+0.61%` gain on KMNIST with zero augmentation!
2. **Hidden Crossbar Local CSDP (`T = 30`):** Concatenate `[xb, xb]`, `[yb, yn]`, `mask = [1, 0]`. At each step `t = 1..30`, each hidden layer (`tile1`, `tile2`, `tile_coarse`, `fc`) computes local `gW, gM, gVy` via its own Hub Neuron, steps `opt_hidden` (`eta = 0.002`), and clamps weights (`W, Vy ∈ [-1, 1]`, hollow `M ∈ [0, 1]`). `C_out` is **NOT** updated here (prevents label-leakage overfitting).
3. **Clean-Pass Spiking Output Update (`T = 30`, `y = 0`):** Forward pass on `xb` with `y = 0` and hidden weights frozen → compute `rates_ro = cnt_ro / 30`, `rates_out = cnt_out / 30` → `probs = softmax(rates_out / 0.033)` → `err = (probs - yb) / B` → apply local homeostasis (`rates_out >= 0.85`) → `C_out.grad = rates_ro.T @ err + 1e-4 * C_out`, `b_out.grad = err.sum(0)` → step `opt_out` (`eta_out = 0.004`) → clamp `C_out, b_out ∈ [-1, 1]`.
4. **Evaluation (`T_eval = 100`, `y = 0`):** Pure spike-count classification `F.softmax(cnt_out / 100, dim=1)`.

---

## 5. Proven Pitfalls & Dead Ends (DO NOT REPEAT!)

| What failed | Why it failed | What to do instead |
|---|---|---|
| Per-tile Hub Neuron (`--hub-mode tile`) | Dropped MNIST 5-ep from `97.89%` → `95.71%`; dark border tiles never spike (`h=0`), active tiles spike 8× too densely (`r=0.24`). | Always use 1 **layer-level Hub Neuron** with `hub_w` calibrated so `h ∈ [0.62, 0.70]`, `zmax = 1.00`. |
| Retinal ON/OFF 2-channel encoding (`--on-off`) | Dropped KMNIST 5-ep from `89.28%` → `86.72%`; OFF channel floods dark background with constant spikes. | Keep 1-channel Poisson encoding (`rand < x`). |
| `jax_sm_online` (25 Adam steps/batch on `C_out`) over 30 ep | Hit `97.68%` at ep 7, then Adam variance normalization pushed `lif_out` to `cmax=99.9/100`, `tie=0.035`, crashing to `95.68%` at ep 14. | Use `jax_sm_rate` (1 clean step/batch on `cnt_ro/T`, `cnt_out/T`) **+ `--max-out-rate 0.85`** homeostasis! |
| `jax_dmu` MSE `2*(target - tr_out)` | Underfits at `Train ~95.7–96.5%` because silent wrong classes (`tr_out = 0`) produce zero error gradient. | Use `softmax(rates_out / 0.033)` + tonic bias `out_v_base = 0.917` + `v_reset = None` (`+1.4%` gain). |
| Hard reset `v_reset=0.0` on `lif_out` | Loses `~0.41%` vs soft reset (`97.43%` vs `97.84%`) due to membrane remainder quantization noise. | Keep SpikingJelly soft reset `v_reset=None` on `lif_out`. |
| Over-regularized KMNIST (`wd_out=1e-3, ro_noise=0.04, k1=7, fc=1500`) | Underfit KMNIST (`89.88%` vs `90.66%` in 5 ep). | Keep `k1=5`, `fc=2000`, `wd_out=1e-4`, `hard_neg_prob=0.5`. |
| `R_m = 0.1` with default `hub_w = 0.0503` | Starved `hub2` (`h2 = 0.03`), collapsing accuracy to `26%`. | Keep `R_m = 1.0, R_y = 1.0` and always log `r1, r2, rfc, h1, h2, hfc` on epoch 1! |
| Training `C_out` during clamped `y=y_true` pass | Severe label leakage (`99.9%` train vs `94.9%` test). | Always train `C_out` on a clean `y = 0` pass. |
| Inline `ssh "... pkill -f script.py"` | Kills its own remote bash shell (exit 255). | Always write a `.sh` script on Colab and use `for pid in $(pgrep -f "python3 script.py"); do kill -9 "$pid"; done`. |
| Concurrent `colab ssh` connections | HTTP 429 from Colab proxy (only 1 connection allowed). | Configure SSH `ControlMaster auto` + `ControlPersist 15m` in `~/.ssh/config`. |

---

## 6. Google Colab GPU Operations Playbook (for New Headless Linux Server)

The user runs all heavy GPU experiments on **Google Colab Pro/Pro+** via `google-colab-cli` (no local GPU).

### 6.1 One-time setup on a fresh headless Linux server
```bash
# 1. Install uv + google-colab-cli with PlaintextKeyring (CRITICAL on headless Linux without GNOME Keyring!)
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv tool install --force --with keyrings.alt google-colab-cli

mkdir -p ~/.config/python_keyring
cat << 'EOF' > ~/.config/python_keyring/keyringrc.cfg
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
EOF

# 2. Authenticate Colab (interactive OAuth link — ask user to open URL & paste code)
~/.local/bin/colab login

# 3. Generate SSH key if needed & clone repo
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
git clone -b memristor-spiking-out-csdp https://github.com/Arz2212/test.git
```

### 6.2 Spinning up an NVIDIA L4 GPU session
- **Prefer NVIDIA L4 (24 GB VRAM):** allocates reliably in ~15–60s (A100 frequently returns HTTP 503).
- **Speed reference on L4 with `--amp-bf16` + TF32:**
  - `9.41M` 2-stage all-spiking model: `~2.2 min/epoch` (`30 ep ≈ 66 min`)
  - `17.54M` multi-scale all-spiking + `hard_neg=0.5`: `~5.2 min/epoch` (`30 ep ≈ 156 min`)

```bash
# Allocate L4 session
~/.local/bin/colab new -s snn_work --gpu L4

# Add ControlMaster SSH alias to ~/.ssh/config (prevents HTTP 429!)
cat << 'EOF' >> ~/.ssh/config
Host colab-work
  HostName colab
  User root
  IdentityFile ~/.ssh/id_ed25519
  ProxyCommand /root/.local/bin/colab ssh --proxy-mode -s snn_work -i /root/.ssh/id_ed25519.pub
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  ControlMaster auto
  ControlPath /tmp/ssh-colab-work-%r@%h:%p
  ControlPersist 15m
EOF

# Install spikingjelly & download datasets (note --out-dir!)
ssh colab-work "nvidia-smi && pip install -q spikingjelly && mkdir -p /content/data /content/exp"
scp mnist/code/download_mnist.py kmnist/code/download_kmnist.py colab-work:/content/exp/
ssh colab-work "python3 /content/exp/download_mnist.py --out-dir /content/data/mnist && python3 /content/exp/download_kmnist.py --out-dir /content/data/kmnist"

# ALWAYS stop Colab when done to preserve compute units!
~/.local/bin/colab stop -s snn_work
~/.local/bin/colab ls   # verify: No active sessions found
```
*(Note: If an SSH connection ever returns `Connection closed by UNKNOWN port 65535`, run `rm -f /tmp/ssh-colab-work-*` to clear the stale ControlMaster socket and reconnect.)*

---

## 7. Scientific Paper Roadmap (Next Steps on the New Server)

### 7.1 Literature Positioning (verified 2019–2026)
- **Ororbia (2024), *Science Advances*** (`arXiv:2303.18187`): Original CSDP on FC layers (`97.46%` MNIST, `91.14%` KMNIST), mathematical goodness formula, no Hub Neuron, no tiled crossbars.
- **Hinton (2022)** (*Forward-Forward*, Sec. 3.3): Locally-connected ReLU (non-spiking) without weight sharing (`98.84%` MNIST in 60 ep, uses peer normalization).
- **Saunders et al. (2019), *Neural Networks***: Locally Connected SNNs (LC-SNN) with STDP (`~94.4%` MNIST).
- **Yi, Kendall, Williams, Kumar (2023), *Nature Electronics***: Activity-difference local training on memristor crossbars (analog, non-spiking).
- **Ghader et al. (2025), *Scientific Reports*** (`arXiv:2502.20411`): Backprop-free FF-SNNs (no hub neuron, no multi-scale tiled crossbars).
- **Renaudineau, Querlioz et al. (2025/2026, CNRS/Paris-Saclay)**: Forward-only learning on >8,000 physical RRAM memristors (`~89.5%`).
- **Ooi & Shi (IEEE APCCAS 2026)**: *Fully Memristive Spiking Neural Network with Forward-Forward Learning*.

### 7.2 Unique Contributions Already Proven
1. **Spiking Hub Neuron** as a hardware-native global activity modulator (1 analog current-summing wire per layer) + ablation proving layer-level Hub (`97.89%`) >> per-tile Hub (`95.71%`).
2. **Multi-scale Tiled Locally-Connected Memristive Crossbars + Binary OR-Pooling** (zero weight sharing, zero `zscore`, zero augmentation) lifting local backprop-free SNN accuracy to **98.67% MNIST** & **91.38% KMNIST**.
3. **100% Spiking `LIFNode` Readout Physics:** exact `decay_input=True` current scaling + tonic resting bias + soft reset (`+0.41%`) + **local firing-rate homeostasis (`max_out_rate=0.85`)** eliminating 30-epoch saturation drift (`sat=0.003–0.005`, `tie=0.002`).
4. **Hard-negative CSDP mining** (`+0.61%` pure gain on KMNIST without augmentation).

### 7.3 Recommended Next Experiments to Make the Paper Bulletproof for Q1/Q2 Journals
1. **Replace `Adam` with hardware-native on-chip plasticity:** test local **SGD**, **Sign-SGD / pulse-based update**, and **low-bit quantized weight updates** (removes the last non-crossbar state `m, v`).
2. **Realistic RRAM/PCM Memristor Non-Idealities:** evaluate both inference and training under:
   - Weight quantization (`3, 4, 5, 6` bits),
   - Cycle-to-cycle (`C2C`) & device-to-device (`D2D`) Gaussian conductance noise (`σ = 1%, 3%, 5%, 10%`),
   - Nonlinear asymmetric LTP/LTD conductance update curves,
   - Stuck-at-fault cells (`1%–5%`).
3. **Statistical Rigor & Additional Datasets:**
   - Run **3–5 seeds (`mean ± std`)** on MNIST & KMNIST.
   - Add **Fashion-MNIST** and a true neuromorphic DVS dataset (**N-MNIST**).
   - Report **accuracy vs memristor count / chip area** curve (`4.33M` vs `9.41M` vs `17.54M`).

---

## 8. Copy-Paste Starter Prompt for the New Server's AI

When launching the AI on the new server inside the cloned repo (`branch: memristor-spiking-out-csdp`), paste:

> Прочитай файл `AI_HANDOFF.md` в корне репозитория полностью — там вся история нашего проекта, архитектура, ограничения, результаты, грабли и инструкция по Google Colab. Подтверди, что понял текущий статус ветки `memristor-spiking-out-csdp`, и спроси, с какого шага (из раздела 7 или новой задачи) продолжаем.
