#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Modal 1x H200 runner for 14B-31B Transverse Interpretability Scale-Up.

Mounts a persistent Hugging Face weight cache volume READ-ONLY with HF_HUB_OFFLINE=1
(zero weight re-download) and evaluates:
  1. Per-layer activation spectrum (PR, kappa_64, anisotropy) and exact single-layer
     autograd commutator non-normality (`henrici_nn`) & classical Schur Henrici
     departure (`schur_henrici_nn`) across Qwen/Qwen3-14B, google/gemma-4-26B-A4B-it,
     and google/gemma-4-31B-it.
  2. Strictly disjoint Train/Val/Test cross-family & intra-family alignment
     (W_white ZCA/polar vs unwhitened orthogonal Procrustes sR vs unconstrained
     Ridge W_lin + shuffled-token and random-orthogonal null controls).
  3. PolymerLean character-count c->r geometry & 4.50 bpw g=32 quantization
     perturbation (Had.16.3 vs Block-H4 vs RandOrth16 null), Gemma-4 512.0
     proportional RoPE parity, and unnormalized H_4/H_16 vs normalized H_8
     BF16 cast-error probe.
  4. Real 20 Hz NVML power/energy telemetry and honest kill-gate evaluation.

Usage:
  MODAL_HF_VOLUME=<volume-name> modal run scale-14b-31b/run_modal_scale.py
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
import time
from typing import Any

import modal


MODULE_DIR = Path(__file__).resolve().parent
VOLUME_NAME = os.environ.get("MODAL_HF_VOLUME", "hf-scale-cache")
MODAL_APP_NAME = "transverse-interp-scale-14b-31b"
SPEND_CAP_USD = 2.50
NUM_MATCHED_DEPTHS = 12

vol = modal.Volume.from_name(VOLUME_NAME).read_only()

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.24.0",
        "accelerate>=1.0.0,<2.0.0",
        "safetensors==0.8.0",
        "numpy==2.5.5",
        "scipy==1.18.1",
        "nvidia-ml-py>=12.0.0,<14.0.0",
        "huggingface-hub==2.4.0",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "HF_HUB_CACHE": "/cache/hf/hub",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    .add_local_file(
        str(MODULE_DIR / "verify_scale.py"),
        remote_path="/app/verify_scale.py",
    )
)

app = modal.App(MODAL_APP_NAME)


class NvmlEnergyMonitor:
    """Thread-safe 20 Hz NVML power, thermal, VRAM, and clock-throttle monitor."""

    def __init__(self, device_index: int = 0, poll_hz: float = 20.0) -> None:
        self.device_index = device_index
        self.interval_s = 1.0 / max(poll_hz, 1.0)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._initialized = False
        self.gpu_name = "unknown"
        self.poll_ok = 0
        self.poll_fail = 0
        self.thr_ok = 0
        self.thr_fail = 0
        self.peak_temp_c = 0.0
        self.max_mem_used_gib = 0.0
        self.throttle_mask_or = 0
        self._samples: list[tuple[float, float]] = []

    def start(self) -> None:
        import pynvml  # type: ignore[import-not-found]
        self._pynvml = pynvml
        try:
            pynvml.nvmlInit()
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.gpu_name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
        except Exception:
            if self._initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False
            raise
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        nv = self._pynvml
        h = self._handle
        while not self._stop_evt.is_set():
            t_now = time.monotonic()
            try:
                p_mw = float(nv.nvmlDeviceGetPowerUsage(h))
                temp_c = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                mem_gib = float(mem.used) / float(1024 ** 3)
                with self._lock:
                    self._samples.append((t_now, p_mw / 1000.0))
                    self.poll_ok += 1
                    if temp_c > self.peak_temp_c:
                        self.peak_temp_c = temp_c
                    if mem_gib > self.max_mem_used_gib:
                        self.max_mem_used_gib = mem_gib
            except Exception:
                with self._lock:
                    self.poll_fail += 1

            try:
                thr = int(nv.nvmlDeviceGetCurrentClocksEventReasons(h))
                with self._lock:
                    self.throttle_mask_or |= thr
                    self.thr_ok += 1
            except Exception:
                try:
                    thr = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
                    with self._lock:
                        self.throttle_mask_or |= thr
                        self.thr_ok += 1
                except Exception:
                    with self._lock:
                        self.thr_fail += 1

            self._stop_evt.wait(self.interval_s)

    def stop(self, disclaimer: str) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        thread_clean = self._thread is None or (not self._thread.is_alive())
        if self._initialized and thread_clean:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False

        with self._lock:
            samples = list(self._samples)
            poll_ok = self.poll_ok
            poll_fail = self.poll_fail
            thr_ok = self.thr_ok
            thr_fail = self.thr_fail
            peak_temp_c = self.peak_temp_c
            max_mem_used_gib = self.max_mem_used_gib
            thr_mask = self.throttle_mask_or
            gpu_name = self.gpu_name

        energy_j = 0.0
        for i in range(1, len(samples)):
            t0, w0 = samples[i - 1]
            t1, w1 = samples[i]
            dt = max(0.0, t1 - t0)
            energy_j += 0.5 * (w0 + w1) * dt
        dur_s = (samples[-1][0] - samples[0][0]) if len(samples) >= 2 else 0.0
        avg_w = (energy_j / dur_s) if dur_s > 0.0 else (sum(w for _, w in samples) / max(len(samples), 1))
        energy_wh = energy_j / 3600.0
        complete = (
            thread_clean
            and poll_ok >= 10
            and poll_fail == 0
            and thr_ok >= 10
            and thr_fail == 0
            and avg_w > 0.0
            and energy_wh > 0.0
        )
        return {
            "gpu_name": gpu_name,
            "nvml_avg_power_w": _nz(avg_w, 4),
            "energy_wh_run": _nz(energy_wh, 6),
            "energy_j_run": _nz(energy_j, 4),
            "peak_temp_c": _nz(peak_temp_c, 2),
            "max_mem_used_gib": _nz(max_mem_used_gib, 4),
            "throttle_mask_hex": hex(thr_mask),
            "poll_ok": int(poll_ok),
            "poll_fail": int(poll_fail),
            "thr_ok": int(thr_ok),
            "thr_fail": int(thr_fail),
            "telemetry_complete": bool(complete),
            "disclaimer": disclaimer,
        }


def _nz(val: float, ndigits: int = 6) -> float:
    r = round(float(val), ndigits)
    return 0.0 if r == 0.0 else r


def _safe_cfg_int(cfg: Any, attr: str, default: int = 0, layer_type_fallback: str | None = None) -> int:
    """Safely read an integer config attribute, handling heterogeneous per_layer_config attributes."""
    try:
        val = getattr(cfg, attr, None)
        if val is not None:
            return int(val)
    except Exception:
        pass
    plc = getattr(cfg, "per_layer_config", None)
    if plc is not None:
        if layer_type_fallback is not None:
            try:
                sub = plc[layer_type_fallback]
                val = getattr(sub, attr, None)
                if val is not None:
                    return int(val)
            except Exception:
                pass
        try:
            sub0 = plc[0]
            val = getattr(sub0, attr, None)
            if val is not None:
                return int(val)
        except Exception:
            pass
    return int(default)


def _mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    kb = int(ln.split()[1])
                    return float(kb) / float(1024 * 1024)
    except OSError:
        pass
    return 0.0


def _group_indices_by_len(seqs: list[list[int]], batch_size: int = 16) -> list[list[int]]:
    by_len: dict[int, list[int]] = {}
    for idx, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(idx)
    batches: list[list[int]] = []
    for ln in sorted(by_len.keys()):
        grp = by_len[ln]
        for i in range(0, len(grp), batch_size):
            batches.append(grp[i : i + batch_size])
    return batches


def _matched_depth_indices(n_layers: int, n_depths: int = NUM_MATCHED_DEPTHS) -> list[int]:
    return [int(round((n_layers - 1) * i / float(n_depths - 1))) for i in range(n_depths)]


def _quant_dequant_tensor_inplace_torch(w_t: Any, rot_t: Any, chunk_rows: int = 8192) -> tuple[float, float]:
    """Chunked 4.50 bpw g=32 symmetric INT4 quant-dequant in-place on GPU; returns (sig_sq, err_sq)."""
    import torch

    b = int(rot_t.shape[0])
    k = int(w_t.shape[-1])
    orig_shape = w_t.shape
    orig_dt = w_t.dtype
    w2 = w_t.view(-1, k)
    total_rows = int(w2.shape[0])
    sig_sq = 0.0
    err_sq = 0.0
    rot_t_T = rot_t.t().contiguous()

    with torch.no_grad():
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            blk = w2[start:end].float()
            m = end - start
            w_rot = (blk.reshape(m, k // b, b) @ rot_t_T).reshape(m, k // 32, 32)
            absmax = w_rot.abs().amax(dim=-1, keepdim=True)
            scale = (absmax / 7.0).clamp(min=1e-8).to(torch.float16).float()
            q = torch.clamp(torch.round(w_rot / scale), -7.0, 7.0)
            deq = ((q * scale).reshape(m, k // b, b) @ rot_t).reshape(m, k)
            sig_sq += float((blk * blk).sum(dtype=torch.float64).item())
            diff = blk - deq
            err_sq += float((diff * diff).sum(dtype=torch.float64).item())
            w2[start:end].copy_(deq.to(orig_dt))

    _ = orig_shape
    return sig_sq, err_sq


def _fast_svd_torch_f64(mat: Any) -> tuple[Any, Any, Any]:
    """Exact thin FP64 SVD on GPU via symmetric Gram eigh with automatic torch.linalg.svd fallback."""
    import torch

    m, n = int(mat.shape[0]), int(mat.shape[1])
    if min(m, n) <= 128:
        return torch.linalg.svd(mat, full_matrices=False)
    if m >= n:
        g = mat.T @ mat
        g = 0.5 * (g + g.T)
        w, v = torch.linalg.eigh(g)
        w = torch.flip(w, dims=[0])
        v = torch.flip(v, dims=[1])
        w_max = float(w[0].item()) if w.numel() > 0 else 0.0
        if w_max <= 0.0 or float(w[-1].item()) < 1e-8 * w_max:
            return torch.linalg.svd(mat, full_matrices=False)
        s = torch.sqrt(w)
        u = (mat @ v) / s.unsqueeze(0)
        return u, s, v.T
    g = mat @ mat.T
    g = 0.5 * (g + g.T)
    w, u = torch.linalg.eigh(g)
    w = torch.flip(w, dims=[0])
    u = torch.flip(u, dims=[1])
    w_max = float(w[0].item()) if w.numel() > 0 else 0.0
    if w_max <= 0.0 or float(w[-1].item()) < 1e-8 * w_max:
        return torch.linalg.svd(mat, full_matrices=False)
    s = torch.sqrt(w)
    vt = (u.T @ mat) / s.unsqueeze(1)
    return u, s, vt


def _r2_nmse_cos_torch(y_true: Any, y_pred: Any) -> dict[str, float]:
    import torch

    diff = y_true - y_pred
    ss_res = float((diff * diff).sum().item())
    y_bar = y_true.mean(dim=0, keepdim=True)
    ss_tot = max(float(((y_true - y_bar) ** 2).sum().item()), 1e-12)
    nmse = ss_res / ss_tot
    r2 = 1.0 - nmse
    c_num = (y_true * y_pred).sum(dim=1)
    c_den = torch.clamp(torch.linalg.norm(y_true, dim=1) * torch.linalg.norm(y_pred, dim=1), min=1e-12)
    cos_m = float((c_num / c_den).mean().item())
    return {"r2": _nz(r2, 6), "nmse": _nz(nmse, 6), "cos": _nz(cos_m, 6)}


def _fit_ordered_pair_gpu_f64(
    a_tr_np: Any,
    a_va_np: Any,
    a_te_np: Any,
    b_tr_np: Any,
    b_va_np: Any,
    b_te_np: Any,
    white_grid: tuple[tuple[float, float], ...],
    ridge_grid: tuple[float, ...],
    seed: int,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact FP64 GPU alignment for BOTH directions A->B and B->A at one matched depth."""
    import numpy as np
    import torch

    dev = torch.device(device)
    a_tr = torch.from_numpy(a_tr_np).to(dev, dtype=torch.float64)
    a_va = torch.from_numpy(a_va_np).to(dev, dtype=torch.float64)
    a_te = torch.from_numpy(a_te_np).to(dev, dtype=torch.float64)
    b_tr = torch.from_numpy(b_tr_np).to(dev, dtype=torch.float64)
    b_va = torch.from_numpy(b_va_np).to(dev, dtype=torch.float64)
    b_te = torch.from_numpy(b_te_np).to(dev, dtype=torch.float64)

    n_tr, d_a = int(a_tr.shape[0]), int(a_tr.shape[1])
    d_b = int(b_tr.shape[1])
    r_min = min(d_a, d_b)

    mu_a = a_tr.mean(dim=0, keepdim=True)
    mu_b = b_tr.mean(dim=0, keepdim=True)
    ac_tr, ac_va, ac_te = a_tr - mu_a, a_va - mu_a, a_te - mu_a
    bc_tr, bc_va, bc_te = b_tr - mu_b, b_va - mu_b, b_te - mu_b

    cov_a = (ac_tr.T @ ac_tr) / float(n_tr)
    cov_a = 0.5 * (cov_a + cov_a.T)
    la, ua = torch.linalg.eigh(cov_a)
    la = torch.clamp(torch.flip(la, dims=[0]), min=0.0)
    ua = torch.flip(ua, dims=[1])
    sbar_a = max(float(la.mean().item()), 1e-12)

    cov_b = (bc_tr.T @ bc_tr) / float(n_tr)
    cov_b = 0.5 * (cov_b + cov_b.T)
    lb, ub = torch.linalg.eigh(cov_b)
    lb = torch.clamp(torch.flip(lb, dims=[0]), min=0.0)
    ub = torch.flip(ub, dims=[1])
    sbar_b = max(float(lb.mean().item()), 1e-12)

    za_tr, za_va, za_te = ac_tr @ ua, ac_va @ ua, ac_te @ ua
    zb_tr, zb_va, zb_te = bc_tr @ ub, bc_va @ ub, bc_te @ ub

    sqrt_la = torch.sqrt(la)
    sqrt_lb = torch.sqrt(lb)
    vn_num = float((sqrt_la[:r_min] * sqrt_lb[:r_min]).sum().item())
    vn_den = math.sqrt(max(float(la.sum().item()) * float(lb.sum().item()), 1e-24))
    vn_ceil = _nz((vn_num / vn_den) ** 2, 6)

    m0 = (za_tr.T @ zb_tr) / float(n_tr)

    # 1. Unwhitened Orthogonal Procrustes sR (both directions share SVD of m0!)
    u_sr, s_sr, vt_sr = _fast_svd_torch_f64(m0)
    v_sr = vt_sr.T
    s_ab = float(s_sr.sum().item()) / max(float(((u_sr * sqrt_la.unsqueeze(1)) ** 2).sum().item()), 1e-12)
    s_ba = float(s_sr.sum().item()) / max(float(((v_sr * sqrt_lb.unsqueeze(1)) ** 2).sum().item()), 1e-12)
    met_sr_ab = _r2_nmse_cos_torch(zb_te, s_ab * ((za_te @ u_sr) @ vt_sr))
    met_sr_ba = _r2_nmse_cos_torch(za_te, s_ba * ((zb_te @ v_sr) @ u_sr.T))

    # 2. Whitened ZCA/polar Procrustes W_white (both directions share SVD of cw at each (lx, ly)!)
    best_ab = {"mse": float("inf"), "u_mse": float("inf"), "cfg": (1e-2, 1e-2, 1.0), "te": None, "u_te": None}
    best_ba = {"mse": float("inf"), "u_mse": float("inf"), "cfg": (1e-2, 1e-2, 1.0), "te": None, "u_te": None}

    for lx, ly in white_grid:
        inv_sa = torch.rsqrt(la + lx * sbar_a)
        inv_sb = torch.rsqrt(lb + ly * sbar_b)
        cw = (inv_sa.unsqueeze(1) * m0) * inv_sb.unsqueeze(0)
        uw, _, vtw = _fast_svd_torch_f64(cw)
        vw = vtw.T

        # A -> B
        bu_ab = (inv_sa * sqrt_la).unsqueeze(1) * uw
        bv_ab = vtw * sqrt_lb.unsqueeze(0)
        num_ab = float((m0 * ((inv_sa.unsqueeze(1) * uw) @ bv_ab)).sum().item())
        den_ab = max(float(torch.trace((bu_ab.T @ bu_ab) @ (bv_ab @ bv_ab.T)).item()), 1e-12)
        sw_ab = num_ab / den_ab
        p1_va_ab = ((za_va * inv_sa.unsqueeze(0)) @ uw) @ bv_ab
        mse_ab_s = float(((zb_va - sw_ab * p1_va_ab) ** 2).sum(dim=1).mean().item())
        if mse_ab_s < best_ab["mse"]:
            best_ab["mse"] = mse_ab_s
            best_ab["cfg"] = (float(lx), float(ly), float(sw_ab))
            best_ab["te"] = sw_ab * (((za_te * inv_sa.unsqueeze(0)) @ uw) @ bv_ab)
        mse_ab_u = float(((zb_va - p1_va_ab) ** 2).sum(dim=1).mean().item())
        if mse_ab_u < best_ab["u_mse"]:
            best_ab["u_mse"] = mse_ab_u
            best_ab["u_te"] = ((za_te * inv_sa.unsqueeze(0)) @ uw) @ bv_ab

        # B -> A (exact transpose of cw -> uw_ba = vw, vtw_ba = uw.T)
        bu_ba = (inv_sb * sqrt_lb).unsqueeze(1) * vw
        bv_ba = uw.T * sqrt_la.unsqueeze(0)
        num_ba = float((m0.T * ((inv_sb.unsqueeze(1) * vw) @ bv_ba)).sum().item())
        den_ba = max(float(torch.trace((bu_ba.T @ bu_ba) @ (bv_ba @ bv_ba.T)).item()), 1e-12)
        sw_ba = num_ba / den_ba
        p1_va_ba = ((zb_va * inv_sb.unsqueeze(0)) @ vw) @ bv_ba
        mse_ba_s = float(((za_va - sw_ba * p1_va_ba) ** 2).sum(dim=1).mean().item())
        if mse_ba_s < best_ba["mse"]:
            best_ba["mse"] = mse_ba_s
            best_ba["cfg"] = (float(ly), float(lx), float(sw_ba))
            best_ba["te"] = sw_ba * (((zb_te * inv_sb.unsqueeze(0)) @ vw) @ bv_ba)
        mse_ba_u = float(((za_va - p1_va_ba) ** 2).sum(dim=1).mean().item())
        if mse_ba_u < best_ba["u_mse"]:
            best_ba["u_mse"] = mse_ba_u
            best_ba["u_te"] = ((zb_te * inv_sb.unsqueeze(0)) @ vw) @ bv_ba

    met_w_ab = _r2_nmse_cos_torch(zb_te, best_ab["te"])
    met_wu_ab = _r2_nmse_cos_torch(zb_te, best_ab["u_te"])
    met_w_ba = _r2_nmse_cos_torch(za_te, best_ba["te"])
    met_wu_ba = _r2_nmse_cos_torch(za_te, best_ba["u_te"])

    # 3. Unconstrained Ridge W_lin (both directions)
    best_lin_ab = (float("inf"), None, ridge_grid[0])
    best_lin_ba = (float("inf"), None, ridge_grid[0])
    for alpha in ridge_grid:
        w_ab = (1.0 / (la + alpha * sbar_a)).unsqueeze(1) * m0
        m_ab = float(((zb_va - za_va @ w_ab) ** 2).sum(dim=1).mean().item())
        if m_ab < best_lin_ab[0]:
            best_lin_ab = (m_ab, za_te @ w_ab, float(alpha))
        w_ba = (1.0 / (lb + alpha * sbar_b)).unsqueeze(1) * m0.T
        m_ba = float(((za_va - zb_va @ w_ba) ** 2).sum(dim=1).mean().item())
        if m_ba < best_lin_ba[0]:
            best_lin_ba = (m_ba, zb_te @ w_ba, float(alpha))
    met_lin_ab = _r2_nmse_cos_torch(zb_te, best_lin_ab[1])
    met_lin_ba = _r2_nmse_cos_torch(za_te, best_lin_ba[1])

    # 4. Shuffled-token pairing null fitted with W_white
    rng = np.random.default_rng(seed)
    perm_t = torch.from_numpy(rng.permutation(n_tr)).to(dev, dtype=torch.long)
    m0_shuf = (za_tr.T @ zb_tr[perm_t]) / float(n_tr)

    def _fit_shuf_dir(
        m_shuf: Any,
        l_src: Any,
        sb_src: float,
        l_dst: Any,
        sb_dst: float,
        z_src_te: Any,
        z_dst_te: Any,
        lx_v: float,
        ly_v: float,
    ) -> dict[str, float]:
        inv_s = torch.rsqrt(l_src + lx_v * sb_src)
        inv_d = torch.rsqrt(l_dst + ly_v * sb_dst)
        cw_s = (inv_s.unsqueeze(1) * m_shuf) * inv_d.unsqueeze(0)
        uw_s, _, vtw_s = _fast_svd_torch_f64(cw_s)
        bu_s = (inv_s * torch.sqrt(l_src)).unsqueeze(1) * uw_s
        bv_s = vtw_s * torch.sqrt(l_dst).unsqueeze(0)
        num_s = float((m_shuf * ((inv_s.unsqueeze(1) * uw_s) @ bv_s)).sum().item())
        den_s = max(float(torch.trace((bu_s.T @ bu_s) @ (bv_s @ bv_s.T)).item()), 1e-12)
        sw_s = num_s / den_s
        p_te = sw_s * (((z_src_te * inv_s.unsqueeze(0)) @ uw_s) @ bv_s)
        return _r2_nmse_cos_torch(z_dst_te, p_te)

    met_shuf_ab = _fit_shuf_dir(m0_shuf, la, sbar_a, lb, sbar_b, za_te, zb_te, best_ab["cfg"][0], best_ab["cfg"][1])
    met_shuf_ba = _fit_shuf_dir(m0_shuf.T, lb, sbar_b, la, sbar_a, zb_te, za_te, best_ba["cfg"][0], best_ba["cfg"][1])

    # 5. Random orthogonal & random whitened orthogonal nulls (5 seeded Haar Stiefel draws)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    inv_sa_ab = torch.rsqrt(la + best_ab["cfg"][0] * sbar_a)
    inv_sb_ba = torch.rsqrt(lb + best_ba["cfg"][0] * sbar_b)

    def _haar_stiefel_gpu(d_out: int, d_in: int) -> Any:
        if d_out >= d_in:
            g = torch.randn((d_out, d_in), generator=gen, device=dev, dtype=torch.float64)
            q, r = torch.linalg.qr(g, mode="reduced")
            sgn = torch.sign(torch.diag(r))
            sgn[sgn == 0.0] = 1.0
            return q * sgn.unsqueeze(0)
        g = torch.randn((d_in, d_out), generator=gen, device=dev, dtype=torch.float64)
        q, r = torch.linalg.qr(g, mode="reduced")
        sgn = torch.sign(torch.diag(r))
        sgn[sgn == 0.0] = 1.0
        return (q * sgn.unsqueeze(0)).T

    ro_ab_r2, ro_ab_nm, rwo_ab_r2, rwo_ab_nm = [], [], [], []
    ro_ba_r2, ro_ba_nm, rwo_ba_r2, rwo_ba_nm = [], [], [], []
    for _ in range(5):
        r_ab = _haar_stiefel_gpu(d_b, d_a)
        m1 = _r2_nmse_cos_torch(zb_te, s_ab * (za_te @ r_ab.T))
        ro_ab_r2.append(m1["r2"])
        ro_ab_nm.append(m1["nmse"])
        m2 = _r2_nmse_cos_torch(zb_te, best_ab["cfg"][2] * (((za_te * inv_sa_ab.unsqueeze(0)) @ r_ab.T) * sqrt_lb.unsqueeze(0)))
        rwo_ab_r2.append(m2["r2"])
        rwo_ab_nm.append(m2["nmse"])

        r_ba = _haar_stiefel_gpu(d_a, d_b)
        m3 = _r2_nmse_cos_torch(za_te, s_ba * (zb_te @ r_ba.T))
        ro_ba_r2.append(m3["r2"])
        ro_ba_nm.append(m3["nmse"])
        m4 = _r2_nmse_cos_torch(za_te, best_ba["cfg"][2] * (((zb_te * inv_sb_ba.unsqueeze(0)) @ r_ba.T) * sqrt_la.unsqueeze(0)))
        rwo_ba_r2.append(m4["r2"])
        rwo_ba_nm.append(m4["nmse"])

    res_ab = {
        "procrustes_sr": met_sr_ab,
        "whitened_procrustes": met_w_ab,
        "whitened_procrustes_unit": met_wu_ab,
        "ridge_wlin": met_lin_ab,
        "shuffled_token_null": met_shuf_ab,
        "random_orth_null": {"r2": _nz(sum(ro_ab_r2) / 5.0, 6), "nmse": _nz(sum(ro_ab_nm) / 5.0, 6)},
        "random_whitened_orth_null": {"r2": _nz(sum(rwo_ab_r2) / 5.0, 6), "nmse": _nz(sum(rwo_ab_nm) / 5.0, 6)},
        "von_neumann_iso_ceiling_r2": vn_ceil,
        "best_white_lx": best_ab["cfg"][0],
        "best_white_ly": best_ab["cfg"][1],
        "best_white_sw": _nz(best_ab["cfg"][2], 6),
        "best_ridge_alpha": best_lin_ab[2],
    }
    res_ba = {
        "procrustes_sr": met_sr_ba,
        "whitened_procrustes": met_w_ba,
        "whitened_procrustes_unit": met_wu_ba,
        "ridge_wlin": met_lin_ba,
        "shuffled_token_null": met_shuf_ba,
        "random_orth_null": {"r2": _nz(sum(ro_ba_r2) / 5.0, 6), "nmse": _nz(sum(ro_ba_nm) / 5.0, 6)},
        "random_whitened_orth_null": {"r2": _nz(sum(rwo_ba_r2) / 5.0, 6), "nmse": _nz(sum(rwo_ba_nm) / 5.0, 6)},
        "von_neumann_iso_ceiling_r2": vn_ceil,
        "best_white_lx": best_ba["cfg"][0],
        "best_white_ly": best_ba["cfg"][1],
        "best_white_sw": _nz(best_ba["cfg"][2], 6),
        "best_ridge_alpha": best_lin_ba[2],
    }
    return res_ab, res_ba


def _compute_hex_rfft_summary_np(bin_means: Any) -> dict[str, Any]:
    """Parseval-normalized rFFT power across c in 12..75 (64 bins) for P=8/4/2 harmonics."""
    import numpy as np

    x = np.asarray(bin_means, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    frob = float(np.linalg.norm(x, "fro"))
    if frob <= 1e-12:
        return {"n_active": 0, "harmonics": {}}
    xn = x / frob
    fft_c = np.fft.rfft(xn, axis=0)  # [33, H]
    p_raw = np.sum(np.abs(fft_c) ** 2, axis=1)  # [33]
    p_norm = np.zeros(33, dtype=np.float64)
    p_norm[1:32] = 2.0 * p_raw[1:32]
    p_norm[32] = 1.0 * p_raw[32]
    bg_idxs = [k for k in range(1, 32) if k not in (8, 16, 24)]
    bg_vals = p_norm[bg_idxs]
    bg_mean = float(np.mean(bg_vals))
    bg_std = max(float(np.std(bg_vals)), 1e-8)
    harm: dict[str, dict[str, Any]] = {}
    n_act = 0
    for pname, k_bin in (("P8", 8), ("P4", 16), ("P2", 32)):
        pw = float(p_norm[k_bin])
        snr = (pw - bg_mean) / bg_std
        is_act = (snr >= 3.0) and (pw >= 2.0)
        if is_act:
            n_act += 1
        harm[pname] = {
            "power_norm": _nz(pw, 6),
            "snr_sigma": _nz(snr, 4),
            "is_active": bool(is_act),
        }
    return {"n_active": int(n_act), "harmonics": harm}


@app.function(
    image=image,
    gpu="H200",
    memory=131072,
    timeout=1500,
    volumes={"/cache": vol},
)
def run_scale_experiment() -> dict[str, Any]:
    """Execute complete 14B-31B scale-up protocol on 1x H200 using read-only volume cache."""
    sys.path.insert(0, "/app")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import KVSharingDict
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    import verify_scale as vs

    t_global_start = time.monotonic()
    vs.require(os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE must be 1", "OFFLINE_VOLUME_VIOLATION")
    vs.require(os.environ.get("TRANSFORMERS_OFFLINE") == "1", "TRANSFORMERS_OFFLINE must be 1", "OFFLINE_VOLUME_VIOLATION")
    vs.require(abs(vs.SPEND_CAP_USD - SPEND_CAP_USD) < 1e-9, f"SPEND_CAP_USD mismatch: {vs.SPEND_CAP_USD} != {SPEND_CAP_USD}", "BUDGET_EXCEEDED")

    # Verify read-only volume mount by asserting cache directory exists & snapshots are present.
    hub_dir = Path("/cache/hf/hub")
    vs.require(hub_dir.is_dir(), f"Missing cached HF hub dir at {hub_dir}", "OFFLINE_VOLUME_VIOLATION")

    nvml_mon = NvmlEnergyMonitor(device_index=0, poll_hz=20.0)
    nvml_mon.start()
    acts_dir = Path(tempfile.mkdtemp(prefix="ti_scale_acts_"))

    try:
        # 1. Load tokenizers offline & build strictly disjoint 3-way 1-to-1 aligned corpora.
        toks = {
            mk: AutoTokenizer.from_pretrained(mid, local_files_only=True, use_fast=True)
            for mk, mid in vs.TARGET_MODEL_IDS.items()
        }
        verified_words: list[str] = []
        for w in vs.WORD_POOL_300:
            ok_all = True
            for tok in toks.values():
                if len(tok.encode(w, add_special_tokens=False)) != 1:
                    ok_all = False
                    break
                if len(tok.encode(" " + w, add_special_tokens=False)) != 1:
                    ok_all = False
                    break
            if ok_all:
                verified_words.append(w)
        print(f"[corpus] verified single-token words across all 3 models: {len(verified_words)}/{len(vs.WORD_POOL_300)}", flush=True)
        corpus = vs.build_clean_room_corpora(verified_words, train_per_width=24, val_per_width=6, test_per_width=12, hex_per_width=4)
        corpus_audit = vs.verify_corpus_disjointness(corpus)

        # Encode wrapped prose with exact 1-to-1 character offset alignment across all 3 tokenizers.
        enc_passages: list[dict[str, Any]] = []
        split_tok_counts = {"train": 0, "val": 0, "test": 0}
        bos_by_model = {
            "qwen3_14b": None,
            "gemma4_26b": int(getattr(toks["gemma4_26b"], "bos_token_id", 2) or 2),
            "gemma4_31b": int(getattr(toks["gemma4_31b"], "bos_token_id", 2) or 2),
        }

        for item in corpus["passages"]:
            txt = item["text"]
            e_q = toks["qwen3_14b"](txt, add_special_tokens=False, return_offsets_mapping=True)
            e_g26 = toks["gemma4_26b"](txt, add_special_tokens=False, return_offsets_mapping=True)
            e_g31 = toks["gemma4_31b"](txt, add_special_tokens=False, return_offsets_mapping=True)
            o_q = [tuple(x) for x in e_q["offset_mapping"]]
            o_g26 = [tuple(x) for x in e_g26["offset_mapping"]]
            o_g31 = [tuple(x) for x in e_g31["offset_mapping"]]
            vs.require(o_q == o_g26 == o_g31, f"3-way offset mismatch on pid={item['pid']}", "OFFSET_MISMATCH")
            labels = vs.compute_token_line_labels(txt, o_q, int(item["width"]))
            sp = item["split"]
            split_tok_counts[sp] += len(o_q)
            enc_passages.append({
                "pid": int(item["pid"]),
                "split": sp,
                "width": int(item["width"]),
                "ids": {
                    "qwen3_14b": [int(x) for x in e_q["input_ids"]],
                    "gemma4_26b": [bos_by_model["gemma4_26b"]] + [int(x) for x in e_g26["input_ids"]],
                    "gemma4_31b": [bos_by_model["gemma4_31b"]] + [int(x) for x in e_g31["input_ids"]],
                },
                "labels": labels,
            })
        corpus_audit["aligned_tokens_by_split"] = split_tok_counts
        print(f"[corpus] aligned tokens by split: {split_tok_counts}", flush=True)

        # Pre-encode periodic hex corpus per model (track char-end offset c in 12..75 on line >= 2).
        hex_encoded: dict[str, list[dict[str, Any]]] = {mk: [] for mk in vs.TARGET_MODEL_KEYS}
        for hp in corpus["hex_passages"]:
            txt = hp["text"]
            for mk in vs.TARGET_MODEL_KEYS:
                eh = toks[mk](txt, add_special_tokens=False, return_offsets_mapping=True)
                offs = [tuple(x) for x in eh["offset_mapping"]]
                lbls = vs.compute_token_line_labels(txt, offs, int(hp["width"]))
                ids = [int(x) for x in eh["input_ids"]]
                bos_v = bos_by_model[mk]
                if bos_v is not None:
                    ids = [bos_v] + ids
                # c_bins[t] = c_end - 12 if (line_idx >= 2 and 12 <= c_end <= 75 and not is_nl) else -1
                c_bins = [
                    (lb["c_end"] - 12) if (lb["line_idx"] >= 2 and 12 <= lb["c_end"] <= 75 and lb["is_nl"] == 0) else -1
                    for lb in lbls
                ]
                hex_encoded[mk].append({"ids": ids, "c_bins": c_bins})

        # Pre-encode IOI prompts per model for Henrici Jacobian probing.
        ioi_ids_by_model: dict[str, list[list[int]]] = {}
        for mk in vs.TARGET_MODEL_KEYS:
            bos_v = bos_by_model[mk]
            lst: list[list[int]] = []
            for pr in corpus["ioi_prompts"]:
                ids = [int(x) for x in toks[mk].encode(pr, add_special_tokens=False)]
                if bos_v is not None:
                    ids = [bos_v] + ids
                lst.append(ids)
            ioi_ids_by_model[mk] = lst

        # Prepare test passage labels (flat arrays) once.
        test_passages = [p for p in enc_passages if p["split"] == "test"]
        test_post_mask_list: list[bool] = []
        test_c_list: list[int] = []
        test_w_list: list[int] = []
        for p in test_passages:
            for lb in p["labels"]:
                is_post = (lb["line_idx"] >= 2) and (lb["is_nl"] == 0)
                test_post_mask_list.append(is_post)
                test_c_list.append(lb["c_end"])
                test_w_list.append(lb["width"])
        test_post_mask = np.array(test_post_mask_list, dtype=bool)
        test_c_post = np.array(test_c_list, dtype=np.int64)[test_post_mask]
        test_w_post = np.array(test_w_list, dtype=np.int64)[test_post_mask]

        # 2. Evaluate all 3 models sequentially (1 model on GPU at a time).
        models_out: dict[str, Any] = {}
        cast_probe_tensors_summary: dict[str, Any] = {}
        cast_probe_matrix_ortho: dict[str, Any] | None = None
        cast_h4_h16_ok = True
        cast_h8_err_ok = True

        rot_mats_f64 = {
            "had163": vs.had163_matrix_f64(),
            "block_h4": vs.block_h4_matrix_f64(),
            "rand_orth16": vs.haar_orthogonal_f64(16, seed=202699),
        }

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)

        for mk in vs.TARGET_MODEL_KEYS:
            t_m0 = time.monotonic()
            mid = vs.TARGET_MODEL_IDS[mk]
            has_bos = bos_by_model[mk] is not None
            is_gemma = mk.startswith("gemma4")
            print(f"\n=== [{mk}] Loading {mid} (BF16, local_files_only=True) ===", flush=True)

            model = AutoModelForCausalLM.from_pretrained(
                mid,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                local_files_only=True,
            )
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
            cfg = backbone.config
            n_layers = int(cfg.num_hidden_layers)
            d_h = int(cfg.hidden_size)
            num_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
            first_kv_shared = int(getattr(backbone, "first_kv_shared_layer_idx", n_layers - num_kv_shared))
            layer_types = list(getattr(cfg, "layer_types", ["full_attention"] * n_layers))
            enable_moe = bool(getattr(cfg, "enable_moe_block", False))
            matched_layers = _matched_depth_indices(n_layers, NUM_MATCHED_DEPTHS)
            matched_set = set(matched_layers)

            arch_info: dict[str, Any] = {
                "model_type": str(getattr(cfg, "model_type", "unknown")),
                "hidden_size": d_h,
                "num_hidden_layers": n_layers,
                "num_attention_heads": _safe_cfg_int(cfg, "num_attention_heads", 0),
                "num_key_value_heads": _safe_cfg_int(cfg, "num_key_value_heads", 0),
                "head_dim": _safe_cfg_int(cfg, "head_dim", d_h // max(_safe_cfg_int(cfg, "num_attention_heads", 1), 1)),
                "global_head_dim": _safe_cfg_int(cfg, "head_dim", 0, layer_type_fallback="full_attention") if is_gemma else _safe_cfg_int(cfg, "global_head_dim", 0),
                "num_kv_shared_layers": num_kv_shared,
                "first_kv_shared_layer_idx": first_kv_shared,
                "hidden_size_per_layer_input": _safe_cfg_int(cfg, "hidden_size_per_layer_input", 0),
                "enable_moe_block": enable_moe,
                "num_experts": _safe_cfg_int(cfg, "num_experts", 0),
                "top_k_experts": _safe_cfg_int(cfg, "top_k_experts", 0),
                "bos_token_id": bos_by_model[mk],
                "layer_types": layer_types,
                "matched_depth_layers": matched_layers,
            }
            print(
                f"[{mk}] loaded in {time.monotonic()-t_m0:.1f}s | L={n_layers} H={d_h} "
                f"MoE={enable_moe} KV_shared={num_kv_shared} (first={first_kv_shared}) "
                f"vram={torch.cuda.memory_allocated(0)/1e9:.2f}GB",
                flush=True,
            )

            # Gemma-4 full (512.0 proportional) & sliding_attention RoPE parity verification
            rope_parity = None
            rope_sliding_parity = None
            if is_gemma:
                inv_full = backbone.rotary_emb.full_attention_inv_freq.detach().float().cpu().numpy()
                rp_cfg = cfg.rope_parameters["full_attention"]
                hd_full = int(cfg.per_layer_config["full_attention"].head_dim)
                rope_parity = vs.verify_gemma4_rope_512_parity_np(
                    inv_full,
                    head_dim_full=hd_full,
                    partial_rotary_factor=float(rp_cfg.get("partial_rotary_factor", 1.0)),
                    rope_theta=float(rp_cfg.get("rope_theta", 1000000.0)),
                )
                print(f"[{mk}] Gemma-4 full RoPE parity OK: {rope_parity}", flush=True)
                if hasattr(backbone.rotary_emb, "sliding_attention_inv_freq"):
                    inv_slide = backbone.rotary_emb.sliding_attention_inv_freq.detach().float().cpu().numpy()
                    rp_slide_cfg = cfg.rope_parameters["sliding_attention"]
                    hd_slide = int(cfg.per_layer_config["sliding_attention"].head_dim)
                    rope_sliding_parity = vs.verify_gemma4_sliding_rope_parity_np(
                        inv_slide,
                        head_dim_sliding=hd_slide,
                        partial_rotary_factor=float(rp_slide_cfg.get("partial_rotary_factor", 1.0)),
                        rope_theta=float(rp_slide_cfg.get("rope_theta", 10000.0)),
                    )
                    print(f"[{mk}] Gemma-4 sliding RoPE parity OK: {rope_sliding_parity}", flush=True)

            # Helper: run batched forward on sequence list, capturing requested layer indices.
            def _extract_split_acts(
                seq_list: list[list[int]],
                capture_layers: set[int],
                *,
                accumulate_cov_all: bool = False,
            ) -> tuple[dict[int, Any], list[Any] | None, list[Any] | None, list[float] | None]:
                total_toks = sum(len(s) - (1 if has_bos else 0) for s in seq_list)
                # Compute sequence token offsets in flat array
                offsets: list[tuple[int, int]] = []
                cur_o = 0
                for s in seq_list:
                    n_t = len(s) - (1 if has_bos else 0)
                    offsets.append((cur_o, cur_o + n_t))
                    cur_o += n_t

                cap_bufs = {l_i: np.empty((total_toks, d_h), dtype=np.float32) for l_i in capture_layers}
                sum_x = [torch.zeros(d_h, dtype=torch.float64, device=dev) for _ in range(n_layers)] if accumulate_cov_all else None
                sum_xx = [torch.zeros((d_h, d_h), dtype=torch.float64, device=dev) for _ in range(n_layers)] if accumulate_cov_all else None
                cos_acc = [[] for _ in range(n_layers)] if accumulate_cov_all else None

                batches = _group_indices_by_len(seq_list, batch_size=16)
                cur_batch_idxs: list[int] = []
                hooks = []

                def _make_hook(l_i: int) -> Any:
                    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        if has_bos:
                            h = h[:, 1:, :]
                        if l_i in cap_bufs:
                            h_cpu = h.detach().to(dtype=torch.float32).cpu().numpy()
                            for bi, orig_idx in enumerate(cur_batch_idxs):
                                s0, s1 = offsets[orig_idx]
                                cap_bufs[l_i][s0:s1] = h_cpu[bi]
                        if accumulate_cov_all:
                            flat = h.detach().reshape(-1, d_h).double()
                            sum_x[l_i].add_(flat.sum(dim=0))  # type: ignore[index]
                            sum_xx[l_i].add_(flat.T @ flat)  # type: ignore[index]
                            # Sample up to 64 rows per batch for mean pairwise |cos| anisotropy
                            sub = flat[: min(64, flat.shape[0])].float()
                            sub = sub / torch.clamp(torch.linalg.norm(sub, dim=1, keepdim=True), min=1e-8)
                            gm_c = (sub @ sub.T).abs()
                            n_sub = int(sub.shape[0])
                            if n_sub > 1:
                                off_mean = float((gm_c.sum() - n_sub).item()) / float(n_sub * (n_sub - 1))
                                cos_acc[l_i].append(off_mean)  # type: ignore[index]
                    return _hook

                for l_i, layer in enumerate(backbone.layers):
                    if l_i in capture_layers or accumulate_cov_all:
                        hooks.append(layer.register_forward_hook(_make_hook(l_i)))

                try:
                    with torch.no_grad():
                        for b_idxs in batches:
                            cur_batch_idxs = b_idxs
                            t_in = torch.tensor([seq_list[i] for i in b_idxs], dtype=torch.long, device=dev)
                            backbone(input_ids=t_in, use_cache=False)
                finally:
                    for hk in hooks:
                        hk.remove()

                cos_means = [float(np.mean(xs)) if xs else 0.0 for xs in cos_acc] if cos_acc is not None else None
                return cap_bufs, sum_x, sum_xx, cos_means

            # Helper: extract periodic hex per-layer 64-bin means across ALL layers.
            def _extract_hex_bins() -> dict[int, Any]:
                h_seqs = [x["ids"] for x in hex_encoded[mk]]
                h_bins_all = [x["c_bins"] for x in hex_encoded[mk]]
                bin_sums = [torch.zeros((64, d_h), dtype=torch.float32, device=dev) for _ in range(n_layers)]
                bin_cnts = torch.zeros(64, dtype=torch.float32, device=dev)
                batches = _group_indices_by_len(h_seqs, batch_size=32)
                cur_bins_flat: Any = None
                cur_valid_mask: Any = None
                hooks = []

                def _make_hex_hook(l_i: int) -> Any:
                    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        if has_bos:
                            h = h[:, 1:, :]
                        flat = h.detach().reshape(-1, d_h).float()
                        valid_h = flat[cur_valid_mask]
                        if valid_h.shape[0] > 0:
                            bin_sums[l_i].index_add_(0, cur_bins_flat, valid_h)
                    return _hook

                for l_i, layer in enumerate(backbone.layers):
                    hooks.append(layer.register_forward_hook(_make_hex_hook(l_i)))
                try:
                    with torch.no_grad():
                        for b_idxs in batches:
                            b_arr = np.concatenate([np.array(h_bins_all[i], dtype=np.int64) for i in b_idxs], axis=0)
                            vm = b_arr >= 0
                            cur_valid_mask = torch.from_numpy(vm).to(dev)
                            cur_bins_flat = torch.from_numpy(b_arr[vm]).to(dev, dtype=torch.long)
                            if cur_bins_flat.numel() > 0:
                                bin_cnts.index_add_(0, cur_bins_flat, torch.ones_like(cur_bins_flat, dtype=torch.float32))
                            t_in = torch.tensor([h_seqs[i] for i in b_idxs], dtype=torch.long, device=dev)
                            backbone(input_ids=t_in, use_cache=False)
                finally:
                    for hk in hooks:
                        hk.remove()

                cnts_cpu = np.maximum(bin_cnts.cpu().numpy(), 1.0)[:, None]
                return {l_i: (bin_sums[l_i].cpu().numpy() / cnts_cpu) for l_i in range(n_layers)}

            # Step A: BF16 Forward on Train (all-layer spectrum + matched-depth acts), Val (matched-depth), Test (all layers)
            t_a0 = time.monotonic()
            tr_seqs = [p["ids"][mk] for p in enc_passages if p["split"] == "train"]
            va_seqs = [p["ids"][mk] for p in enc_passages if p["split"] == "val"]
            te_seqs = [p["ids"][mk] for p in enc_passages if p["split"] == "test"]
            n_tr_toks = split_tok_counts["train"]

            tr_acts, sum_x, sum_xx, cos_means = _extract_split_acts(tr_seqs, matched_set, accumulate_cov_all=True)
            per_layer_spectrum: list[dict[str, Any]] = []
            for l_i in range(n_layers):
                mu_l = sum_x[l_i] / float(n_tr_toks)  # type: ignore[index]
                cov_l = (sum_xx[l_i].double() / float(n_tr_toks)) - torch.outer(mu_l, mu_l)  # type: ignore[index]
                cov_l = 0.5 * (cov_l + cov_l.T)
                eigs = torch.linalg.eigvalsh(cov_l).cpu().numpy()
                sd = vs.compute_spectrum_diagnostics_np(eigs, mean_abs_cos=cos_means[l_i])  # type: ignore[index]
                sd["layer"] = int(l_i)
                per_layer_spectrum.append(sd)
            del sum_x, sum_xx
            torch.cuda.empty_cache()

            va_acts, _, _, _ = _extract_split_acts(va_seqs, matched_set, accumulate_cov_all=False)
            te_acts_all, _, _, _ = _extract_split_acts(te_seqs, set(range(n_layers)), accumulate_cov_all=False)

            # Save matched-depth Train/Val/Test activations to local /tmp for alignment stage.
            m_act_dir = acts_dir / mk
            m_act_dir.mkdir(parents=True, exist_ok=True)
            for d_pos, l_i in enumerate(matched_layers):
                np.save(m_act_dir / f"d{d_pos}_tr.npy", tr_acts[l_i])
                np.save(m_act_dir / f"d{d_pos}_va.npy", va_acts[l_i])
                np.save(m_act_dir / f"d{d_pos}_te.npy", te_acts_all[l_i])
            del tr_acts, va_acts

            # Native BF16 c -> r variance decomposition, top-3 r-basis, top-3 prose basis, & Test cov spectral norms.
            bf16_cr_by_layer: list[dict[str, Any]] = []
            bf16_r_bases: dict[int, Any] = {}
            bf16_prose_bases: dict[int, Any] = {}
            bf16_te_covs: dict[int, Any] = {}
            bf16_te_cov_norms: dict[int, float] = {}
            bf16_te_frob: dict[int, float] = {}

            for l_i in range(n_layers):
                a_te_f32 = te_acts_all[l_i].astype(np.float32)
                cr_d, r_b = vs.compute_c_to_r_variance_decomposition_np(
                    a_te_f32[test_post_mask], test_c_post, test_w_post, n_null=200, seed=202621 + l_i
                )
                cr_d["layer"] = int(l_i)
                bf16_cr_by_layer.append(cr_d)
                bf16_r_bases[l_i] = r_b

                # Top-3 prose PC1-3 & Test covariance on GPU (fast!)
                t_te = torch.from_numpy(a_te_f32).to(dev, dtype=torch.float32)
                bf16_te_frob[l_i] = max(float(torch.linalg.norm(t_te).item()), 1e-12)
                tc = t_te - t_te.mean(dim=0, keepdim=True)
                cov_te = (tc.T @ tc) / float(tc.shape[0])
                cov_te = 0.5 * (cov_te + cov_te.T)
                evals_te, evecs_te = torch.linalg.eigh(cov_te)
                bf16_prose_bases[l_i] = evecs_te[:, -3:].T.flip(dims=[0]).cpu().numpy().astype(np.float64)
                bf16_te_cov_norms[l_i] = max(float(evals_te[-1].item()), 1e-12)
                bf16_te_covs[l_i] = cov_te.cpu()
                del t_te, tc, cov_te, evals_te, evecs_te

            bf16_hex_bins = _extract_hex_bins()
            bf16_hex_summary = {l_i: _compute_hex_rfft_summary_np(bf16_hex_bins[l_i]) for l_i in range(n_layers)}
            del bf16_hex_bins
            print(f"[{mk}] Step A (BF16 spectrum + c->r + hex) done in {time.monotonic()-t_a0:.1f}s", flush=True)

            # Step B: Exact Single-Layer Autograd Henrici Non-Normality across ALL layers (IOI + Prose)
            t_b0 = time.monotonic()
            prose_jac_seqs = [p["ids"][mk] for p in test_passages if p["width"] == 60][:4]
            ioi_jac_seqs = ioi_ids_by_model[mk]
            iso_probes_by_l: dict[int, Any] = {}
            for l_i in range(n_layers):
                rng_p = np.random.default_rng(2026300 + l_i)
                g_p = rng_p.standard_normal((d_h, 8), dtype=np.float64)
                q_p, _ = np.linalg.qr(g_p, mode="reduced")
                iso_probes_by_l[l_i] = q_p.T.copy()  # [8, H]

            def _measure_henrici_suite(prompt_seqs: list[list[int]]) -> dict[int, dict[str, float]]:
                acc: dict[int, dict[str, list[float]]] = {
                    l_i: {
                        "henrici_nn": [],
                        "henrici_nn_unscaled": [],
                        "schur_henrici_nn": [],
                        "schur_henrici_nn_unscaled": [],
                        "skew_ratio": [],
                        "obl_orth_gap": [],
                        "p_obl_opnorm": [],
                    }
                    for l_i in range(n_layers)
                }
                for seq in prompt_seqs:
                    t_ids = torch.tensor([seq], dtype=torch.long, device=dev)
                    s_len = int(t_ids.shape[1])
                    pos_ids = torch.arange(s_len, device=dev).unsqueeze(0)
                    with torch.no_grad():
                        h_cur = backbone.embed_tokens(t_ids)
                        mask_kwargs = {
                            "config": cfg,
                            "inputs_embeds": h_cur,
                            "attention_mask": None,
                            "cache": None,
                            "position_ids": pos_ids,
                        }
                        if is_gemma:
                            ple_all = None
                            if getattr(backbone, "hidden_size_per_layer_input", 0):
                                ple_all = backbone.project_per_layer_inputs(h_cur, backbone.get_per_layer_inputs(t_ids, h_cur))
                            pos_emb_map = {lt: backbone.rotary_emb(h_cur, pos_ids, lt) for lt in backbone.unique_layer_types}
                            m_map = {
                                "full_attention": create_causal_mask(**mask_kwargs),
                                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                            }
                            shared_kv = KVSharingDict()
                        else:
                            pos_emb_q = backbone.rotary_emb(h_cur, pos_ids)
                            m_map = {"full_attention": create_causal_mask(**mask_kwargs)}
                            if getattr(backbone, "has_sliding_layers", False):
                                m_map["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

                    for l_i, layer in enumerate(backbone.layers):
                        lt = layer_types[l_i]
                        q_np = iso_probes_by_l[l_i]
                        q_t = torch.from_numpy(q_np).to(dev, dtype=torch.float32)
                        prefix = h_cur[:, :-1, :].detach()
                        h_last = h_cur[0, -1, :].detach()
                        l_scalar = float(layer.layer_scalar.item()) if (is_gemma and hasattr(layer, "layer_scalar")) else 1.0

                        with torch.enable_grad():
                            hv = h_last.clone().requires_grad_(True)
                            hs = torch.cat([prefix, hv.view(1, 1, -1)], dim=1) if prefix.shape[1] > 0 else hv.view(1, 1, -1)
                            if is_gemma:
                                ple_l = ple_all[:, :, l_i, :] if ple_all is not None else None
                                kv_tmp = KVSharingDict({k: tuple(t.detach() for t in v) for k, v in shared_kv.items()})
                                y_full = layer(
                                    hs,
                                    per_layer_input=ple_l,
                                    shared_kv_states=kv_tmp,
                                    position_embeddings=pos_emb_map[lt],
                                    attention_mask=m_map[lt],
                                    position_ids=pos_ids,
                                )
                            else:
                                y_full = layer(
                                    hs,
                                    attention_mask=m_map[lt],
                                    position_embeddings=pos_emb_q,
                                    position_ids=pos_ids,
                                )
                            y_t = y_full[0] if isinstance(y_full, tuple) else y_full
                            y_delta = y_t[0, -1, :].float() - hv.float()
                            vjp_rows = []
                            for ri in range(8):
                                s_i = torch.dot(y_delta, q_t[ri])
                                g_i = torch.autograd.grad(s_i, hv, retain_graph=(ri + 1 < 8), allow_unused=True)[0]
                                vjp_rows.append(torch.zeros_like(hv, dtype=torch.float32) if g_i is None else g_i.detach().float())
                            w_vjp = torch.stack(vjp_rows, dim=0)  # [8, H]
                        j_q = (w_vjp @ q_t.T).cpu().numpy().astype(np.float64)
                        info = vs.analyze_projected_jacobian_np(j_q)
                        # Exact unscaled update Jacobian J_u = (J_delta - (s - 1)I) / s
                        if abs(l_scalar) > 1e-6:
                            j_u = (j_q - (l_scalar - 1.0) * np.eye(8, dtype=np.float64)) / l_scalar
                            info_u = vs.analyze_projected_jacobian_np(j_u)
                            h_unsc = info_u["henrici_nn"]
                            sh_unsc = info_u["schur_henrici_nn"]
                        else:
                            h_unsc = info["henrici_nn"]
                            sh_unsc = info["schur_henrici_nn"]

                        acc[l_i]["henrici_nn"].append(info["henrici_nn"])
                        acc[l_i]["henrici_nn_unscaled"].append(h_unsc)
                        acc[l_i]["schur_henrici_nn"].append(info["schur_henrici_nn"])
                        acc[l_i]["schur_henrici_nn_unscaled"].append(sh_unsc)
                        acc[l_i]["skew_ratio"].append(info["skew_ratio"])
                        acc[l_i]["obl_orth_gap"].append(info["obl_orth_gap"])
                        acc[l_i]["p_obl_opnorm"].append(info["p_obl_opnorm"])

                        # Advance true unperturbed residual state
                        with torch.no_grad():
                            if is_gemma:
                                ple_l = ple_all[:, :, l_i, :] if ple_all is not None else None
                                y_adv = layer(
                                    h_cur,
                                    per_layer_input=ple_l,
                                    shared_kv_states=shared_kv,
                                    position_embeddings=pos_emb_map[lt],
                                    attention_mask=m_map[lt],
                                    position_ids=pos_ids,
                                )
                            else:
                                y_adv = layer(
                                    h_cur,
                                    attention_mask=m_map[lt],
                                    position_embeddings=pos_emb_q,
                                    position_ids=pos_ids,
                                )
                            h_cur = y_adv[0] if isinstance(y_adv, tuple) else y_adv

                return {
                    l_i: {k: vs._norm_f(float(np.mean(v)), 6) for k, v in acc[l_i].items()}
                    for l_i in range(n_layers)
                }

            hen_ioi = _measure_henrici_suite(ioi_jac_seqs)
            hen_prose = _measure_henrici_suite(prose_jac_seqs)
            per_layer_henrici: list[dict[str, Any]] = []
            for l_i in range(n_layers):
                lay = backbone.layers[l_i]
                l_sc = float(lay.layer_scalar.item()) if (is_gemma and hasattr(lay, "layer_scalar")) else 1.0
                per_layer_henrici.append({
                    "layer": int(l_i),
                    "layer_type": layer_types[l_i],
                    "is_kv_shared": bool(l_i >= first_kv_shared and num_kv_shared > 0),
                    "layer_scalar": vs._norm_f(l_sc, 6),
                    "henrici_nn_ioi": hen_ioi[l_i]["henrici_nn"],
                    "henrici_nn_ioi_unscaled": hen_ioi[l_i]["henrici_nn_unscaled"],
                    "schur_henrici_nn_ioi": hen_ioi[l_i]["schur_henrici_nn"],
                    "schur_henrici_nn_ioi_unscaled": hen_ioi[l_i]["schur_henrici_nn_unscaled"],
                    "skew_ratio_ioi": hen_ioi[l_i]["skew_ratio"],
                    "obl_orth_gap_ioi": hen_ioi[l_i]["obl_orth_gap"],
                    "p_obl_opnorm_ioi": hen_ioi[l_i]["p_obl_opnorm"],
                    "henrici_nn_prose": hen_prose[l_i]["henrici_nn"],
                    "henrici_nn_prose_unscaled": hen_prose[l_i]["henrici_nn_unscaled"],
                    "schur_henrici_nn_prose": hen_prose[l_i]["schur_henrici_nn"],
                    "schur_henrici_nn_prose_unscaled": hen_prose[l_i]["schur_henrici_nn_unscaled"],
                    "skew_ratio_prose": hen_prose[l_i]["skew_ratio"],
                })
            print(f"[{mk}] Step B (exact autograd Henrici across {n_layers} layers) done in {time.monotonic()-t_b0:.1f}s", flush=True)

            # Step C: Cheap <15s unnormalized H_4/H_16/Had.16.3 vs normalized H_8 BF16 cast-error probe
            t_c0 = time.monotonic()
            mid_l = n_layers // 2
            mid_layer = backbone.layers[mid_l]
            probe_tensors: dict[str, Any] = {
                f"{mk}_L{mid_l}_q_proj": mid_layer.self_attn.q_proj.weight[:512, :].detach(),
                f"{mk}_L{mid_l}_down_proj": mid_layer.mlp.down_proj.weight[:512, :].detach(),
                f"{mk}_L{mid_l}_act": torch.from_numpy(te_acts_all[mid_l][:256]).to(dev, dtype=torch.bfloat16),
            }
            if enable_moe and hasattr(mid_layer, "experts"):
                probe_tensors[f"{mk}_L{mid_l}_moe_down0"] = mid_layer.experts.down_proj[0, :512, :].detach()
            cp_m = vs.run_bf16_cast_error_probe_np_or_torch(probe_tensors)
            if cast_probe_matrix_ortho is None:
                cast_probe_matrix_ortho = cp_m["matrix_orthogonality_bf16"]
            cast_h4_h16_ok = cast_h4_h16_ok and bool(cp_m["h4_h16_exact_bf16_ortho"])
            cast_h8_err_ok = cast_h8_err_ok and bool(cp_m["h8_norm_nonzero_bf16_ortho_err"])
            cast_probe_tensors_summary.update(cp_m["tensor_roundtrip_bf16"])
            del probe_tensors
            print(f"[{mk}] Step C (BF16 H4/H16 vs H8 cast-error probe) done in {time.monotonic()-t_c0:.2f}s", flush=True)

            # Step D: PolymerLean 4.50 bpw g=32 Quantization Perturbation (Had.16.3 vs Block-H4 vs RandOrth16)
            t_d0 = time.monotonic()
            quant_targets: list[tuple[str, Any]] = []
            for l_i, layer in enumerate(backbone.layers):
                for name, mod in layer.named_modules():
                    if "router" in name:
                        continue
                    if isinstance(mod, torch.nn.Linear) and int(mod.weight.shape[-1]) % 32 == 0:
                        quant_targets.append((f"L{l_i}.{name}.weight", mod.weight))
                if enable_moe and hasattr(layer, "experts"):
                    for pname in ("gate_up_proj", "down_proj"):
                        par = getattr(layer.experts, pname, None)
                        if par is not None and int(par.shape[-1]) % 32 == 0:
                            quant_targets.append((f"L{l_i}.experts.{pname}", par))

            mem_avail = _mem_available_gib()
            total_qt_gib = sum(p.numel() * p.element_size() for _, p in quant_targets) / float(1024 ** 3)
            use_cpu_backup = mem_avail > (total_qt_gib + 16.0)
            print(
                f"[{mk}] Step D: {len(quant_targets)} quant targets ({total_qt_gib:.2f} GiB), "
                f"MemAvailable={mem_avail:.1f} GiB, cpu_backup={use_cpu_backup}",
                flush=True,
            )
            cpu_backup: list[Any] = [p.detach().cpu().clone() for _, p in quant_targets] if use_cpu_backup else []

            arms_out: dict[str, Any] = {}
            for arm_idx, arm_name in enumerate(vs.QUANT_ARMS):
                t_arm = time.monotonic()
                if arm_idx > 0:
                    if use_cpu_backup:
                        with torch.no_grad():
                            for (_, p_gpu), p_cpu in zip(quant_targets, cpu_backup):
                                p_gpu.copy_(p_cpu, non_blocking=False)
                    else:
                        del model, backbone, quant_targets
                        gc.collect()
                        torch.cuda.empty_cache()
                        model = AutoModelForCausalLM.from_pretrained(
                            mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
                        )
                        model.eval()
                        for p in model.parameters():
                            p.requires_grad_(False)
                        backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
                        quant_targets = []
                        for l_i, layer in enumerate(backbone.layers):
                            for name, mod in layer.named_modules():
                                if "router" in name:
                                    continue
                                if isinstance(mod, torch.nn.Linear) and int(mod.weight.shape[-1]) % 32 == 0:
                                    quant_targets.append((f"L{l_i}.{name}.weight", mod.weight))
                            if enable_moe and hasattr(layer, "experts"):
                                for pname in ("gate_up_proj", "down_proj"):
                                    par = getattr(layer.experts, pname, None)
                                    if par is not None and int(par.shape[-1]) % 32 == 0:
                                        quant_targets.append((f"L{l_i}.experts.{pname}", par))

                rot_t = torch.from_numpy(rot_mats_f64[arm_name]).to(dev, dtype=torch.float32)
                tot_sig = 0.0
                tot_err = 0.0
                for _, p_gpu in quant_targets:
                    s_sq, e_sq = _quant_dequant_tensor_inplace_torch(p_gpu, rot_t)
                    tot_sig += s_sq
                    tot_err += e_sq
                sqnr_db = 10.0 * math.log10(max(tot_sig, 1e-18) / max(tot_err, 1e-18))

                q_te_acts, _, _, _ = _extract_split_acts(te_seqs, set(range(n_layers)), accumulate_cov_all=False)
                q_hex_bins = _extract_hex_bins()

                quant_cr_by_layer: list[dict[str, Any]] = []
                per_layer_drift: list[dict[str, Any]] = []
                active_warps: list[float] = []

                for l_i in range(n_layers):
                    q_f32 = q_te_acts[l_i].astype(np.float32)
                    q_cr, q_r_b = vs.compute_c_to_r_variance_decomposition_np(
                        q_f32[test_post_mask], test_c_post, test_w_post, n_null=0, seed=202621 + l_i
                    )
                    quant_cr_by_layer.append({
                        "layer": int(l_i),
                        "v_c": q_cr["v_c"],
                        "v_w": q_cr["v_w"],
                        "v_r": q_cr["v_r"],
                    })

                    # Subspace overlaps & exact residual / covariance spectral norm drift on GPU
                    t_q = torch.from_numpy(q_f32).to(dev, dtype=torch.float32)
                    t_b = torch.from_numpy(te_acts_all[l_i].astype(np.float32)).to(dev, dtype=torch.float32)
                    res_drift = float(torch.linalg.norm(t_q - t_b).item()) / bf16_te_frob[l_i]
                    tq_c = t_q - t_q.mean(dim=0, keepdim=True)
                    cov_q = (tq_c.T @ tq_c) / float(tq_c.shape[0])
                    cov_q = 0.5 * (cov_q + cov_q.T)
                    evals_q, evecs_q = torch.linalg.eigh(cov_q)
                    q_prose_b = evecs_q[:, -3:].T.flip(dims=[0]).cpu().numpy().astype(np.float64)
                    cov_b = bf16_te_covs[l_i].to(dev, dtype=torch.float32)
                    cov_diff = 0.5 * ((cov_q - cov_b) + (cov_q - cov_b).T)
                    diff_eigs = torch.linalg.eigvalsh(cov_diff)
                    spec_diff = float(torch.max(torch.abs(diff_eigs)).item()) / bf16_te_cov_norms[l_i]

                    ov_r = float(np.sum((q_r_b @ bf16_r_bases[l_i].T) ** 2)) / float(q_r_b.shape[0])
                    ov_p = float(np.sum((q_prose_b @ bf16_prose_bases[l_i].T) ** 2)) / float(q_prose_b.shape[0])

                    per_layer_drift.append({
                        "layer": int(l_i),
                        "residual_rel_l2_drift": vs._norm_f(res_drift, 6),
                        "cov_spectral_rel_drift": vs._norm_f(spec_diff, 6),
                        "r_subspace_overlap": vs._norm_f(max(0.0, min(1.0, ov_r)), 6),
                        "prose_pc3_overlap": vs._norm_f(max(0.0, min(1.0, ov_p)), 6),
                    })

                    del t_q, t_b, tq_c, cov_q, evals_q, evecs_q, cov_b, cov_diff, diff_eigs
                    # Active periodic hex harmonic warp (strictly on native BF16 active harmonics)
                    qh_s = _compute_hex_rfft_summary_np(q_hex_bins[l_i])
                    bh_s = bf16_hex_summary[l_i]
                    for pname in ("P8", "P4", "P2"):
                        bh_p = bh_s["harmonics"].get(pname)
                        if bh_p and bh_p["is_active"]:
                            bp = float(bh_p["power_norm"])
                            qp = float(qh_s["harmonics"][pname]["power_norm"])
                            active_warps.append(abs(qp - bp) / max(bp, 1e-6))

                arms_out[arm_name] = {
                    "weight_sqnr_db": vs._norm_f(sqnr_db, 4),
                    "n_quantized_tensors": len(quant_targets),
                    "n_active_hex_harmonics": int(len(active_warps)),
                    "mean_active_hex_power_warp": vs._norm_opt_f(float(np.mean(active_warps)) if active_warps else None, 6),
                    "quant_cr_by_layer": quant_cr_by_layer,
                    "per_layer_spectral_drift": per_layer_drift,
                }
                del q_te_acts, q_hex_bins, rot_t
                torch.cuda.empty_cache()
                print(
                    f"[{mk}] arm={arm_name} done in {time.monotonic()-t_arm:.1f}s | SQNR={sqnr_db:.2f} dB",
                    flush=True,
                )

            models_out[mk] = {
                "model_id": mid,
                "architecture": arch_info,
                "per_layer_spectrum": per_layer_spectrum,
                "per_layer_henrici": per_layer_henrici,
                "polymer_quant": {
                    "bf16_cr_by_layer": bf16_cr_by_layer,
                    "arms": arms_out,
                },
            }
            if rope_parity is not None:
                models_out[mk]["gemma4_rope_512_parity"] = rope_parity
            if rope_sliding_parity is not None:
                models_out[mk]["gemma4_rope_sliding_parity"] = rope_sliding_parity

            # Full GPU & CPU cleanup before next model!
            del cpu_backup, quant_targets, te_acts_all, bf16_te_covs, bf16_r_bases, bf16_prose_bases, mid_layer
            del model, backbone
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"=== [{mk}] Complete in {time.monotonic()-t_m0:.1f}s | post-clean VRAM={torch.cuda.memory_allocated(0)/1e9:.3f}GB ===",
                flush=True,
            )

        # 3. Cross-Family & Intra-Family Alignment Stage (exact FP64 on H200 GPU, 0 models loaded!)
        t_align = time.monotonic()
        print("\n=== Running FP64 GPU Alignment across 6 ordered pairs x 12 matched depths ===", flush=True)
        unordered_pairs = (
            ("qwen3_14b", "gemma4_26b"),
            ("qwen3_14b", "gemma4_31b"),
            ("gemma4_26b", "gemma4_31b"),
        )
        pairs_out: dict[str, dict[str, Any]] = {
            f"{a}_to_{b}": {"per_depth": []} for a, b in unordered_pairs
        }
        pairs_out.update({
            f"{b}_to_{a}": {"per_depth": []} for a, b in unordered_pairs
        })

        for p_idx, (ma, mb) in enumerate(unordered_pairs):
            la_list = models_out[ma]["architecture"]["matched_depth_layers"]
            lb_list = models_out[mb]["architecture"]["matched_depth_layers"]
            for d_pos in range(NUM_MATCHED_DEPTHS):
                a_tr = np.load(acts_dir / ma / f"d{d_pos}_tr.npy")
                a_va = np.load(acts_dir / ma / f"d{d_pos}_va.npy")
                a_te = np.load(acts_dir / ma / f"d{d_pos}_te.npy")
                b_tr = np.load(acts_dir / mb / f"d{d_pos}_tr.npy")
                b_va = np.load(acts_dir / mb / f"d{d_pos}_va.npy")
                b_te = np.load(acts_dir / mb / f"d{d_pos}_te.npy")
                r_ab, r_ba = _fit_ordered_pair_gpu_f64(
                    a_tr, a_va, a_te, b_tr, b_va, b_te,
                    vs.WHITE_LAMBDA_GRID, vs.RIDGE_ALPHA_GRID,
                    seed=2026600 + p_idx * 100 + d_pos,
                )
                r_ab["depth_idx"] = int(d_pos)
                r_ab["src_layer"] = int(la_list[d_pos])
                r_ab["dst_layer"] = int(lb_list[d_pos])
                r_ba["depth_idx"] = int(d_pos)
                r_ba["src_layer"] = int(lb_list[d_pos])
                r_ba["dst_layer"] = int(la_list[d_pos])
                pairs_out[f"{ma}_to_{mb}"]["per_depth"].append(r_ab)
                pairs_out[f"{mb}_to_{ma}"]["per_depth"].append(r_ba)
            torch.cuda.empty_cache()
            print(f"[align] completed {ma} <-> {mb} ({NUM_MATCHED_DEPTHS} depths)", flush=True)
        print(f"[align] ALL 6 ordered pairs done in {time.monotonic()-t_align:.1f}s", flush=True)

        nvml_res = nvml_mon.stop(vs.ENERGY_DISCLAIMER)
        total_wall = time.monotonic() - t_global_start
        spend_usd = total_wall / 3600.0 * vs.MODAL_H200_HOURLY_USD
        import importlib.metadata as _imeta

        runtime_versions: dict[str, str] = {"python": platform.python_version()}
        for pkg in ("torch", "transformers", "accelerate", "safetensors", "numpy", "scipy", "huggingface-hub", "nvidia-ml-py"):
            try:
                runtime_versions[pkg] = str(_imeta.version(pkg))
            except Exception:
                runtime_versions[pkg] = "unknown"
        vol_sha_prefix = hashlib.sha256(VOLUME_NAME.encode("utf-8")).hexdigest()[:16]

        raw_results: dict[str, Any] = {
            "schema": vs.SCHEMA_ID,
            "corpus_audit": corpus_audit,
            "compute_telemetry": {
                "modal_gpu": "NVIDIA H200 141GB",
                "modal_app_name": MODAL_APP_NAME,
                "modal_hourly_rate_usd": vs.MODAL_H200_HOURLY_USD,
                "total_wall_sec": vs._norm_f(total_wall, 2),
                "estimated_spend_usd": vs._norm_f(spend_usd, 4),
                "hf_hub_offline": True,
                "volume_read_only": True,
                "volume_name_sha256_prefix": vol_sha_prefix,
                "cached_weights_reused": True,
                "runtime_versions": runtime_versions,
                "nvml": nvml_res,
            },
            "models": models_out,
            "alignment": {"pairs": pairs_out},
            "bf16_hadamard_cast_probe": {
                "matrix_orthogonality_bf16": cast_probe_matrix_ortho,
                "tensor_roundtrip_bf16": cast_probe_tensors_summary,
                "h4_h16_exact_bf16_ortho": bool(cast_h4_h16_ok),
                "h8_norm_nonzero_bf16_ortho_err": bool(cast_h8_err_ok),
            },
        }
        assembled = vs.evaluate_results(raw_results)
        print(
            f"\n=== DONE: {assembled['derived']['overall_status']} | "
            f"wall={total_wall:.1f}s | spend=${spend_usd:.4f} (cap <= ${SPEND_CAP_USD:.2f}) | "
            f"NVML={nvml_res['nvml_avg_power_w']:.1f}W / {nvml_res['energy_wh_run']:.4f}Wh ===",
            flush=True,
        )
        return assembled
    finally:
        try:
            shutil.rmtree(acts_dir, ignore_errors=True)
        except Exception:
            pass
        if nvml_mon._initialized:
            nvml_mon.stop(vs.ENERGY_DISCLAIMER)


@app.local_entrypoint()
def main(out_dir: str = str(MODULE_DIR)) -> None:
    """Launch Modal 1x H200 run and write verified results.json, REPORT.md, and SHA256SUMS."""
    sys.path.insert(0, str(MODULE_DIR))
    import verify_scale as vs

    out_p = Path(out_dir).resolve()
    t0 = time.monotonic()
    assembled = run_scale_experiment.remote()
    client_wall = time.monotonic() - t0

    vs.write_regular_file_atomic(out_p / "results.json", vs.pretty_json_bytes(assembled))
    report_md = vs.render_report(assembled)
    vs.write_regular_file_atomic(out_p / "REPORT.md", report_md.encode("utf-8"))
    sums = vs.write_sha256sums(out_p)
    vs.verify_results_bundle(assembled, report_md)

    print(f"Client wall: {client_wall:.1f}s")
    print(f"Overall status: {assembled['derived']['overall_status']}")
    print(f"Payload SHA-256: {assembled['payload_sha256']}")
    for k, v in sorted(sums.items()):
        print(f"  {v}  {k}")
