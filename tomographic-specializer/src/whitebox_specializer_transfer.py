#!/usr/bin/env python3
"""Direction 2 Fusion Harness: Whitebox Specializer Transfer.

Fuses Model Specializer (arXiv:2612.25603v2) group-disjoint LoRA fine-tuning
with Inkling-2 tomographic blueprint-guided rank allocation. Three arms:
  - Uniform_MS_LoRA:         uniform rank r on every attention proj
  - Inkling_Blueprint_WhiteBox: blueprint-weighted ranks (param-matched)
  - Inverted_Prior_Null:      inverse-weighted ranks (param-matched null)

CPU self-test, dry-run plan, tiny CPU smoke-e2e, and full transfer run
(GPU when CUDA is available, CPU otherwise) in this build step.

Usage:
  --self-test       CPU-only synthetic validation (<15s)
  --dry-run-plan    Print param counts + split counts without training
  --smoke-e2e       Tiny synthetic CPU end-to-end run through run_transfer
  (no flag)         Full transfer run (CUDA if available, else CPU)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import gc
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALPHA = 16.0
DEFAULT_R_UNIFORM = 8
R_MAX_MULTIPLIER = 4
PARAM_TOLERANCE = 0.005  # 0.5%
SPEARMAN_THRESHOLD = -0.5

PROJ_KEYS = ("q", "k", "v", "o")

BAND_NAMES = {
    "early": (0.0, 0.33),
    "mid": (0.33, 0.66),
    "late": (0.66, 1.0),
    "pre_loop": (0.0, 0.25),
    "looped": (0.25, 0.75),
    "post_nvfp4": (0.75, 0.92),
    "tail_mxfp8": (0.92, 1.0),
}


def require(condition: bool, message: str) -> None:
    """Fail-closed check. Replaces bare assert for -O parity."""
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# LinearLoRA
# ---------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearLoRA(nn.Module):
    """nn.Linear wrapper with FP32 LoRA adapters over frozen BF16 base.

    r == 0: frozen pass-through, 0 trainable params.
    r > 0:  A Kaiming-uniform, B zero-init, scaling alpha/r.
    """

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float = ALPHA) -> None:
        super().__init__()
        require(rank >= 0, f"rank must be >= 0, got {rank}")
        self.rank = rank
        self.alpha = alpha
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        # Frozen base weight (kept in original dtype, typically BF16)
        self.register_buffer("weight", base_linear.weight.data.clone())
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.data.clone())
        else:
            self.bias = None  # type: ignore[assignment]

        if rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.scaling = alpha / rank
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.scaling = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_dtype = self.weight.dtype
        result = F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            # FP32 LoRA path
            x_fp32 = x.to(torch.float32)
            lora_out = (x_fp32 @ self.lora_A.T @ self.lora_B.T) * self.scaling
            result = result + lora_out.to(base_dtype)
        return result

    def trainable_param_count(self) -> int:
        if self.rank == 0:
            return 0
        return self.rank * self.in_features + self.out_features * self.rank


# ---------------------------------------------------------------------------
# Blueprint loading & depth weight interpolation
# ---------------------------------------------------------------------------

def load_blueprint(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        bp = json.load(f)
    for key in ("blueprint_version", "projection_rank_weights"):
        require(key in bp, f"blueprint missing required key: {key}")
    return bp


def _band_weight(depth_curve: Dict[str, Any], layer_idx: int, num_layers: int) -> Optional[float]:
    """Try to resolve a named band or numeric key for a given layer."""
    if not depth_curve:
        return None
    # Direct integer key
    for k in (str(layer_idx), layer_idx):
        if k in depth_curve:
            return float(depth_curve[k])
    # Named bands
    frac = layer_idx / max(num_layers - 1, 1)
    for band_name, (lo, hi) in BAND_NAMES.items():
        if band_name in depth_curve:
            if lo <= frac < hi or (frac == 1.0 and hi == 1.0):
                return float(depth_curve[band_name])
    return None


def compute_depth_weight(
    depth_curve: Dict[str, Any], layer_idx: int, num_layers: int, src_num_layers: Optional[int] = None
) -> float:
    """Compute depth weight for target layer, interpolating from source if needed.

    Handles: empty dict, direct layer indices, named bands, source-range interpolation.
    """
    if not depth_curve:
        return 1.0

    # Direct hit on target layer index
    w = _band_weight(depth_curve, layer_idx, num_layers)
    if w is not None:
        return w

    # Try interpolation from source range
    if src_num_layers is not None and src_num_layers != num_layers:
        # Map target layer to source layer fractionally
        src_pos = layer_idx / max(num_layers - 1, 1) * (src_num_layers - 1)
        lo = int(math.floor(src_pos))
        hi = min(lo + 1, src_num_layers - 1)
        w_lo = _band_weight(depth_curve, lo, src_num_layers)
        w_hi = _band_weight(depth_curve, hi, src_num_layers)
        if w_lo is not None and w_hi is not None:
            frac = src_pos - lo
            return w_lo * (1 - frac) + w_hi * frac
        if w_lo is not None:
            return w_lo
        if w_hi is not None:
            return w_hi

    # Check if any numeric keys exist at all
    numeric_keys = [k for k in depth_curve if str(k).isdigit()]
    if numeric_keys:
        # Nearest-neighbor fallback
        best_k = min(numeric_keys, key=lambda k: abs(int(k) - layer_idx))
        return float(depth_curve[best_k])

    # Check named bands
    for band_name in BAND_NAMES:
        if band_name in depth_curve:
            return float(depth_curve[band_name])

    return 1.0


def compute_module_weight(
    blueprint: Dict[str, Any], layer_idx: int, proj_key: str, num_layers: int,
    src_num_layers: Optional[int] = None,
) -> float:
    """w(layer, proj) = proj_weight[proj] * depth_weight(layer)."""
    proj_weights = blueprint.get("projection_rank_weights", {})
    pw = float(proj_weights.get(proj_key, 1.0))
    dw = compute_depth_weight(blueprint.get("depth_curve_weights", {}), layer_idx, num_layers, src_num_layers)
    return pw * dw


# ---------------------------------------------------------------------------
# Greedy marginal-parameter rank allocator
# ---------------------------------------------------------------------------

def _greedy_allocate(
    modules: List[Tuple[int, str, int, int]],
    weights: List[float],
    budget: int,
    r_max: int,
) -> List[int]:
    """Greedy marginal-parameter rounding to hit budget within tolerance.

    Ranks are allocated proportional to weights (r_i ∝ w_i), so the rank
    ordering matches the weight ordering. This ensures Blueprint (w) and
    Inverted (1/w) arms produce strongly anti-correlated rank maps.

    Strategy:
    1. Proportional allocation: r_i = w_i * budget / sum(w_j * c_j).
       This makes sum(r_i * c_i) = budget exactly (in continuous space).
    2. Floor to integers, then greedy increment by weight order.
    3. Local search: single +/-1 moves to minimize |total - budget|.
    """
    n = len(modules)
    costs = [m[2] + m[3] for m in modules]
    require(all(c > 0 for c in costs), "all module costs must be positive")

    # Step 1: proportional allocation r_i ∝ w_i
    # sum(r_i * c_i) = k * sum(w_i * c_i) = budget  =>  k = budget / sum(w_i * c_i)
    weighted_cost_sum = sum(max(weights[i], 1e-12) * costs[i] for i in range(n))
    require(weighted_cost_sum > 0, "weighted cost sum is zero")
    k = budget / weighted_cost_sum

    raw_ranks = [max(weights[i], 1e-12) * k for i in range(n)]
    ranks = [max(0, min(int(math.floor(r)), r_max)) for r in raw_ranks]
    total = sum(ranks[i] * costs[i] for i in range(n))

    # Step 2: greedy increment toward budget, prioritized by weight (descending)
    # This preserves the weight ordering in the final ranks.
    order = sorted(range(n), key=lambda i: (-weights[i], i))
    for i in order:
        while ranks[i] < r_max and total + costs[i] <= budget:
            ranks[i] += 1
            total += costs[i]

    # Step 3: local search to minimize |total - budget|
    # Try all single increments and decrements, pick best improvement.
    # Tie-break by weight: prefer moves on higher-weight modules for increments,
    # lower-weight modules for decrements (preserves ordering).
    best_diff = abs(total - budget)
    improved = True
    while improved:
        improved = False
        best_move = None
        for i in range(n):
            if ranks[i] < r_max:
                new_total = total + costs[i]
                new_diff = abs(new_total - budget)
                if new_diff < best_diff:
                    best_diff = new_diff
                    best_move = (i, +1)
                    improved = True
            if ranks[i] > 0:
                new_total = total - costs[i]
                new_diff = abs(new_total - budget)
                if new_diff < best_diff:
                    best_diff = new_diff
                    best_move = (i, -1)
                    improved = True
        if best_move is not None:
            i, delta = best_move
            ranks[i] += delta
            total += delta * costs[i]

    return ranks


def allocate_parameter_matched_ranks(
    modules: List[Tuple[int, str, int, int]],
    blueprint: Dict[str, Any],
    r_uniform: int = DEFAULT_R_UNIFORM,
    num_layers: int = 24,
    src_num_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build 3 exact parameter-matched rank maps.

    Returns dict with keys: uniform, blueprint, inverted, plus metadata.
    """
    require(len(modules) > 0, "modules list is empty")
    r_max = R_MAX_MULTIPLIER * r_uniform

    # Target budget: uniform rank on every module
    B_target = sum(r_uniform * (m[2] + m[3]) for m in modules)
    require(B_target > 0, "target budget is zero")

    # Control arm: uniform allocation
    uniform_ranks = [r_uniform] * len(modules)
    uniform_params = sum(r * (m[2] + m[3]) for r, m in zip(uniform_ranks, modules))

    # Treatment arm: blueprint-weighted allocation
    bp_weights = [
        compute_module_weight(blueprint, m[0], m[1], num_layers, src_num_layers)
        for m in modules
    ]
    bp_ranks = _greedy_allocate(modules, bp_weights, B_target, r_max)
    bp_params = sum(r * (m[2] + m[3]) for r, m in zip(bp_ranks, modules))

    # Null arm: inverted-prior allocation
    inv_weights = [1.0 / max(w, 1e-6) for w in bp_weights]
    inv_ranks = _greedy_allocate(modules, inv_weights, B_target, r_max)
    inv_params = sum(r * (m[2] + m[3]) for r, m in zip(inv_ranks, modules))

    # Verify parameter parity
    bp_diff = abs(bp_params - B_target) / B_target
    inv_diff = abs(inv_params - B_target) / B_target
    require(
        bp_diff <= PARAM_TOLERANCE,
        f"Blueprint param diff {bp_diff:.6f} exceeds tolerance {PARAM_TOLERANCE}",
    )
    require(
        inv_diff <= PARAM_TOLERANCE,
        f"Inverted param diff {inv_diff:.6f} exceeds tolerance {PARAM_TOLERANCE}",
    )

    # Spearman rank correlation between blueprint and inverted ranks
    rho = _spearman(bp_ranks, inv_ranks)

    # Check non-triviality: if blueprint has non-uniform weights, rho must be < -0.5
    bp_weight_set = set(round(w, 6) for w in bp_weights)
    has_nonuniform = len(bp_weight_set) > 1
    if has_nonuniform:
        require(
            rho < SPEARMAN_THRESHOLD,
            f"Spearman rho {rho:.4f} not < {SPEARMAN_THRESHOLD} for non-uniform blueprint",
        )

    return {
        "uniform_ranks": uniform_ranks,
        "blueprint_ranks": bp_ranks,
        "inverted_ranks": inv_ranks,
        "uniform_params": uniform_params,
        "blueprint_params": bp_params,
        "inverted_params": inv_params,
        "target_budget": B_target,
        "blueprint_diff": bp_diff,
        "inverted_diff": inv_diff,
        "spearman_rho": rho,
        "has_nonuniform_weights": has_nonuniform,
        "r_max": r_max,
        "modules": modules,
    }


def _spearman(a: List[float], b: List[float]) -> float:
    """Spearman rank correlation via rank transformation + Pearson."""
    n = len(a)
    require(n == len(b), "spearman inputs have different lengths")
    if n < 2:
        return 0.0
    ra = _rank_data(a)
    rb = _rank_data(b)
    return _pearson(ra, rb)


def _rank_data(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and xs[order[j]] == xs[order[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson(a: List[float], b: List[float]) -> float:
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    da = math.sqrt(sum((a[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((b[i] - mb) ** 2 for i in range(n)))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


# ---------------------------------------------------------------------------
# GSM8K loading & group-disjoint split
# ---------------------------------------------------------------------------

def _normalize_question(q: str) -> str:
    """Normalize question for group key: lowercase, strip non-alnum."""
    q = q.lower().strip()
    q = re.sub(r"[^a-z0-9]+", " ", q)
    return q.strip()


def _extract_subject(q: str) -> str:
    """Extract first proper noun / subject for group key."""
    # Find capitalized words (potential proper nouns)
    words = q.split()
    for w in words:
        clean = re.sub(r"[^A-Za-z]", "", w)
        if clean and clean[0].isupper() and len(clean) > 1:
            return clean.lower()
    # Fallback: first word
    if words:
        return re.sub(r"[^a-z0-9]", "", words[0].lower())
    return "unknown"


def _question_skeleton(q: str) -> str:
    """Replace numbers with N to create a skeleton."""
    return re.sub(r"\d+", "N", _normalize_question(q))


def compute_group_key(question: str) -> str:
    """Deterministic group key: subject + skeleton hash."""
    subject = _extract_subject(question)
    skeleton = _question_skeleton(question)
    h = hashlib.sha256(f"{subject}::{skeleton}".encode("utf-8")).hexdigest()[:16]
    return f"{subject}:{h}"


def load_gsm8k_split(parquet_path: str) -> List[Dict[str, str]]:
    """Load GSM8K parquet via pyarrow."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    require("question" in table.column_names, "parquet missing 'question' column")
    require("answer" in table.column_names, "parquet missing 'answer' column")
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    return [
        {"question": q, "answer": a, "group_key": compute_group_key(q)}
        for q, a in zip(questions, answers)
    ]


def group_disjoint_split(
    train_records: List[Dict[str, str]],
    test_records: List[Dict[str, str]],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Partition train into group-disjoint I_train / I_val, verify vs test."""
    rng = np.random.RandomState(seed)

    # Group train records by group_key
    groups: Dict[str, List[Dict[str, str]]] = {}
    for rec in train_records:
        groups.setdefault(rec["group_key"], []).append(rec)

    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    # Assign whole groups to train or val
    train_groups: List[str] = []
    val_groups: List[str] = []
    train_count = 0
    val_count = 0

    for gk in group_keys:
        sz = len(groups[gk])
        if train_count < n_train and (train_count + sz <= n_train or not val_groups):
            train_groups.append(gk)
            train_count += sz
        elif val_count < n_val:
            val_groups.append(gk)
            val_count += sz
        elif train_count < n_train:
            train_groups.append(gk)
            train_count += sz

    I_train = [r for gk in train_groups for r in groups[gk]]
    I_val = [r for gk in val_groups for r in groups[gk]]

    # Trim to exact sizes (deterministic: take first N after shuffle)
    rng.shuffle(I_train)
    rng.shuffle(I_val)
    I_train = I_train[:n_train]
    I_val = I_val[:n_val]

    # Verify group disjointness
    train_gk = set(r["group_key"] for r in I_train)
    val_gk = set(r["group_key"] for r in I_val)
    test_gk = set(r["group_key"] for r in test_records)

    overlap_tv = train_gk & val_gk
    overlap_ttest = train_gk & test_gk
    overlap_vtest = val_gk & test_gk

    require(len(overlap_tv) == 0, f"train/val group overlap: {len(overlap_tv)}")
    require(len(overlap_ttest) == 0, f"train/test group overlap: {len(overlap_ttest)}")
    require(len(overlap_vtest) == 0, f"val/test group overlap: {len(overlap_vtest)}")

    # Also check exact normalized question disjointness vs test
    test_qnorm = set(_normalize_question(r["question"]) for r in test_records)
    train_qnorm = set(_normalize_question(r["question"]) for r in I_train)
    val_qnorm = set(_normalize_question(r["question"]) for r in I_val)
    q_overlap_train = train_qnorm & test_qnorm
    q_overlap_val = val_qnorm & test_qnorm

    # Subsample test
    test_shuffled = list(test_records)
    rng.shuffle(test_shuffled)
    I_test = test_shuffled[:n_test]

    return {
        "I_train": I_train,
        "I_val": I_val,
        "I_test": I_test,
        "n_train": len(I_train),
        "n_val": len(I_val),
        "n_test": len(I_test),
        "train_groups": len(train_gk),
        "val_groups": len(val_gk),
        "test_groups": len(test_gk),
        "group_overlap_train_val": len(overlap_tv),
        "group_overlap_train_test": len(overlap_ttest),
        "group_overlap_val_test": len(overlap_vtest),
        "qnorm_overlap_train_test": len(q_overlap_train),
        "qnorm_overlap_val_test": len(q_overlap_val),
    }


# ---------------------------------------------------------------------------
# GSM8K answer parsing
# ---------------------------------------------------------------------------

def extract_answer_number(answer: str) -> Optional[float]:
    """Extract numeric answer from GSM8K format. Returns float or None."""
    # Try #### <number>
    m = re.search(r"####\s*(-?[\d,]+\.?\d*)", answer)
    if m:
        return float(m.group(1).replace(",", ""))
    # Fallback: last numeric token
    nums = re.findall(r"-?[\d,]+\.?\d*", answer)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None


def parse_prediction_number(text: str) -> Tuple[Optional[float], bool]:
    """Parse model output. Returns (number, used_strict_hash)."""
    m = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if m:
        return float(m.group(1).replace(",", "")), True
    nums = re.findall(r"-?[\d,]+\.?\d*", text)
    if nums:
        return float(nums[-1].replace(",", "")), False
    return None, False


# ---------------------------------------------------------------------------
# Tiny synthetic model for self-test
# ---------------------------------------------------------------------------

class TinyGQAAttention(nn.Module):
    def __init__(self, d_model: int, kv_dim: int, ranks: Dict[str, int]) -> None:
        super().__init__()
        self.q_proj = LinearLoRA(nn.Linear(d_model, d_model, bias=False), ranks.get("q", 0))
        self.k_proj = LinearLoRA(nn.Linear(d_model, kv_dim, bias=False), ranks.get("k", 0))
        self.v_proj = LinearLoRA(nn.Linear(d_model, kv_dim, bias=False), ranks.get("v", 0))
        self.o_proj = LinearLoRA(nn.Linear(d_model, d_model, bias=False), ranks.get("o", 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        o = self.o_proj(x)
        return o + 0.01 * (q.mean() + k.mean() + v.mean())  # trivial interaction


class TinyGCALayer(nn.Module):
    def __init__(self, d_model: int, kv_dim: int, ranks: Dict[str, int]) -> None:
        super().__init__()
        self.attn = TinyGQAAttention(d_model, kv_dim, ranks)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.attn(x))


class TinyGQATransformer(nn.Module):
    """6-layer synthetic GQA transformer for CPU self-test."""

    def __init__(self, d_model: int = 64, kv_dim: int = 32, num_layers: int = 6,
                 vocab_size: int = 128, ranks_per_layer: Optional[List[Dict[str, int]]] = None) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            r = ranks_per_layer[i] if ranks_per_layer else {k: 0 for k in PROJ_KEYS}
            self.layers.append(TinyGCALayer(d_model, kv_dim, r))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.d_model = d_model
        self.num_layers = num_layers

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)

    def attention_modules(self) -> List[Tuple[int, str, int, int]]:
        """Return [(layer_idx, proj_key, in_features, out_features), ...]."""
        mods = []
        for i, layer in enumerate(self.layers):
            attn = layer.attn
            mods.append((i, "q", attn.q_proj.in_features, attn.q_proj.out_features))
            mods.append((i, "k", attn.k_proj.in_features, attn.k_proj.out_features))
            mods.append((i, "v", attn.v_proj.in_features, attn.v_proj.out_features))
            mods.append((i, "o", attn.o_proj.in_features, attn.o_proj.out_features))
        return mods


# ---------------------------------------------------------------------------
# AST check: zero bare asserts
# ---------------------------------------------------------------------------

def count_bare_asserts(source_path: str) -> int:
    with open(source_path, "r") as f:
        tree = ast.parse(f.read())
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Self-test mode
# ---------------------------------------------------------------------------

def run_self_test(blueprint_path: str, script_path: str) -> Dict[str, Any]:
    """CPU-only self-test. Returns canonical result dict."""
    # Pin CPU kernels to single-threaded execution: multi-threaded reductions
    # are otherwise run-to-run nondeterministic at the 1-ulp level, which would
    # break byte-identical canonical hashes across processes.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    results: Dict[str, Any] = {"mode": "self-test", "checks": {}}

    # Check 0: zero bare asserts
    n_asserts = count_bare_asserts(script_path)
    results["checks"]["zero_bare_asserts"] = {"count": n_asserts, "pass": n_asserts == 0}
    require(n_asserts == 0, f"found {n_asserts} bare assert statements")

    blueprint = load_blueprint(blueprint_path)
    results["blueprint_sha256"] = sha256_file(blueprint_path)

    # Build tiny model info
    d_model, kv_dim, num_layers = 64, 32, 6
    dummy = TinyGQATransformer(d_model, kv_dim, num_layers)
    modules = dummy.attention_modules()
    results["checks"]["tiny_model"] = {
        "d_model": d_model, "kv_dim": kv_dim, "num_layers": num_layers,
        "num_attention_modules": len(modules),
    }

    # Test with existing blueprint (empty depth_curve_weights)
    alloc_empty = allocate_parameter_matched_ranks(modules, blueprint, r_uniform=4, num_layers=num_layers)
    results["checks"]["alloc_empty_depth_curve"] = {
        "uniform_params": alloc_empty["uniform_params"],
        "blueprint_params": alloc_empty["blueprint_params"],
        "inverted_params": alloc_empty["inverted_params"],
        "target_budget": alloc_empty["target_budget"],
        "blueprint_diff": alloc_empty["blueprint_diff"],
        "inverted_diff": alloc_empty["inverted_diff"],
        "spearman_rho": alloc_empty["spearman_rho"],
    }

    # Test with populated depth_curve_weights
    bp_populated = dict(blueprint)
    bp_populated["depth_curve_weights"] = {
        "0": 2.0, "1": 1.5, "2": 1.0, "3": 0.8, "4": 0.5, "5": 0.3,
    }
    alloc_pop = allocate_parameter_matched_ranks(modules, bp_populated, r_uniform=4, num_layers=num_layers)
    results["checks"]["alloc_populated_depth_curve"] = {
        "uniform_params": alloc_pop["uniform_params"],
        "blueprint_params": alloc_pop["blueprint_params"],
        "inverted_params": alloc_pop["inverted_params"],
        "blueprint_diff": alloc_pop["blueprint_diff"],
        "inverted_diff": alloc_pop["inverted_diff"],
        "spearman_rho": alloc_pop["spearman_rho"],
        "blueprint_ranks": alloc_pop["blueprint_ranks"],
        "inverted_ranks": alloc_pop["inverted_ranks"],
    }

    # Also test named bands
    bp_bands = dict(blueprint)
    bp_bands["depth_curve_weights"] = {"early": 2.0, "mid": 1.0, "late": 0.5}
    alloc_bands = allocate_parameter_matched_ranks(modules, bp_bands, r_uniform=4, num_layers=num_layers)
    results["checks"]["alloc_named_bands"] = {
        "blueprint_params": alloc_bands["blueprint_params"],
        "blueprint_diff": alloc_bands["blueprint_diff"],
        "spearman_rho": alloc_bands["spearman_rho"],
    }

    # Parameter parity check
    for tag, alloc in (("empty", alloc_empty), ("populated", alloc_pop), ("bands", alloc_bands)):
        diff_bp = abs(alloc["blueprint_params"] - alloc["target_budget"]) / alloc["target_budget"]
        diff_inv = abs(alloc["inverted_params"] - alloc["target_budget"]) / alloc["target_budget"]
        require(diff_bp <= PARAM_TOLERANCE, f"{tag}: blueprint diff {diff_bp} > {PARAM_TOLERANCE}")
        require(diff_inv <= PARAM_TOLERANCE, f"{tag}: inverted diff {diff_inv} > {PARAM_TOLERANCE}")
    results["checks"]["param_parity"] = {"pass": True, "tolerance": PARAM_TOLERANCE}

    # Spearman check: blueprint vs inverted must be strongly negative
    require(alloc_pop["spearman_rho"] < SPEARMAN_THRESHOLD,
            f"populated: rho {alloc_pop['spearman_rho']} not < {SPEARMAN_THRESHOLD}")
    results["checks"]["spearman_negative"] = {
        "rho_populated": alloc_pop["spearman_rho"],
        "rho_bands": alloc_bands["spearman_rho"],
        "threshold": SPEARMAN_THRESHOLD,
        "pass": True,
    }

    # Group-disjoint split test with synthetic GSM8K-like data
    synthetic_train = [
        {"question": f"Alice has {i} apples. Bob has {i*2} apples. How many total?",
         "answer": f"Alice has {i}. Bob has {i*2}.\n#### {i + i*2}",
         "group_key": compute_group_key(f"Alice has {i} apples. Bob has {i*2} apples. How many total?")}
        for i in range(1, 51)
    ] + [
        {"question": f"Carol sold {i} clips. How many remain if she started with {i*3}?",
         "answer": f"Started with {i*3}, sold {i}.\n#### {i*3 - i}",
         "group_key": compute_group_key(f"Carol sold {i} clips. How many remain if she started with {i*3}?")}
        for i in range(1, 51)
    ]
    synthetic_test = [
        {"question": f"Dave earned ${i} per hour for {i} hours. Total?",
         "answer": f"{i} * {i} = {i*i}.\n#### {i*i}",
         "group_key": compute_group_key(f"Dave earned ${i} per hour for {i} hours. Total?")}
        for i in range(1, 21)
    ]

    split = group_disjoint_split(synthetic_train, synthetic_test, n_train=40, n_val=20, n_test=10, seed=42)
    results["checks"]["group_disjoint"] = {
        "n_train": split["n_train"], "n_val": split["n_val"], "n_test": split["n_test"],
        "overlap_train_val": split["group_overlap_train_val"],
        "overlap_train_test": split["group_overlap_train_test"],
        "overlap_val_test": split["group_overlap_val_test"],
        "pass": (split["group_overlap_train_val"] == 0 and
                 split["group_overlap_train_test"] == 0 and
                 split["group_overlap_val_test"] == 0),
    }
    require(split["group_overlap_train_val"] == 0, "train/val group overlap detected")
    require(split["group_overlap_train_test"] == 0, "train/test group overlap detected")
    require(split["group_overlap_val_test"] == 0, "val/test group overlap detected")

    # Forward/backward + loss decrease + determinism
    torch.manual_seed(42)
    model_a = TinyGQATransformer(d_model, kv_dim, num_layers,
                                  ranks_per_layer=[{"q": 2, "k": 2, "v": 2, "o": 2} for _ in range(num_layers)])
    opt = torch.optim.AdamW(
        [p for p in model_a.parameters() if p.requires_grad], lr=1e-2
    )
    x = torch.randint(0, 128, (4, 16))
    y = torch.randint(0, 128, (4, 16))

    losses = []
    for step in range(5):
        opt.zero_grad()
        logits = model_a(x)
        loss = F.cross_entropy(logits.view(-1, 128), y.view(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    results["checks"]["forward_backward"] = {
        "losses": losses,
        "loss_decreased": losses[-1] < losses[0],
        "pass": losses[-1] < losses[0],
    }
    require(losses[-1] < losses[0], f"loss did not decrease: {losses}")

    # Determinism: same seed -> same result
    torch.manual_seed(137)
    m1 = TinyGQATransformer(d_model, kv_dim, num_layers,
                             ranks_per_layer=[{"q": 2, "k": 2, "v": 2, "o": 2} for _ in range(num_layers)])
    torch.manual_seed(137)
    m2 = TinyGQATransformer(d_model, kv_dim, num_layers,
                             ranks_per_layer=[{"q": 2, "k": 2, "v": 2, "o": 2} for _ in range(num_layers)])
    x_det = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        out1 = m1(x_det)
        out2 = m2(x_det)
    det_equal = bool(torch.allclose(out1, out2))
    results["checks"]["determinism"] = {"pass": det_equal}
    require(det_equal, "non-deterministic forward pass with same seed")

    # LinearLoRA r=0 pass-through check
    base = nn.Linear(16, 8, bias=False)
    lora0 = LinearLoRA(base, rank=0)
    require(lora0.trainable_param_count() == 0, "r=0 LoRA has trainable params")
    x_test = torch.randn(3, 16)
    with torch.no_grad():
        out_base = base(x_test)
        out_lora0 = lora0(x_test)
    require(bool(torch.allclose(out_base, out_lora0, atol=1e-5)), "r=0 LoRA not pass-through")
    results["checks"]["lora_r0_passthrough"] = {"pass": True}

    results["all_passed"] = True
    return results


# ---------------------------------------------------------------------------
# Dry-run plan mode
# ---------------------------------------------------------------------------

def get_qwen25_05b_attention_modules(num_layers: int = 24) -> List[Tuple[int, str, int, int]]:
    """Qwen2.5-0.5B attention module shapes.

    hidden_size=896, num_heads=14, num_kv_heads=2, head_dim=64.
    q_proj: 896 -> 896   (14*64)
    k_proj: 896 -> 128   (2*64)
    v_proj: 896 -> 128   (2*64)
    o_proj: 896 -> 896   (14*64)
    """
    hidden = 896
    q_out = 14 * 64   # 896
    kv_out = 2 * 64   # 128
    mods = []
    for i in range(num_layers):
        mods.append((i, "q", hidden, q_out))
        mods.append((i, "k", hidden, kv_out))
        mods.append((i, "v", hidden, kv_out))
        mods.append((i, "o", q_out, hidden))
    return mods


def run_dry_run_plan(
    blueprint_path: str,
    train_parquet: str,
    test_parquet: str,
    n_train: int = 256,
    n_val: int = 64,
    n_test: int = 128,
    r_uniform: int = DEFAULT_R_UNIFORM,
) -> Dict[str, Any]:
    blueprint = load_blueprint(blueprint_path)
    modules = get_qwen25_05b_attention_modules(24)

    alloc = allocate_parameter_matched_ranks(modules, blueprint, r_uniform=r_uniform, num_layers=24)

    train_records = load_gsm8k_split(train_parquet)
    test_records = load_gsm8k_split(test_parquet)
    split = group_disjoint_split(train_records, test_records, n_train, n_val, n_test, seed=42)

    # Per-proj breakdown
    proj_breakdown: Dict[str, Dict[str, int]] = {}
    for arm_name, ranks in (("uniform", alloc["uniform_ranks"]),
                             ("blueprint", alloc["blueprint_ranks"]),
                             ("inverted", alloc["inverted_ranks"])):
        bd: Dict[str, int] = {k: 0 for k in PROJ_KEYS}
        for (layer, proj, inf, outf), r in zip(modules, ranks):
            bd[proj] += r * (inf + outf)
        proj_breakdown[arm_name] = bd

    return {
        "mode": "dry-run-plan",
        "blueprint_sha256": sha256_file(blueprint_path),
        "model": "Qwen2.5-0.5B",
        "num_layers": 24,
        "num_attention_modules": len(modules),
        "r_uniform": r_uniform,
        "r_max": alloc["r_max"],
        "target_budget": alloc["target_budget"],
        "arms": {
            "Uniform_MS_LoRA": {
                "trainable_params": alloc["uniform_params"],
                "diff_from_target": 0.0,
                "per_proj": proj_breakdown["uniform"],
            },
            "Inkling_Blueprint_WhiteBox": {
                "trainable_params": alloc["blueprint_params"],
                "diff_from_target": alloc["blueprint_diff"],
                "per_proj": proj_breakdown["blueprint"],
            },
            "Inverted_Prior_Null": {
                "trainable_params": alloc["inverted_params"],
                "diff_from_target": alloc["inverted_diff"],
                "per_proj": proj_breakdown["inverted"],
            },
        },
        "spearman_rho_blueprint_vs_inverted": alloc["spearman_rho"],
        "gsm8k_split": {
            "train_total": len(train_records),
            "test_total": len(test_records),
            "I_train": split["n_train"],
            "I_val": split["n_val"],
            "I_test": split["n_test"],
            "train_groups": split["train_groups"],
            "val_groups": split["val_groups"],
            "group_overlap_train_val": split["group_overlap_train_val"],
            "group_overlap_train_test": split["group_overlap_train_test"],
            "group_overlap_val_test": split["group_overlap_val_test"],
            "qnorm_overlap_train_test": split["qnorm_overlap_train_test"],
            "qnorm_overlap_val_test": split["qnorm_overlap_val_test"],
        },
    }


# ---------------------------------------------------------------------------
# Full transfer execution (run_transfer)
# ---------------------------------------------------------------------------

ARM_NAMES = ("Uniform_MS_LoRA", "Inkling_Blueprint_WhiteBox", "Inverted_Prior_Null")
ARM_RANK_KEYS = {
    "Uniform_MS_LoRA": ("uniform_ranks", "uniform_params"),
    "Inkling_Blueprint_WhiteBox": ("blueprint_ranks", "blueprint_params"),
    "Inverted_Prior_Null": ("inverted_ranks", "inverted_params"),
}
PROJ_ATTRS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
SIG_ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42


def resolve_device(spec: str) -> str:
    if spec == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return spec


def set_seed_all(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_grad_ckpt(model: Any, enable: bool) -> None:
    """Enable/disable gradient (activation) checkpointing.

    transformers >=5.0 deprecated gradient_checkpointing_* in favor of
    activation_checkpointing_* (identical semantics); prefer the
    non-deprecated name when present so -W error runs stay clean.
    """
    if enable:
        fn = getattr(model, "activation_checkpointing_enable", None)
        if fn is None:
            fn = model.gradient_checkpointing_enable
    else:
        fn = getattr(model, "activation_checkpointing_disable", None)
        if fn is None:
            fn = model.gradient_checkpointing_disable
    fn()


def get_hf_attention_modules(model: Any) -> Tuple[List[Tuple[int, str, int, int]], int]:
    """[(layer_idx, proj_key, in_features, out_features), ...] from a HF causal LM."""
    layers = model.model.layers
    mods: List[Tuple[int, str, int, int]] = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        for proj, attr in PROJ_ATTRS.items():
            lin = getattr(attn, attr)
            mods.append((i, proj, lin.in_features, lin.out_features))
    return mods, len(layers)


def base_weight_checksum(model: Any) -> str:
    """SHA-256 of first/last layer q_proj.weight + lm_head.weight (FP32 bytes).

    Works whether projections are bare nn.Linear or wrapped in LinearLoRA
    (which exposes the frozen base weight as a .weight buffer).
    """
    layers = model.model.layers
    tensors = [
        layers[0].self_attn.q_proj.weight,
        layers[-1].self_attn.q_proj.weight,
        model.lm_head.weight,
    ]
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().to(torch.float32).cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def count_trainable_params(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def wrap_attention_lora(model: Any, modules: List[Tuple[int, str, int, int]],
                        ranks: List[int], device: str) -> List[Tuple[Any, str, Any]]:
    """Wrap attention projections with LinearLoRA. Returns unwrap handles."""
    require(len(modules) == len(ranks), "modules/ranks length mismatch")
    by_layer: Dict[int, Dict[str, int]] = {}
    for (layer_idx, proj, _inf, _outf), r in zip(modules, ranks):
        by_layer.setdefault(layer_idx, {})[proj] = r
    handles: List[Tuple[Any, str, Any]] = []
    for layer_idx in sorted(by_layer.keys()):
        attn = model.model.layers[layer_idx].self_attn
        for proj, r in sorted(by_layer[layer_idx].items()):
            attr = PROJ_ATTRS[proj]
            orig = getattr(attn, attr)
            require(isinstance(orig, nn.Linear), f"layer {layer_idx} {attr} is not nn.Linear")
            wrapped = LinearLoRA(orig, rank=r)
            wrapped.to(device)
            setattr(attn, attr, wrapped)
            handles.append((attn, attr, orig))
    return handles


def unwrap_attention_lora(handles: List[Tuple[Any, str, Any]]) -> None:
    for attn, attr, orig in handles:
        setattr(attn, attr, orig)


# ---------------------------------------------------------------------------
# GSM8K example construction (prompt / completion / -100 masking)
# ---------------------------------------------------------------------------

def build_gsm8k_prompt(question: str) -> str:
    return "Question: " + question + "\nLet's solve this step by step.\nAnswer:"


def build_example(tokenizer: Any, rec: Dict[str, str], max_len: int) -> Dict[str, Any]:
    """Tokenize prompt + completion; mask ALL prompt tokens with -100."""
    prompt = build_gsm8k_prompt(rec["question"])
    completion = " " + rec["answer"] + tokenizer.eos_token
    p_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    c_ids = list(tokenizer(completion, add_special_tokens=False)["input_ids"])
    require(len(c_ids) >= 1, "completion tokenized to empty")
    if len(p_ids) + len(c_ids) > max_len:
        keep = max_len - len(c_ids)
        if keep >= 1:
            p_ids = p_ids[-keep:]
        else:
            p_ids = []
            c_ids = c_ids[:max_len]
    input_ids = p_ids + c_ids
    require(len(input_ids) >= 2, "example too short after truncation")
    labels = [-100] * len(p_ids) + list(c_ids)
    n_answer = sum(1 for t in labels if t != -100)
    require(n_answer >= 1, "example has zero unmasked answer tokens")
    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_ids": p_ids,
        "question": rec["question"],
        "answer": rec["answer"],
    }


def collate_left_pad(examples: List[Dict[str, Any]], pad_id: int, device: str,
                     field: str = "input_ids", label_field: Optional[str] = "labels"
                     ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    maxlen = max(len(e[field]) for e in examples)
    b = len(examples)
    input_ids = torch.full((b, maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((b, maxlen), dtype=torch.long)
    labels = torch.full((b, maxlen), -100, dtype=torch.long) if label_field else None
    for i, e in enumerate(examples):
        ids = e[field]
        L = len(ids)
        input_ids[i, maxlen - L:] = torch.tensor(ids, dtype=torch.long)
        attn[i, maxlen - L:] = 1
        if labels is not None and label_field is not None:
            labels[i, maxlen - L:] = torch.tensor(e[label_field], dtype=torch.long)
    return (
        input_ids.to(device),
        attn.to(device),
        labels.to(device) if labels is not None else None,
    )


def masked_token_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-token NLL (shifted), -100 positions zeroed. logits (B,L,V), labels (B,L)."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    tok_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).view(shift_labels.shape)
    return tok_loss * (shift_labels != -100).float()


def evaluate_answer_nll(model: Any, examples: List[Dict[str, Any]], batch_size: int,
                        device: str, pad_id: int) -> List[float]:
    """Batched left-padded per-example mean NLL over answer tokens only."""
    was_training = model.training
    model.eval()
    per_example: List[float] = []
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            chunk = examples[i:i + batch_size]
            input_ids, attn, labels = collate_left_pad(chunk, pad_id, device)
            require(labels is not None, "labels missing in NLL collate")
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            tok_loss = masked_token_nll(logits, labels)
            mask = (labels[:, 1:] != -100).float()
            counts = mask.sum(dim=1)
            require(bool((counts >= 1).all()), "eval example with zero answer tokens")
            sums = tok_loss.sum(dim=1)
            per_example.extend((sums / counts).detach().cpu().tolist())
    if was_training:
        model.train()
    return per_example


def generate_test_predictions(model: Any, tokenizer: Any, examples: List[Dict[str, Any]],
                              max_new_tokens: int, batch_size: int, device: str) -> List[str]:
    """Batched left-padded greedy generation (do_sample=False, use_cache=True)."""
    import copy

    was_training = model.training
    model.eval()
    pad_id = tokenizer.eos_token_id
    require(pad_id is not None, "tokenizer has no eos_token_id")
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    gen_cfg.max_new_tokens = max_new_tokens
    gen_cfg.use_cache = True
    gen_cfg.pad_token_id = pad_id
    preds: List[str] = []
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            chunk = examples[i:i + batch_size]
            input_ids, attn, _ = collate_left_pad(chunk, pad_id, device,
                                                  field="prompt_ids", label_field=None)
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                generation_config=gen_cfg,
            )
            new_tokens = out[:, input_ids.shape[1]:]
            preds.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    tokenizer.padding_side = old_side
    if was_training:
        model.train()
    return preds


def score_predictions(examples: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """Strict (#### <num>) and numeric (fallback last number) exact match."""
    strict_correct: List[int] = []
    numeric_correct: List[int] = []
    for e, p in zip(examples, preds):
        gm = re.search(r"####\s*(-?[\d,]+\.?\d*)", e["answer"])
        gold_strict = float(gm.group(1).replace(",", "")) if gm else None
        pm = re.search(r"####\s*(-?[\d,]+\.?\d*)", p)
        pred_strict = float(pm.group(1).replace(",", "")) if pm else None
        strict_ok = (pred_strict is not None and gold_strict is not None
                     and pred_strict == gold_strict)
        pred_num, _used_strict = parse_prediction_number(p)
        gold_num = extract_answer_number(e["answer"])
        numeric_ok = (pred_num is not None and gold_num is not None and pred_num == gold_num)
        strict_correct.append(1 if strict_ok else 0)
        numeric_correct.append(1 if numeric_ok else 0)
    n = max(len(strict_correct), 1)
    return {
        "per_example_correct_strict": strict_correct,
        "per_example_correct_numeric": numeric_correct,
        "exact_match_strict": sum(strict_correct) / n,
        "exact_match_numeric": sum(numeric_correct) / n,
    }


def evaluate_model_full(model: Any, tokenizer: Any, val_examples: List[Dict[str, Any]],
                        test_examples: List[Dict[str, Any]], args: Any, device: str) -> Dict[str, Any]:
    pad_id = tokenizer.eos_token_id
    val_nlls = evaluate_answer_nll(model, val_examples, args.eval_batch_size, device, pad_id)
    test_nlls = evaluate_answer_nll(model, test_examples, args.eval_batch_size, device, pad_id)
    if args.max_new_tokens > 0:
        preds = generate_test_predictions(model, tokenizer, test_examples,
                                          args.max_new_tokens, args.eval_batch_size, device)
    else:
        preds = [""] * len(test_examples)
    scores = score_predictions(test_examples, preds)
    val_mean, _ = mean_std(val_nlls)
    test_mean, _ = mean_std(test_nlls)
    return {
        "val_answer_nll": val_mean,
        "val_ppl": math.exp(min(val_mean, 100.0)),
        "test_answer_nll": test_mean,
        "test_ppl": math.exp(min(test_mean, 100.0)),
        "val_per_example_nll": val_nlls,
        "test_per_example_nll": test_nlls,
        "test_predictions": preds,
        "test_exact_match_strict": scores["exact_match_strict"],
        "test_exact_match_numeric": scores["exact_match_numeric"],
        "test_per_example_correct_strict": scores["per_example_correct_strict"],
        "test_per_example_correct_numeric": scores["per_example_correct_numeric"],
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def mean_std(xs: List[float]) -> Tuple[float, float]:
    n = len(xs)
    require(n >= 1, "mean_std of empty list")
    m = sum(xs) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def make_cosine_schedule(optimizer: Any, total_steps: int, warmup_ratio: float = 0.1) -> Any:
    warm = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        progress = float(step - warm) / float(max(1, total_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_lora_arm(model: Any, train_examples: List[Dict[str, Any]], args: Any,
                   device: str, pad_id: int, seed: int) -> Tuple[Any, Any, List[float]]:
    """AdamW + cosine schedule (10% warmup) + grad clip 1.0 + grad accumulation.

    Deterministic per-seed batch shuffling via np.random.RandomState(seed).
    Loss is masked answer-token NLL (prompt tokens are -100).
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    require(len(trainable) > 0, "no trainable params in train_lora_arm")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = make_cosine_schedule(opt, args.steps)
    rng = np.random.RandomState(seed)
    n = len(train_examples)
    require(n > 0, "empty training set")

    def stream() -> Any:
        while True:
            perm = rng.permutation(n)
            for i in range(0, n, args.batch_size):
                yield perm[i:i + args.batch_size]

    batches = stream()
    model.train()
    losses: List[float] = []
    for _step in range(args.steps):
        opt.zero_grad()
        step_loss = 0.0
        for _accum in range(args.grad_accum):
            idxs = next(batches)
            chunk = [train_examples[int(j)] for j in idxs]
            input_ids, attn, labels = collate_left_pad(chunk, pad_id, device)
            require(labels is not None, "labels missing in train collate")
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            tok_loss = masked_token_nll(logits, labels)
            mask = (labels[:, 1:] != -100).float()
            counts = float(mask.sum())
            require(counts >= 1.0, "training batch with zero answer tokens")
            loss = tok_loss.sum() / counts
            (loss / args.grad_accum).backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss / args.grad_accum)
    return opt, sched, losses


# ---------------------------------------------------------------------------
# Paired statistics (exact Wilcoxon, exact McNemar, bootstrap CI)
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank_exact(diffs: List[float]) -> Dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank p-value via subset-sum DP.

    Zero differences dropped (wilcox method); ties get average ranks
    (doubled to stay integral for the DP).
    """
    d = [float(x) for x in diffs if x != 0.0]
    n = len(d)
    if n == 0:
        return {"n": 0, "W_plus": 0.0, "p_two_sided_exact": 1.0}
    ranks = _rank_data([abs(x) for x in d])
    r2 = [int(round(2.0 * r)) for r in ranks]
    total2 = sum(r2)
    obs2 = sum(r for r, x in zip(r2, d) if x > 0)
    dp = [0] * (total2 + 1)
    dp[0] = 1
    for r in r2:
        for s in range(total2, r - 1, -1):
            if dp[s - r]:
                dp[s] += dp[s - r]
    lo = min(obs2, total2 - obs2)
    cum = sum(dp[:lo + 1])
    p = min(1.0, 2.0 * cum / float(2 ** n))
    return {"n": n, "W_plus": obs2 / 2.0, "p_two_sided_exact": p}


def mcnemar_exact(b: int, c: int) -> Dict[str, Any]:
    """Exact two-sided McNemar (binomial) p-value on discordant pairs."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_two_sided_exact": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return {"b": b, "c": c, "p_two_sided_exact": min(1.0, 2.0 * tail)}


def bootstrap_mean_ci(diffs: List[float], n_resample: int = BOOTSTRAP_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> Tuple[float, float, float]:
    """Percentile bootstrap CI of the mean diff. Returns (lo, hi, mean)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    require(n >= 1, "bootstrap needs at least one diff")
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_resample, n))
    means = arr[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
            float(arr.mean()))


def law4_verdict(paired: Dict[str, Any]) -> Tuple[str, str]:
    """Honest Law-4 verdict from paired significance & direction only."""
    iu = paired["inkling_vs_uniform"]
    ii = paired["inkling_vs_inverted"]

    def nll_better(t: Dict[str, Any]) -> bool:
        return (t["wilcoxon"]["p_two_sided_exact"] < SIG_ALPHA
                and t["mean_nll_diff_a_minus_b"] < 0)

    def nll_worse(t: Dict[str, Any]) -> bool:
        return (t["wilcoxon"]["p_two_sided_exact"] < SIG_ALPHA
                and t["mean_nll_diff_a_minus_b"] > 0)

    if nll_worse(iu) or nll_worse(ii):
        return ("FALSIFIED_REVERSED",
                "Inkling arm significantly higher NLL than a control arm (paired Wilcoxon)")
    if nll_better(iu) and not nll_worse(ii):
        return ("PASS_TRANSFER",
                "Inkling significantly lower NLL than Uniform and not worse than Inverted null")
    if nll_better(iu) or nll_better(ii):
        return ("PARTIAL_TRANSFER",
                "Inkling significantly lower NLL than exactly one control arm")
    mc = iu["mcnemar_numeric_em"]
    if mc["p_two_sided_exact"] < SIG_ALPHA and mc["b"] > mc["c"]:
        return ("PARTIAL_TRANSFER",
                "NLL tie but Inkling wins significantly more per-example exact matches vs Uniform")
    return ("NULL_NO_DIFFERENCE",
            "No paired significant NLL or exact-match difference between arms")


# ---------------------------------------------------------------------------
# run_transfer: full execution protocol
# ---------------------------------------------------------------------------

def run_transfer(args: Any, model: Any = None, tokenizer: Any = None,
                 train_records: Optional[List[Dict[str, str]]] = None,
                 test_records: Optional[List[Dict[str, str]]] = None,
                 mode: str = "full") -> Dict[str, Any]:
    """Full transfer run. Inject model/tokenizer/records for --smoke-e2e."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    script_path = os.path.abspath(__file__)
    blueprint_path = args.blueprint
    if not os.path.exists(blueprint_path):
        blueprint_path = os.path.join(os.path.dirname(script_path), args.blueprint)
    blueprint = load_blueprint(blueprint_path)

    device = resolve_device(args.device)
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if use_cuda else torch.float32

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=dtype, local_files_only=True
        )
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    pad_id = tokenizer.eos_token_id
    require(pad_id is not None, "tokenizer missing eos_token_id")

    ref_checksum = base_weight_checksum(model)
    modules, num_layers = get_hf_attention_modules(model)
    alloc = allocate_parameter_matched_ranks(
        modules, blueprint, r_uniform=args.r_uniform, num_layers=num_layers
    )

    if train_records is None:
        train_records = load_gsm8k_split(args.train_parquet)
    if test_records is None:
        test_records = load_gsm8k_split(args.test_parquet)
    split = group_disjoint_split(train_records, test_records,
                                 args.n_train, args.n_val, args.n_test, seed=42)
    I_train, I_val, I_test = split["I_train"], split["I_val"], split["I_test"]

    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]
    require(len(seeds) >= 1, "no seeds provided")

    train_examples = [build_example(tokenizer, r, args.max_len) for r in I_train]
    val_examples = [build_example(tokenizer, r, args.max_len) for r in I_val]
    test_examples = [build_example(tokenizer, r, args.max_len) for r in I_test]

    def split_sha(recs: List[Dict[str, str]]) -> str:
        return sha256_obj([{"question": r["question"], "answer": r["answer"]} for r in recs])

    result: Dict[str, Any] = {
        "mode": mode,
        "script_sha256": sha256_file(script_path),
        "blueprint_sha256": sha256_file(blueprint_path),
        "model_path": args.model_path,
        "device": device,
        "dtype": str(dtype),
        "num_layers": num_layers,
        "num_attention_modules": len(modules),
        "r_uniform": args.r_uniform,
        "r_max": alloc["r_max"],
        "seeds": seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_len": args.max_len,
        "max_new_tokens": args.max_new_tokens,
        "eval_batch_size": args.eval_batch_size,
        "grad_ckpt": bool(args.grad_ckpt),
        "alloc": {
            "target_budget": alloc["target_budget"],
            "spearman_rho_blueprint_vs_inverted": alloc["spearman_rho"],
            "blueprint_diff": alloc["blueprint_diff"],
            "inverted_diff": alloc["inverted_diff"],
            "planned_params": {arm: alloc[ARM_RANK_KEYS[arm][1]] for arm in ARM_NAMES},
        },
        "split": {
            "n_train": split["n_train"], "n_val": split["n_val"], "n_test": split["n_test"],
            "train_groups": split["train_groups"], "val_groups": split["val_groups"],
            "group_overlap_train_val": split["group_overlap_train_val"],
            "group_overlap_train_test": split["group_overlap_train_test"],
            "group_overlap_val_test": split["group_overlap_val_test"],
            "qnorm_overlap_train_test": split["qnorm_overlap_train_test"],
            "qnorm_overlap_val_test": split["qnorm_overlap_val_test"],
            "I_train_sha256": split_sha(I_train),
            "I_val_sha256": split_sha(I_val),
            "I_test_sha256": split_sha(I_test),
        },
        "base_weight_integrity": {
            "reference_sha256": ref_checksum,
            "verified_before_each_arm_seed": 0,
            "drift_detected": False,
        },
        "arms": {},
    }

    # ---- Zero-shot base (evaluated once) ----
    base_metrics = evaluate_model_full(model, tokenizer, val_examples, test_examples, args, device)
    result["ZeroShot_Base"] = base_metrics

    # ---- Arms 1-3 x seeds ----
    checksum_checks = 0
    for arm in ARM_NAMES:
        rank_key, param_key = ARM_RANK_KEYS[arm]
        ranks = alloc[rank_key]
        planned = alloc[param_key]
        per_seed: Dict[str, Any] = {}
        for seed in seeds:
            set_seed_all(seed)
            checksum_now = base_weight_checksum(model)
            require(checksum_now == ref_checksum,
                    f"base weight drift detected before {arm}/seed={seed}")
            checksum_checks += 1

            handles = wrap_attention_lora(model, modules, ranks, device)
            actual = count_trainable_params(model)
            require(actual == planned,
                    f"{arm} seed={seed}: trainable {actual} != planned {planned}")

            if args.grad_ckpt:
                model.config.use_cache = False
                set_grad_ckpt(model, True)
                model.enable_input_require_grads()

            opt, sched, losses = train_lora_arm(model, train_examples, args, device, pad_id, seed)

            if args.grad_ckpt:
                set_grad_ckpt(model, False)
                model.config.use_cache = True
            model.eval()

            metrics = evaluate_model_full(model, tokenizer, val_examples, test_examples, args, device)
            metrics.update({
                "seed": seed,
                "train_loss_start": losses[0],
                "train_loss_end": losses[-1],
                "trainable_params_planned": planned,
                "trainable_params_actual": actual,
                "base_checksum_ok": True,
            })
            per_seed[str(seed)] = metrics

            unwrap_attention_lora(handles)
            require(count_trainable_params(model) == 0,
                    f"{arm} seed={seed}: trainable params remain after unwrap")
            del opt, sched
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        agg: Dict[str, Any] = {}
        for key in ("val_answer_nll", "test_answer_nll", "test_exact_match_strict",
                    "test_exact_match_numeric", "train_loss_start", "train_loss_end"):
            vals = [per_seed[str(s)][key] for s in seeds]
            m, sd = mean_std(vals)
            agg[key + "_mean"] = m
            agg[key + "_std"] = sd
        agg["val_ppl_mean"] = math.exp(min(agg["val_answer_nll_mean"], 100.0))
        agg["test_ppl_mean"] = math.exp(min(agg["test_answer_nll_mean"], 100.0))
        result["arms"][arm] = {"per_seed": per_seed, "aggregate": agg}

    result["base_weight_integrity"]["verified_before_each_arm_seed"] = checksum_checks

    # ---- Unfloored + floored deltas vs base ----
    base_em_strict = base_metrics["test_exact_match_strict"]
    base_em_numeric = base_metrics["test_exact_match_numeric"]
    base_nll = base_metrics["test_answer_nll"]
    deltas: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        agg = result["arms"][arm]["aggregate"]
        d_em_s = agg["test_exact_match_strict_mean"] - base_em_strict
        d_em_n = agg["test_exact_match_numeric_mean"] - base_em_numeric
        d_nll = base_nll - agg["test_answer_nll_mean"]
        deltas[arm] = {
            "delta_em_strict_unfloored": d_em_s,
            "delta_em_numeric_unfloored": d_em_n,
            "delta_nll_gain_unfloored": d_nll,
            "delta_em_strict_floored": max(0.0, d_em_s),
            "delta_em_numeric_floored": max(0.0, d_em_n),
            "delta_nll_gain_floored": max(0.0, d_nll),
        }
    result["deltas_vs_base"] = deltas

    # ---- Paired tests (arm vs arm), per-example seed-averaged ----
    def arm_example_nll(arm: str) -> List[float]:
        ps = result["arms"][arm]["per_seed"]
        mat = [ps[str(s)]["test_per_example_nll"] for s in seeds]
        return [sum(col) / len(col) for col in zip(*mat)]

    def arm_example_correct(arm: str) -> List[int]:
        ps = result["arms"][arm]["per_seed"]
        mat = [ps[str(s)]["test_per_example_correct_numeric"] for s in seeds]
        return [1 if (sum(col) / len(col)) >= 0.5 else 0 for col in zip(*mat)]

    base_ex_nll = base_metrics["test_per_example_nll"]
    pairs = [
        ("inkling_vs_uniform", "Inkling_Blueprint_WhiteBox", "Uniform_MS_LoRA"),
        ("inkling_vs_inverted", "Inkling_Blueprint_WhiteBox", "Inverted_Prior_Null"),
        ("uniform_vs_inverted", "Uniform_MS_LoRA", "Inverted_Prior_Null"),
    ]
    paired: Dict[str, Any] = {}
    for name, a, b in pairs:
        na, nb = arm_example_nll(a), arm_example_nll(b)
        diffs = [x - y for x, y in zip(na, nb)]
        w = wilcoxon_signed_rank_exact(diffs)
        lo, hi, mdiff = bootstrap_mean_ci(diffs)
        ca, cb = arm_example_correct(a), arm_example_correct(b)
        b_disc = sum(1 for x, y in zip(ca, cb) if x == 1 and y == 0)
        c_disc = sum(1 for x, y in zip(ca, cb) if x == 0 and y == 1)
        mc = mcnemar_exact(b_disc, c_disc)
        diffs_base = [x - y for x, y in zip(na, base_ex_nll)]
        paired[name] = {
            "arm_a": a,
            "arm_b": b,
            "mean_nll_diff_a_minus_b": mdiff,
            "wilcoxon": w,
            "bootstrap_ci95_mean_diff": [lo, hi],
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "mcnemar_numeric_em": mc,
            "arm_a_vs_base_wilcoxon": wilcoxon_signed_rank_exact(diffs_base),
        }
    result["paired_tests"] = paired

    verdict, verdict_reason = law4_verdict(paired)
    result["verdict"] = verdict
    result["verdict_reason"] = verdict_reason
    result["verdict_rule"] = (
        "FALSIFIED_REVERSED if Inkling significantly worse (Wilcoxon p<0.05, higher NLL) "
        "than Uniform or Inverted; PASS_TRANSFER if significantly better than Uniform and not "
        "worse than Inverted; PARTIAL_TRANSFER if better than exactly one control or wins "
        "McNemar EM vs Uniform on an NLL tie; else NULL_NO_DIFFERENCE."
    )

    # ---- Flush-before-teardown & CUDA memory verification ----
    peak_vram_mib = (torch.cuda.max_memory_allocated() / float(1024 ** 2)) if use_cuda else 0.0
    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        post_bytes = torch.cuda.memory_allocated()
        require(post_bytes == 0, f"CUDA memory not fully released: {post_bytes} bytes")
    else:
        post_bytes = 0
    result["peak_vram_mib"] = peak_vram_mib
    result["post_teardown_allocated_bytes"] = post_bytes

    # ---- Outputs ----
    os.makedirs(args.out_dir, exist_ok=True)
    verdict_path = os.path.join(args.out_dir, "TRANSFER_VERDICT.json")
    canonical = json.dumps(result, sort_keys=True, indent=2, default=str)
    with open(verdict_path, "w") as f:
        f.write(canonical)
    md_path = os.path.join(args.out_dir, "FINDINGS_DIR2_TRANSFER.md")
    with open(md_path, "w") as f:
        f.write(render_findings_md(result))
    print(f"TRANSFER_VERDICT written: {verdict_path}", file=sys.stderr)
    print(f"FINDINGS written: {md_path}", file=sys.stderr)
    print(f"VERDICT: {verdict} ({verdict_reason})", file=sys.stderr)
    return result


def render_findings_md(result: Dict[str, Any]) -> str:
    """FINDINGS_DIR2_TRANSFER.md, <= 35 lines."""
    L: List[str] = []
    L.append("# FINDINGS_DIR2_TRANSFER.md")
    L.append("")
    L.append(f"- Mode: `{result['mode']}` | Device: `{result['device']}` | Dtype: `{result['dtype']}`")
    L.append(f"- Script SHA-256: `{result['script_sha256']}`")
    L.append(f"- Blueprint SHA-256: `{result['blueprint_sha256']}`")
    L.append(f"- Model: `{result['model_path']}` ({result['num_layers']} layers, "
             f"{result['num_attention_modules']} attn modules, r_uniform={result['r_uniform']})")
    L.append(f"- Seeds: {result['seeds']} | Steps: {result['steps']} | "
             f"Split: train={result['split']['n_train']} val={result['split']['n_val']} "
             f"test={result['split']['n_test']} (group overlaps: "
             f"{result['split']['group_overlap_train_val']}/"
             f"{result['split']['group_overlap_train_test']}/"
             f"{result['split']['group_overlap_val_test']})")
    L.append(f"- Base-weight integrity: {result['base_weight_integrity']['verified_before_each_arm_seed']} "
             f"checksum verifications, drift_detected="
             f"{result['base_weight_integrity']['drift_detected']}")
    L.append("")
    L.append("## Parameter parity (planned == actual, exact)")
    L.append("| Arm | Planned | Actual (all seeds) | Test NLL mean | Test PPL | EM strict | EM numeric |")
    L.append("|---|---|---|---|---|---|---|")
    b = result["ZeroShot_Base"]
    L.append(f"| ZeroShot_Base | 0 | 0 | {b['test_answer_nll']:.4f} | {b['test_ppl']:.2f} | "
             f"{b['test_exact_match_strict']:.4f} | {b['test_exact_match_numeric']:.4f} |")
    for arm in ARM_NAMES:
        a = result["arms"][arm]
        agg = a["aggregate"]
        planned = result["alloc"]["planned_params"][arm]
        actuals = sorted({v["trainable_params_actual"] for v in a["per_seed"].values()})
        L.append(f"| {arm} | {planned} | {actuals} | {agg['test_answer_nll_mean']:.4f} | "
                 f"{agg['test_ppl_mean']:.2f} | {agg['test_exact_match_strict_mean']:.4f} | "
                 f"{agg['test_exact_match_numeric_mean']:.4f} |")
    L.append("")
    L.append("## Deltas vs base (unfloored / floored)")
    L.append("| Arm | dEM strict | dEM numeric | dNLL gain | floored dEM num | floored dNLL |")
    L.append("|---|---|---|---|---|---|")
    for arm in ARM_NAMES:
        d = result["deltas_vs_base"][arm]
        L.append(f"| {arm} | {d['delta_em_strict_unfloored']:+.4f} | "
                 f"{d['delta_em_numeric_unfloored']:+.4f} | {d['delta_nll_gain_unfloored']:+.4f} | "
                 f"{d['delta_em_numeric_floored']:.4f} | {d['delta_nll_gain_floored']:.4f} |")
    L.append("")
    L.append("## Paired tests (per-example, seed-averaged)")
    L.append("| Comparison | mean dNLL (a-b) | Wilcoxon p | Boot CI95 | McNemar b/c | McNemar p |")
    L.append("|---|---|---|---|---|---|")
    for name, t in result["paired_tests"].items():
        ci = t["bootstrap_ci95_mean_diff"]
        mc = t["mcnemar_numeric_em"]
        L.append(f"| {name} | {t['mean_nll_diff_a_minus_b']:+.4f} | "
                 f"{t['wilcoxon']['p_two_sided_exact']:.4g} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                 f"{mc['b']}/{mc['c']} | {mc['p_two_sided_exact']:.4g} |")
    L.append("")
    L.append(f"## Verdict: **{result['verdict']}**")
    L.append(f"- {result['verdict_reason']}")
    L.append(f"- Peak VRAM: {result['peak_vram_mib']:.1f} MiB | "
             f"post-teardown allocated bytes: {result['post_teardown_allocated_bytes']}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Smoke end-to-end: tiny synthetic CPU run through the exact run_transfer path
# ---------------------------------------------------------------------------

def run_smoke_e2e(args: Any) -> Dict[str, Any]:
    """Tiny 6-layer HF Qwen2 + 20-item synthetic GSM8K set, CPU, 2 seeds, 4 steps."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    cfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).to(torch.float32)

    subjects = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Heidi",
                "Ivan", "Judy", "Karl", "Lena", "Mona", "Ned", "Olga", "Pete",
                "Quinn", "Rosa", "Seth", "Tara"]

    def make_item(i: int) -> Dict[str, str]:
        s = subjects[i]
        a = (i * 7) % 13 + 2
        b = (i * 5) % 11 + 1
        q = f"{s} has {a} apples and buys {b} more. How many apples does {s} have now?"
        ans = f"{s} starts with {a}. Buys {b} more. {a} + {b} = {a + b}.\n#### {a + b}"
        return {"question": q, "answer": ans, "group_key": compute_group_key(q)}

    items = [make_item(i) for i in range(20)]
    train_pool, test_pool = items[:16], items[16:]

    smoke_args = argparse.Namespace(**{**vars(args), **dict(
        device="cpu", seeds="42,137", steps=4, batch_size=2, grad_accum=1,
        n_train=12, n_val=4, n_test=4, max_len=128, max_new_tokens=12,
        eval_batch_size=4, r_uniform=4, grad_ckpt=True, lr=1e-3,
    )})
    result = run_transfer(smoke_args, model=model, tokenizer=tokenizer,
                          train_records=train_pool, test_records=test_pool,
                          mode="smoke-e2e")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Whitebox Specializer Transfer Harness")
    parser.add_argument("--self-test", action="store_true", help="CPU-only self-test")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print plan without training")
    parser.add_argument("--smoke-e2e", action="store_true",
                        help="Tiny synthetic CPU end-to-end run through run_transfer")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", default="auto", help="auto -> cuda:0 if available else cpu")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--blueprint", default="INKLING2_SPECIALIZATION_BLUEPRINT.json")
    parser.add_argument("--train-parquet", default="openai/gsm8k")
    parser.add_argument("--test-parquet", default="openai/gsm8k")
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--n-test", type=int, default=128)
    parser.add_argument("--r-uniform", type=int, default=DEFAULT_R_UNIFORM)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--seeds", default="42,137,2026")
    parser.add_argument("--grad-ckpt", action="store_true", default=True)
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    script_path = os.path.abspath(__file__)
    blueprint_path = os.path.join(os.path.dirname(script_path), args.blueprint)
    if not os.path.exists(blueprint_path):
        blueprint_path = args.blueprint

    if args.self_test:
        result = run_self_test(blueprint_path, script_path)
        canonical = json.dumps(result, sort_keys=True, indent=2, default=str)
        print(canonical)
        out_path = os.path.join(args.out_dir, "SELF_TEST_RESULT.json")
        with open(out_path, "w") as f:
            f.write(canonical)
        result_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        print(f"\nSELF_TEST_SHA256: {result_sha}", file=sys.stderr)
        return

    if args.dry_run_plan:
        result = run_dry_run_plan(
            blueprint_path, args.train_parquet, args.test_parquet,
            args.n_train, args.n_val, args.n_test, args.r_uniform,
        )
        canonical = json.dumps(result, sort_keys=True, indent=2, default=str)
        print(canonical)
        out_path = os.path.join(args.out_dir, "DRY_RUN_PLAN.json")
        with open(out_path, "w") as f:
            f.write(canonical)
        return

    if args.smoke_e2e:
        result = run_smoke_e2e(args)
        summary = {
            "mode": result["mode"],
            "verdict": result["verdict"],
            "verdict_reason": result["verdict_reason"],
            "device": result["device"],
            "seeds": result["seeds"],
            "steps": result["steps"],
            "peak_vram_mib": result["peak_vram_mib"],
            "post_teardown_allocated_bytes": result["post_teardown_allocated_bytes"],
            "base_weight_integrity": result["base_weight_integrity"],
            "param_parity": {
                arm: {
                    "planned": result["alloc"]["planned_params"][arm],
                    "actual": sorted({v["trainable_params_actual"]
                                      for v in result["arms"][arm]["per_seed"].values()}),
                }
                for arm in ARM_NAMES
            },
        }
        print(json.dumps(summary, sort_keys=True, indent=2, default=str))
        return

    # Full transfer run (GPU if CUDA available, else CPU)
    run_transfer(args, mode="full")


if __name__ == "__main__":
    main()
