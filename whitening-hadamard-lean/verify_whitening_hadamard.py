#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Deterministic, Zero-Float, Pure-Q Verifier for `WhiteningHadamard` (Lean 4.36.0).

Enforces:
  1. Hardened lstat + O_NOFOLLOW + fstat inode-parity ancestor directory-fd walk
     (defeating VFS directory-symlink traversal), LF-only UTF-8 decoding, and atomic temp-file writes.
  2. Strict RFC-8259 JSON parsing rejecting duplicate keys, NaN/Infinity, floats in exact payloads,
     -0.0, float underflow/overflow, and bool/int conflation (`strict_json_eq(True, 1) is False`).
  3. Lexer-grade Lean 4.36.0 static audit with nested block comments, raw/interpolated strings,
     guillemet identifiers, forbidden token/command checks, vacuous-theorem detection, and 1-to-1
     `VerifyAxioms.lean` mapping across all 272 explicit public declarations.
  4. Live isolated `/tmp` Lean 4.36.0 `lake build` (0 warnings, `packages=[]`), `leanchecker --fresh`,
     `VerifyAxioms.lean` (`<= [propext, Quot.sound]`, 0 `Classical.choice`, 0 `sorryAx`), full-env
     `Lean.collectAxioms` audit, and 24 kernel-pinned milestone theorem signatures.
  5. Independent exact-Q (`fractions.Fraction` / `int`, 0-float) cross-check oracles for all modules,
     4 R5 scientific boundary controls, alias-aware Python AST self-audit, and 28 adversarial tamper tests.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from typing import Any


SCHEMA_ID = "whitening_hadamard_lean_stage1_v1"
EXPECTED_LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_LEAN_VERSION_SUBSTR = "Lean (version 4.36.0,"
MAX_INT_DIGITS = 1000

LEAN_LIBRARY_MODULE_FILES: tuple[str, ...] = (
    "WhiteningHadamard/FieldQ.lean",
    "WhiteningHadamard/WhiteningGauge.lean",
    "WhiteningHadamard/GramSchmidtQR.lean",
    "WhiteningHadamard/BlockHadamardContraction.lean",
)

EXPECTED_LEAN_FILES: tuple[str, ...] = (
    "WhiteningHadamard.lean",
    *LEAN_LIBRARY_MODULE_FILES,
    "VerifyAxioms.lean",
)

EXPECTED_META_FILES: tuple[str, ...] = (
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
)

FORBIDDEN_LEAN_TOKENS: frozenset[str] = frozenset({
    "sorry",
    "sorryAx",
    "admit",
    "axiom",
    "native_decide",
    "run_cmd",
    "run_elab",
    "addDecl",
    "attribute",
    "instance",
    "export",
    "notation",
    "set_option",
    "dsimp",
    "simp",
    "opaque",
    "macro",
    "macro_rules",
    "elab",
    "syntax",
    "unsafe",
    "grind",
    "variable",
    "include",
    "omit",
    "private",
    "protected",
    "noncomputable",
    "open",
    "partial",
    "scoped",
    "local",
    "mutual",
    "lemma",
    "example",
    "class",
    "deriving",
    "infix",
    "infixl",
    "infixr",
    "prefix",
    "postfix",
    "universe",
    "universes",
    "Classical",
})

ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
FORBIDDEN_AXIOM_SUBSTRINGS: tuple[str, ...] = (
    "Classical.choice",
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)

MILESTONE_TYPE_PINS: tuple[tuple[str, str], ...] = (
    (
        "WhiteningHadamard.whitened_dotProd_orth_invariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (k d : Nat) (Q : WhiteningHadamard.Mat F k k), WhiteningHadamard.HasOrthonormalCols F k k Q → ∀ (W : WhiteningHadamard.Mat F k d) (x y : Fin d → F.R), WhiteningHadamard.dotProd F k (WhiteningHadamard.matVec F k k Q (WhiteningHadamard.matVec F k d W x)) (WhiteningHadamard.matVec F k k Q (WhiteningHadamard.matVec F k d W y)) = WhiteningHadamard.dotProd F k (WhiteningHadamard.matVec F k d W x) (WhiteningHadamard.matVec F k d W y)",
    ),
    (
        "WhiteningHadamard.whitened_sqNorm_orth_invariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (k d : Nat) (Q : WhiteningHadamard.Mat F k k), WhiteningHadamard.HasOrthonormalCols F k k Q → ∀ (W : WhiteningHadamard.Mat F k d) (x : Fin d → F.R), WhiteningHadamard.sqNorm F k (WhiteningHadamard.matVec F k k Q (WhiteningHadamard.matVec F k d W x)) = WhiteningHadamard.sqNorm F k (WhiteningHadamard.matVec F k d W x)",
    ),
    (
        "WhiteningHadamard.mahalanobis_whitened_gram_equivariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (n k d : Nat) (X : WhiteningHadamard.Mat F n d) (W : WhiteningHadamard.Mat F k d) (G : WhiteningHadamard.Mat F d d), (∀ (a b : Fin d), WhiteningHadamard.matMul F d k d (WhiteningHadamard.matTranspose F W) W a b = G a b) → ∀ (Q : WhiteningHadamard.Mat F k k), WhiteningHadamard.HasOrthonormalCols F k k Q → ∀ (i j : Fin n), WhiteningHadamard.matMul F n k n (WhiteningHadamard.matMul F n k k (WhiteningHadamard.matMul F n d k X (WhiteningHadamard.matTranspose F W)) (WhiteningHadamard.matTranspose F Q)) (WhiteningHadamard.matMul F k d n (WhiteningHadamard.matMul F k k d Q W) (WhiteningHadamard.matTranspose F X)) i j = WhiteningHadamard.matMul F n d n (WhiteningHadamard.matMul F n d d X G) (WhiteningHadamard.matTranspose F X) i j",
    ),
    (
        "WhiteningHadamard.gl_whitened_gram_equivariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (n d k : Nat) (X : WhiteningHadamard.Mat F n d) (W : WhiteningHadamard.Mat F d k) (A Ainv : WhiteningHadamard.Mat F d d), WhiteningHadamard.IsInvertiblePair F d A Ainv → ∀ (Q : WhiteningHadamard.Mat F k k), WhiteningHadamard.HasOrthonormalCols F k k Q → (∀ (i j : Fin n), WhiteningHadamard.matMul F n k n (WhiteningHadamard.matMul F n d k (WhiteningHadamard.matMul F n d d X A) (WhiteningHadamard.matMul F d k k (WhiteningHadamard.matMul F d d k Ainv W) (WhiteningHadamard.matTranspose F Q))) (WhiteningHadamard.matTranspose F (WhiteningHadamard.matMul F n d k (WhiteningHadamard.matMul F n d d X A) (WhiteningHadamard.matMul F d k k (WhiteningHadamard.matMul F d d k Ainv W) (WhiteningHadamard.matTranspose F Q)))) i j = WhiteningHadamard.matMul F n k n (WhiteningHadamard.matMul F n d k X W) (WhiteningHadamard.matTranspose F (WhiteningHadamard.matMul F n d k X W)) i j) ∧ WhiteningHadamard.matTrace F n (WhiteningHadamard.matMul F n k n (WhiteningHadamard.matMul F n d k (WhiteningHadamard.matMul F n d d X A) (WhiteningHadamard.matMul F d k k (WhiteningHadamard.matMul F d d k Ainv W) (WhiteningHadamard.matTranspose F Q))) (WhiteningHadamard.matTranspose F (WhiteningHadamard.matMul F n d k (WhiteningHadamard.matMul F n d d X A) (WhiteningHadamard.matMul F d k k (WhiteningHadamard.matMul F d d k Ainv W) (WhiteningHadamard.matTranspose F Q))))) = WhiteningHadamard.matTrace F n (WhiteningHadamard.matMul F n k n (WhiteningHadamard.matMul F n d k X W) (WhiteningHadamard.matTranspose F (WhiteningHadamard.matMul F n d k X W))) ∧ WhiteningHadamard.frobSq F n k (WhiteningHadamard.matMul F n d k (WhiteningHadamard.matMul F n d d X A) (WhiteningHadamard.matMul F d k k (WhiteningHadamard.matMul F d d k Ainv W) (WhiteningHadamard.matTranspose F Q))) = WhiteningHadamard.frobSq F n k (WhiteningHadamard.matMul F n d k X W)",
    ),
    (
        "WhiteningHadamard.matTrace_orth_conj",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d : Nat) (Q : WhiteningHadamard.Mat F d d), WhiteningHadamard.HasOrthonormalCols F d d Q → ∀ (M : WhiteningHadamard.Mat F d d), WhiteningHadamard.matTrace F d (WhiteningHadamard.matMul F d d d (WhiteningHadamard.matMul F d d d Q M) (WhiteningHadamard.matTranspose F Q)) = WhiteningHadamard.matTrace F d M",
    ),
    (
        "WhiteningHadamard.frobSq_orth_biinvariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (m n : Nat) (Q : WhiteningHadamard.Mat F m m), WhiteningHadamard.HasOrthonormalCols F m m Q → ∀ (R : WhiteningHadamard.Mat F n n), WhiteningHadamard.IsOrthogonal F n R → ∀ (M : WhiteningHadamard.Mat F m n), WhiteningHadamard.frobSq F m n (WhiteningHadamard.matMul F m n n (WhiteningHadamard.matMul F m m n Q M) R) = WhiteningHadamard.frobSq F m n M",
    ),
    (
        "WhiteningHadamard.whitened_bisector_margin_invariant",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (k d : Nat) (Q : WhiteningHadamard.Mat F k k), WhiteningHadamard.HasOrthonormalCols F k k Q → ∀ (W : WhiteningHadamard.Mat F k d) (A Ainv : WhiteningHadamard.Mat F d d), WhiteningHadamard.IsInvertiblePair F d A Ainv → ∀ (u1 u2 : Fin k → F.R) (b1 b2 : F.R) (x : Fin d → F.R), WhiteningHadamard.hyperplaneMargin F k (WhiteningHadamard.matVec F k k Q u1) b1 (WhiteningHadamard.matVec F k d (WhiteningHadamard.matMul F k d d (WhiteningHadamard.matMul F k k d Q W) Ainv) (WhiteningHadamard.matVec F d d A x)) = WhiteningHadamard.hyperplaneMargin F k u1 b1 (WhiteningHadamard.matVec F k d W x) ∧ (WhiteningHadamard.hyperplaneMargin F k (WhiteningHadamard.matVec F k k Q u1) b1 (WhiteningHadamard.matVec F k d (WhiteningHadamard.matMul F k d d (WhiteningHadamard.matMul F k k d Q W) Ainv) (WhiteningHadamard.matVec F d d A x)) = WhiteningHadamard.hyperplaneMargin F k (WhiteningHadamard.matVec F k k Q u2) b2 (WhiteningHadamard.matVec F k d (WhiteningHadamard.matMul F k d d (WhiteningHadamard.matMul F k k d Q W) Ainv) (WhiteningHadamard.matVec F d d A x)) ↔ WhiteningHadamard.hyperplaneMargin F k u1 b1 (WhiteningHadamard.matVec F k d W x) = WhiteningHadamard.hyperplaneMargin F k u2 b2 (WhiteningHadamard.matVec F k d W x))",
    ),
    (
        "WhiteningHadamard.scaled_procrustes_anisotropy_lb",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d : Nat) (sigma : Fin d → F.R) (p q : Fin d), p ≠ q → F.le F.zero (sigma p) → F.le F.zero (sigma q) → ∀ (s : F.R) (R : WhiteningHadamard.Mat F d d), WhiteningHadamard.HasOrthonormalCols F d d R → F.le (F.sq (F.sub (sigma p) (sigma q))) (F.mul (F.ofNat 2) (WhiteningHadamard.frobSq F d d (WhiteningHadamard.matSub F (WhiteningHadamard.matScale F s R) (WhiteningHadamard.matDiag F d sigma))))",
    ),
    (
        "WhiteningHadamard.anisotropic_diag14_separation_witness_q",
        "(∀ (s : WhiteningHadamard.QRat) (R : WhiteningHadamard.Mat WhiteningHadamard.qField 2 2), WhiteningHadamard.IsOrthogonal WhiteningHadamard.qField 2 R → WhiteningHadamard.qField.le (WhiteningHadamard.qMk 9 2 ⋯) (WhiteningHadamard.frobSq WhiteningHadamard.qField 2 2 (WhiteningHadamard.matSub WhiteningHadamard.qField (WhiteningHadamard.matScale WhiteningHadamard.qField s R) WhiteningHadamard.diag14Mat)) ∧ WhiteningHadamard.qField.lt WhiteningHadamard.qZero (WhiteningHadamard.frobSq WhiteningHadamard.qField 2 2 (WhiteningHadamard.matSub WhiteningHadamard.qField (WhiteningHadamard.matScale WhiteningHadamard.qField s R) WhiteningHadamard.diag14Mat))) ∧ WhiteningHadamard.frobSq WhiteningHadamard.qField 2 2 (WhiteningHadamard.matSub WhiteningHadamard.qField (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 WhiteningHadamard.diag14Mat WhiteningHadamard.zca14Mat) (WhiteningHadamard.matId WhiteningHadamard.qField 2)) = WhiteningHadamard.qZero ∧ WhiteningHadamard.frobSq WhiteningHadamard.qField 2 2 (WhiteningHadamard.matSub WhiteningHadamard.qField (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 WhiteningHadamard.diag14Mat (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 WhiteningHadamard.zca14Mat WhiteningHadamard.rot345Mat)) (WhiteningHadamard.matTranspose WhiteningHadamard.qField (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 WhiteningHadamard.diag14Mat (WhiteningHadamard.matMul WhiteningHadamard.qField 2 2 2 WhiteningHadamard.zca14Mat WhiteningHadamard.rot345Mat)))) (WhiteningHadamard.matId WhiteningHadamard.qField 2)) = WhiteningHadamard.qZero",
    ),
    (
        "WhiteningHadamard.pell_d8_incentre_vs_centroid_witness_q",
        "WhiteningHadamard.qField.div (WhiteningHadamard.qOfInt 2) (WhiteningHadamard.qField.mul (WhiteningHadamard.qOfInt 8) (WhiteningHadamard.qOfInt 9)) = WhiteningHadamard.qField.sq (WhiteningHadamard.qMk 1 6 ⋯) ∧ WhiteningHadamard.qField.div WhiteningHadamard.qOne (WhiteningHadamard.qField.add WhiteningHadamard.qOne (WhiteningHadamard.qField.mul (WhiteningHadamard.qOfInt 8) (WhiteningHadamard.qMk 1 6 ⋯))) = WhiteningHadamard.qMk 3 7 ⋯ ∧ WhiteningHadamard.qField.lt (WhiteningHadamard.qMk 1 9 ⋯) (WhiteningHadamard.qMk 3 7 ⋯)",
    ),
    (
        "WhiteningHadamard.spanProj_pythagorean_parseval",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d m : Nat) (U : Fin m → Fin d → F.R), WhiteningHadamard.IsPairwiseOrth F d m U → (∀ (j : Fin m), WhiteningHadamard.sqNorm F d (U j) ≠ F.zero) → ∀ (v : Fin d → F.R), WhiteningHadamard.sqNorm F d v = F.add (WhiteningHadamard.sqNorm F d (WhiteningHadamard.spanProj F d m U v)) (WhiteningHadamard.sqNorm F d (WhiteningHadamard.vecSub F d v (WhiteningHadamard.spanProj F d m U v))) ∧ WhiteningHadamard.sqNorm F d (WhiteningHadamard.spanProj F d m U v) = WhiteningHadamard.finSum F m fun j => F.div (F.sq (WhiteningHadamard.dotProd F d (U j) v)) (WhiteningHadamard.sqNorm F d (U j))",
    ),
    (
        "WhiteningHadamard.gsBasis_mutual_orth",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d k : Nat) (V : Fin k → Fin d → F.R), (∀ (j : Fin k), WhiteningHadamard.sqNorm F d (WhiteningHadamard.gsBasis F d k V j) ≠ F.zero) → WhiteningHadamard.IsPairwiseOrth F d k (WhiteningHadamard.gsBasis F d k V)",
    ),
    (
        "WhiteningHadamard.gs_qr_factorization",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d k : Nat) (V : WhiteningHadamard.Mat F d k) (l : Fin d) (j : Fin k), WhiteningHadamard.matMul F d k k (WhiteningHadamard.gsMatU F d k V) (WhiteningHadamard.gsMatR F d k V) l j = V l j",
    ),
    (
        "WhiteningHadamard.gs_gram_factorization",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (d k : Nat) (V : WhiteningHadamard.Mat F d k), (∀ (j : Fin k), WhiteningHadamard.sqNorm F d (WhiteningHadamard.gsColVecs F d k V j) ≠ F.zero) → ∀ (a b : Fin k), WhiteningHadamard.matMul F k d k (WhiteningHadamard.matTranspose F V) V a b = WhiteningHadamard.matMul F k k k (WhiteningHadamard.matMul F k k k (WhiteningHadamard.matTranspose F (WhiteningHadamard.gsMatR F d k V)) (WhiteningHadamard.gsMatD F d k V)) (WhiteningHadamard.gsMatR F d k V) a b",
    ),
    (
        "WhiteningHadamard.gs_three_vec_witness_q",
        "WhiteningHadamard.sqNorm WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨0, ⋯⟩) = WhiteningHadamard.qOfInt 2 ∧ WhiteningHadamard.sqNorm WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨1, ⋯⟩) = WhiteningHadamard.qMk 3 2 ⋯ ∧ WhiteningHadamard.sqNorm WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨2, ⋯⟩) = WhiteningHadamard.qMk 4 3 ⋯ ∧ WhiteningHadamard.dotProd WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨0, ⋯⟩) (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨1, ⋯⟩) = WhiteningHadamard.qZero ∧ WhiteningHadamard.dotProd WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨0, ⋯⟩) (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨2, ⋯⟩) = WhiteningHadamard.qZero ∧ WhiteningHadamard.dotProd WhiteningHadamard.qField 3 (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨1, ⋯⟩) (WhiteningHadamard.gsColVecs WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV ⟨2, ⋯⟩) = WhiteningHadamard.qZero ∧ WhiteningHadamard.frobSq WhiteningHadamard.qField 3 3 (WhiteningHadamard.matSub WhiteningHadamard.qField WhiteningHadamard.gsWitnessMatV (WhiteningHadamard.matMul WhiteningHadamard.qField 3 3 3 (WhiteningHadamard.gsMatU WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV) (WhiteningHadamard.gsMatR WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV))) = WhiteningHadamard.qZero ∧ WhiteningHadamard.frobSq WhiteningHadamard.qField 3 3 (WhiteningHadamard.matSub WhiteningHadamard.qField (WhiteningHadamard.matMul WhiteningHadamard.qField 3 3 3 (WhiteningHadamard.matTranspose WhiteningHadamard.qField WhiteningHadamard.gsWitnessMatV) WhiteningHadamard.gsWitnessMatV) (WhiteningHadamard.matMul WhiteningHadamard.qField 3 3 3 (WhiteningHadamard.matMul WhiteningHadamard.qField 3 3 3 (WhiteningHadamard.matTranspose WhiteningHadamard.qField (WhiteningHadamard.gsMatR WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV)) (WhiteningHadamard.gsMatD WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV)) (WhiteningHadamard.gsMatR WhiteningHadamard.qField 3 3 WhiteningHadamard.gsWitnessMatV))) = WhiteningHadamard.qZero",
    ),
    (
        "WhiteningHadamard.h4_gram",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (a b : Fin 4), WhiteningHadamard.matMul F 4 4 4 (WhiteningHadamard.matTranspose F (WhiteningHadamard.h4Unnorm F)) (WhiteningHadamard.h4Unnorm F) a b = F.mul (F.ofNat 4) (WhiteningHadamard.matId F 4 a b)",
    ),
    (
        "WhiteningHadamard.h16_gram",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (a b : Fin 16), WhiteningHadamard.matMul F 16 16 16 (WhiteningHadamard.matTranspose F (WhiteningHadamard.h16Unnorm F)) (WhiteningHadamard.h16Unnorm F) a b = F.mul (F.ofNat 16) (WhiteningHadamard.matId F 16 a b)",
    ),
    (
        "WhiteningHadamard.sqNorm_h4",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (x : Fin 4 → F.R), WhiteningHadamard.sqNorm F 4 (WhiteningHadamard.matVec F 4 4 (WhiteningHadamard.h4Unnorm F) x) = F.mul (F.ofNat 4) (WhiteningHadamard.sqNorm F 4 x)",
    ),
    (
        "WhiteningHadamard.sqNorm_h16",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (x : Fin 16 → F.R), WhiteningHadamard.sqNorm F 16 (WhiteningHadamard.matVec F 16 16 (WhiteningHadamard.h16Unnorm F) x) = F.mul (F.ofNat 16) (WhiteningHadamard.sqNorm F 16 x)",
    ),
    (
        "WhiteningHadamard.sqNorm_blockH4",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (k : Nat) (x : Fin (4 * k) → F.R), WhiteningHadamard.sqNorm F (4 * k) (WhiteningHadamard.blockH4 F k x) = F.mul (F.ofNat 4) (WhiteningHadamard.sqNorm F (4 * k) x)",
    ),
    (
        "WhiteningHadamard.sqNorm_contraction_le",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (n : Nat) (c : F.R), F.le F.zero c → F.le c F.one → ∀ (x : Fin n → F.R), F.le (WhiteningHadamard.sqNorm F n (WhiteningHadamard.vecScale F n c x)) (WhiteningHadamard.sqNorm F n x)",
    ),
    (
        "WhiteningHadamard.iterated_contraction_monotone",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (n : Nat) (c : F.R), F.le F.zero c → F.le c F.one → ∀ (m k : Nat), m ≤ k → ∀ (x : Fin n → F.R), F.le (F.mul (F.pow c (2 * k)) (WhiteningHadamard.sqNorm F n x)) (F.mul (F.pow c (2 * m)) (WhiteningHadamard.sqNorm F n x))",
    ),
    (
        "WhiteningHadamard.groupQuantSqError_monotone",
        "∀ (F : WhiteningHadamard.OrderedCharZeroField) (M1 M2 L : F.R), F.le F.zero M1 → F.le M1 M2 → F.lt F.zero L → F.le (WhiteningHadamard.groupQuantSqError F M1 L) (WhiteningHadamard.groupQuantSqError F M2 L)",
    ),
    (
        "WhiteningHadamard.hadamard_spike_spreading_witness_q",
        "(∀ (i : Fin 4), WhiteningHadamard.matVec WhiteningHadamard.qField 4 4 (WhiteningHadamard.h4Unnorm WhiteningHadamard.qField) WhiteningHadamard.spike4Vec i = WhiteningHadamard.qOfInt 4) ∧ WhiteningHadamard.coordEnergyFrac WhiteningHadamard.qField 4 WhiteningHadamard.spike4Vec ⟨0, ⋯⟩ = WhiteningHadamard.qOne ∧ WhiteningHadamard.coordEnergyFrac WhiteningHadamard.qField 4 (WhiteningHadamard.matVec WhiteningHadamard.qField 4 4 (WhiteningHadamard.h4Unnorm WhiteningHadamard.qField) WhiteningHadamard.spike4Vec) ⟨0, ⋯⟩ = WhiteningHadamard.qMk 1 4 ⋯ ∧ WhiteningHadamard.coordEnergyFrac WhiteningHadamard.qField 16 WhiteningHadamard.spike16Vec ⟨0, ⋯⟩ = WhiteningHadamard.qOne ∧ WhiteningHadamard.coordEnergyFrac WhiteningHadamard.qField 16 (WhiteningHadamard.matVec WhiteningHadamard.qField 16 16 (WhiteningHadamard.h16Unnorm WhiteningHadamard.qField) WhiteningHadamard.spike16Vec) ⟨0, ⋯⟩ = WhiteningHadamard.qMk 1 16 ⋯ ∧ WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 4) (WhiteningHadamard.qOfInt 8) = WhiteningHadamard.qMk 1 16 ⋯ ∧ WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 2) (WhiteningHadamard.qOfInt 8) = WhiteningHadamard.qMk 1 64 ⋯ ∧ WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 1) (WhiteningHadamard.qOfInt 8) = WhiteningHadamard.qMk 1 256 ⋯ ∧ WhiteningHadamard.qField.lt (WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 1) (WhiteningHadamard.qOfInt 8)) (WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 2) (WhiteningHadamard.qOfInt 8)) ∧ WhiteningHadamard.qField.lt (WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 2) (WhiteningHadamard.qOfInt 8)) (WhiteningHadamard.groupQuantSqError WhiteningHadamard.qField (WhiteningHadamard.qOfInt 4) (WhiteningHadamard.qOfInt 8))",
    ),
)

LEAK_NEEDLES: tuple[str, ...] = (
    "/home" + "/",
    "/Users" + "/",
    "C:\\" + "Users\\",
    "/workspace" + "/",
    "git" + "hub.com/",
    "gh" + "p_",
    "sk-" + "proj-",
    "hf" + "_",
)

STANDALONE_INTERNAL_NEEDLES: tuple[str, ...] = (
    "Track" + " S",
    "EXP-" + "Q",
    "PARENT_" + "PROTOCOL.md",
    "PARENT_" + "LITERATURE.md",
    "PROTOCOL_" + "ADDENDUM.md",
    "KG" + "_",
    "KG" + "-",
    "SOP" + "-",
    "CS" + "-",
)

PURE_Q_FUNCTION_NAMES: frozenset[str] = frozenset({
    "_q",
    "q_div",
    "q_pow",
    "q_dot",
    "q_sq_norm",
    "q_mat_transpose",
    "q_mat_mul",
    "q_mat_vec",
    "q_mat_sub",
    "q_mat_scale",
    "q_mat_id",
    "q_mat_trace",
    "q_frob_sq",
    "q_gs_orthogonalize",
    "verify_whitening_gauge_oracle",
    "verify_gram_schmidt_qr_oracle",
    "verify_block_hadamard_contraction_oracle",
    "run_r5_scientific_controls",
})

ALLOWED_MATH_ATTRS: frozenset[str] = frozenset({"isfinite", "copysign"})
ALLOWED_SYS_ATTRS: frozenset[str] = frozenset({"argv", "stdout", "stderr", "version_info"})
ALLOWED_DYNAMIC_ROOT_ATTRS: frozenset[str] = frozenset({
    "encode",
    "decode",
    "strip",
    "lstrip",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "endswith",
    "replace",
    "lower",
    "upper",
    "join",
    "format",
    "keys",
    "values",
    "items",
    "get",
    "append",
    "extend",
    "copy",
    "group",
    "groups",
    "parent",
    "name",
    "suffix",
    "parts",
    "as_posix",
    "relative_to",
    "joinpath",
    "is_symlink",
    "is_dir",
    "is_file",
    "exists",
    "iterdir",
    "mkdir",
    "unlink",
    "rmdir",
    "numerator",
    "denominator",
    "lineno",
    "end_lineno",
    "col_offset",
    "id",
    "attr",
    "value",
    "func",
    "args",
    "keywords",
    "body",
    "orelse",
    "finalbody",
    "handlers",
    "names",
    "module",
    "asname",
    "op",
    "left",
    "right",
    "comparators",
    "ops",
    "elts",
    "targets",
    "target",
    "iter",
    "cases",
    "returncode",
    "stdout",
    "stderr",
    "st_mode",
    "st_size",
    "st_dev",
    "st_ino",
    "code",
    "message",
    "hexdigest",
    "isalnum",
    "isspace",
})

BANNED_DUNDER_ATTRS: frozenset[str] = frozenset({
    "__dict__",
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__globals__",
    "__code__",
    "__closure__",
    "__builtins__",
    "__import__",
    "__loader__",
    "__spec__",
    "_getframe",
    "modules",
})


class VerificationError(Exception):
    """Structured fail-closed verification error with deterministic error code."""

    def __init__(self, code: str, message: str) -> None:
        Exception.__init__(self, f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


# ==========================================================================
# Section 1: Hardened lstat + O_NOFOLLOW + fstat-Parity Directory Walk & Safe I/O
# ==========================================================================

def _open_parent_dirfd_nofollow(path: Path) -> tuple[int, str]:
    """
    Walk every ancestor directory segment with:
      1. `os.lstat(seg, dir_fd=fd)` rejecting `S_ISLNK` BEFORE `openat`
         (defeating gVisor/virtualized VFS `O_DIRECTORY | O_NOFOLLOW` bypasses),
      2. `os.open(seg, O_RDONLY | O_DIRECTORY | O_NOFOLLOW, dir_fd=fd)`, and
      3. `os.fstat(nxt)` `(st_dev, st_ino)` parity verification against `lstat`.
    """
    raw_s = os.fspath(path)
    require(isinstance(raw_s, str) and len(raw_s) > 0, "IO_EMPTY_PATH", "Empty path")
    is_abs = raw_s.startswith("/")
    parts = [p for p in raw_s.split("/") if p and p != "."]
    require(len(parts) > 0, "IO_NO_LEAF", f"Path has no leaf component: {raw_s}")
    for seg in parts:
        require(seg != "..", "IO_DOTDOT_FORBIDDEN", f"Parent '..' forbidden in path: {raw_s}")

    o_dir = os.O_DIRECTORY if hasattr(os, "O_DIRECTORY") else 0
    o_nof = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
    dir_Flags = os.O_RDONLY | o_dir | o_nof
    try:
        fd = os.open("/" if is_abs else ".", os.O_RDONLY | o_dir)
    except OSError as exc:
        raise VerificationError("IO_OPEN_ROOT_FAILED", f"Cannot open root/cwd directory: {exc}") from exc

    try:
        for seg in parts[:-1]:
            try:
                lst = os.lstat(seg, dir_fd=fd)
            except OSError as exc:
                raise VerificationError("IO_OPEN_DIR_ERROR", f"Cannot lstat ancestor {seg!r}: {exc}") from exc
            if stat.S_ISLNK(lst.st_mode):
                raise VerificationError("IO_SYMLINK_ANCESTOR", f"Symlink ancestor directory rejected: {seg!r} in {raw_s}")
            if not stat.S_ISDIR(lst.st_mode):
                raise VerificationError("IO_NOT_A_DIRECTORY", f"Ancestor segment is not a directory: {seg!r} in {raw_s}")
            try:
                nxt = os.open(seg, dir_Flags, dir_fd=fd)
            except OSError as exc:
                if exc.errno in (20, 40):
                    raise VerificationError("IO_SYMLINK_ANCESTOR", f"Symlink or non-dir ancestor {seg!r} in {raw_s}") from exc
                raise VerificationError("IO_OPEN_DIR_ERROR", f"Cannot open ancestor {seg!r}: {exc}") from exc
            try:
                fst = os.fstat(nxt)
                if not stat.S_ISDIR(fst.st_mode):
                    raise VerificationError("IO_NOT_A_DIRECTORY", f"Opened ancestor is not a directory: {seg!r}")
                if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
                    raise VerificationError("IO_DIR_INODE_RACE", f"Ancestor inode changed during open: {seg!r}")
            except BaseException:
                os.close(nxt)
                raise
            os.close(fd)
            fd = nxt
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def read_regular_file_bytes(path: Path, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    try:
        try:
            lst = os.lstat(leaf, dir_fd=dir_fd)
        except OSError as exc:
            raise VerificationError("IO_STAT_ERROR", f"Cannot lstat {path}: {exc}") from exc
        if stat.S_ISLNK(lst.st_mode):
            raise VerificationError("IO_SYMLINK_REJECTED", f"Symlink rejected: {path}")
        if not stat.S_ISREG(lst.st_mode):
            raise VerificationError("IO_NOT_REGULAR", f"Non-regular file rejected: {path}")

        flags = os.O_RDONLY | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
        try:
            ffd = os.open(leaf, flags, dir_fd=dir_fd)
        except OSError as exc:
            raise VerificationError("IO_OPEN_ERROR", f"Cannot open {path}: {exc}") from exc
        try:
            fst = os.fstat(ffd)
            require(stat.S_ISREG(fst.st_mode), "IO_FSTAT_NOT_REG", f"fstat non-regular: {path}")
            require(
                (fst.st_dev, fst.st_ino) == (lst.st_dev, lst.st_ino),
                "IO_INODE_RACE",
                f"Inode changed during open: {path}",
            )
            require(fst.st_size <= max_bytes, "IO_FILE_TOO_LARGE", f"File exceeds {max_bytes}B: {path}")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = os.read(ffd, 65536)
                if not buf:
                    break
                total += len(buf)
                require(total <= max_bytes, "IO_FILE_TOO_LARGE", f"Read exceeds {max_bytes}B: {path}")
                chunks.append(buf)
            return b"".join(chunks)
        finally:
            os.close(ffd)
    finally:
        os.close(dir_fd)


def decode_lf_utf8(raw: bytes, label: str) -> str:
    require(b"\x00" not in raw, "READ_NUL_BYTE", f"NUL byte in {label}")
    require(b"\r" not in raw, "READ_CRLF_REJECTED", f"CR / CRLF line ending rejected in {label}")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise VerificationError("READ_BAD_UTF8", f"Invalid UTF-8 in {label}: {exc}") from exc


def read_lf_utf8(path: Path) -> str:
    raw = read_regular_file_bytes(path)
    return decode_lf_utf8(raw, str(path))


def atomic_write_lf_utf8(path: Path, content: str) -> None:
    require("\r" not in content, "WRITE_CR_REJECTED", f"Refusing to write CR to {path}")
    raw = content.encode("utf-8")
    dir_fd, leaf = _open_parent_dirfd_nofollow(path)
    tmp_leaf = f".tmp_{leaf}_{os.getpid()}"
    try:
        try:
            lst = os.lstat(leaf, dir_fd=dir_fd)
            if stat.S_ISLNK(lst.st_mode):
                raise VerificationError("WRITE_TARGET_SYMLINK", f"Refusing to overwrite symlink: {path}")
        except FileNotFoundError:
            pass

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
        try:
            tfd = os.open(tmp_leaf, flags, 0o644, dir_fd=dir_fd)
        except OSError as exc:
            raise VerificationError("WRITE_TMP_OPEN_FAIL", f"Cannot create temp file for {path}: {exc}") from exc
        try:
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(tfd, view[written:])
                require(n > 0, "WRITE_SHORT", f"Zero-byte write on {path}")
                written += n
            os.fsync(tfd)
        except BaseException:
            os.close(tfd)
            try:
                os.unlink(tmp_leaf, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        os.close(tfd)
        os.replace(tmp_leaf, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _remove_tmp_tree(root: Path, *, ignore_os_errors: bool = False) -> None:
    raw_s = os.fspath(root)
    try:
        lst = os.lstat(raw_s)
    except FileNotFoundError:
        return
    except OSError as exc:
        if ignore_os_errors:
            return
        raise VerificationError("TMP_CLEANUP_STAT_ERR", f"Cannot lstat tmp root {raw_s}: {exc}") from exc

    if stat.S_ISLNK(lst.st_mode):
        raise VerificationError("TMP_DELETE_SYMLINK", f"Refusing to recursively delete symlink root: {raw_s}")
    if not stat.S_ISDIR(lst.st_mode):
        raise VerificationError("TMP_DELETE_NOT_DIR", f"Refusing to recursively delete non-dir root: {raw_s}")

    def _walk_rm(cur: str) -> None:
        with os.scandir(cur) as it:
            entries = list(it)
        for ent in entries:
            p = os.path.join(cur, ent.name)
            st_e = os.lstat(p)
            if stat.S_ISDIR(st_e.st_mode) and not stat.S_ISLNK(st_e.st_mode):
                _walk_rm(p)
                os.rmdir(p)
            else:
                os.unlink(p)

    try:
        _walk_rm(raw_s)
        os.rmdir(raw_s)
    except OSError as exc:
        if not ignore_os_errors:
            raise VerificationError("TMP_CLEANUP_ERR", f"Failed cleaning {raw_s}: {exc}") from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_file_bytes(path))


# ==========================================================================
# Section 2: Strict RFC-8259 JSON Parsing, Canonical Serialization, & Equality
# ==========================================================================

def _reject_nonfinite_json_constant(token: str) -> Any:
    raise VerificationError("JSON_NONFINITE_CONSTANT", f"Forbidden JSON constant: {token!r}")


def _strict_int_parse(token: str) -> int:
    stripped = token[1:] if token.startswith("-") else token
    require(len(stripped) <= MAX_INT_DIGITS, "JSON_INT_TOO_LARGE", f"Integer exceeds {MAX_INT_DIGITS} digits")
    return int(token)


def _reject_float_parse(token: str) -> Any:
    raise VerificationError("JSON_FLOAT_FORBIDDEN", f"Floating-point token forbidden in strict JSON: {token!r}")


def _check_finite_nonneg_zero_float(val: float, token: str) -> float:
    require(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"Float overflow to non-finite in token {token!r}")
    if val == 0.0:
        require(
            math.copysign(1.0, val) > 0.0 and not token.startswith("-"),
            "JSON_NEG_ZERO",
            f"Negative zero forbidden: {token!r}",
        )
        mantissa = re.split(r"[eE]", token.lstrip("+"), maxsplit=1)[0]
        has_nonzero_digit = any(ch in "123456789" for ch in mantissa)
        require(not has_nonzero_digit, "JSON_FLOAT_UNDERFLOW", f"Float underflow to zero in token {token!r}")
    return val


def parse_json_strict(text: str) -> Any:
    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise VerificationError("JSON_DUP_KEY", f"Duplicate JSON object key: {k!r}")
            out[k] = v
        return out

    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_constant=_reject_nonfinite_json_constant,
            parse_int=_strict_int_parse,
            parse_float=_reject_float_parse,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Malformed JSON: {exc}") from exc


def parse_json_strict_allow_finite_float(text: str) -> Any:
    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise VerificationError("JSON_DUP_KEY", f"Duplicate JSON object key: {k!r}")
            out[k] = v
        return out

    def _finite_float_parse(token: str) -> float:
        val = float(token)
        return _check_finite_nonneg_zero_float(val, token)

    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_constant=_reject_nonfinite_json_constant,
            parse_int=_strict_int_parse,
            parse_float=_finite_float_parse,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("JSON_PARSE_ERROR", f"Malformed JSON: {exc}") from exc


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a.keys())
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def canonical_json_bytes(obj: Any) -> bytes:
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return txt.encode("utf-8")


def formatted_json_text(obj: Any) -> str:
    return json.dumps(obj, sort_keys=False, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


# ==========================================================================
# Section 3: Lexer-Grade Lean 4.36.0 Static Scanner & Signature Validator
# ==========================================================================

def lex_clean_lean_source(src: str, *, mask_literals: bool = True) -> str:
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    in_char = False
    in_guillemet = False
    raw_hashes: int | None = None
    interp_stack: list[int] = []

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if raw_hashes is not None:
            if ch == '"':
                h = 0
                while i + 1 + h < n and h < raw_hashes and src[i + 1 + h] == "#":
                    h += 1
                if h == raw_hashes:
                    out.append('"')
                    out.extend(" " for _ in range(raw_hashes))
                    i += 1 + raw_hashes
                    raw_hashes = None
                    continue
            out.append("\n" if ch == "\n" else (" " if mask_literals else ch))
            i += 1
            continue

        if in_string:
            if ch == "\\":
                out.append(" ")
                if i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                else:
                    i += 1
                continue
            if ch == "{":
                if len(interp_stack) > 0 and interp_stack[-1] == -1:
                    interp_stack[-1] = 1
                    in_string = False
                    out.append(" ")
                    i += 1
                    continue
            if ch == '"':
                in_string = False
                if len(interp_stack) > 0 and interp_stack[-1] == -1:
                    interp_stack.pop()
                out.append('"')
                i += 1
                continue
            out.append("\n" if ch == "\n" else (" " if mask_literals else ch))
            i += 1
            continue

        if in_char:
            if ch == "\\":
                out.extend((" ", " "))
                i += 2
                continue
            if ch == "'":
                in_char = False
                out.append("'")
                i += 1
                continue
            out.append("\n" if ch == "\n" else (" " if mask_literals else ch))
            i += 1
            continue

        if in_guillemet:
            if ch == "»":
                in_guillemet = False
                out.append("_")
                i += 1
                continue
            out.append("\n" if ch == "\n" else ("_" if mask_literals else ch))
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.extend((" ", " "))
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue

        if ch == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            h = 0
            while i + 1 + h < n and src[i + 1 + h] == "#":
                h += 1
            if h >= 1 and i + 1 + h < n and src[i + 1 + h] == '"':
                raw_hashes = h
                out.extend(" " for _ in range(1 + h))
                out.append('"')
                i += 2 + h
                continue

        if ch == "!" and nxt == '"' and i >= 1 and (src[i - 1].isalnum() or src[i - 1] == "_"):
            if len(out) > 0:
                out[-1] = " "
            interp_stack.append(-1)
            in_string = True
            out.extend((" ", '"'))
            i += 2
            continue

        if ch == '"':
            in_string = True
            out.append('"')
            i += 1
            continue

        if ch == "'" and i + 2 < n:
            if src[i + 1] == "\\" and i + 3 < n and src[i + 3] == "'":
                in_char = True
                out.append("'")
                i += 1
                continue
            if src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                in_char = True
                out.append("'")
                i += 1
                continue

        if ch == "«":
            in_guillemet = True
            out.append("_")
            i += 1
            continue

        if len(interp_stack) > 0 and interp_stack[-1] > 0:
            if ch == "{":
                interp_stack[-1] += 1
            elif ch == "}":
                interp_stack[-1] -= 1
                if interp_stack[-1] == 0:
                    interp_stack[-1] = -1
                    in_string = True
                    out.append(" ")
                    i += 1
                    continue

        out.append(ch)
        i += 1

    require(block_depth == 0, "LEAN_UNTERMINATED_COMMENT", "Unterminated `/- ... -/` block comment")
    require(not in_string and raw_hashes is None, "LEAN_UNTERMINATED_STRING", "Unterminated string literal")
    require(not in_guillemet, "LEAN_UNTERMINATED_GUILLEMET", "Unterminated `«...»` identifier")
    require(len(interp_stack) == 0, "LEAN_UNTERMINATED_INTERP", "Unterminated interpolated string")
    return "".join(out)


def _parse_lakefile_toml_strict(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    lean_libs: list[dict[str, Any]] = []
    current_target: dict[str, Any] = root
    allowed_root_keys = {"name", "version", "license", "defaultTargets"}
    allowed_lib_keys = {"name", "globs"}
    forbidden_keys = {
        "moreLeanArgs",
        "moreServerArgs",
        "weakLeanArgs",
        "moreLinkArgs",
        "precompileModules",
        "roots",
        "srcDir",
        "leanOptions",
    }

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[lean_lib]]":
            new_lib: dict[str, Any] = {}
            lean_libs.append(new_lib)
            current_target = new_lib
            continue
        if line.startswith("["):
            raise VerificationError("LAKEFILE_BAD_TABLE", f"Forbidden table header at line {lineno}: {line!r}")
        require("=" in line, "LAKEFILE_SYNTAX", f"Missing '=' at line {lineno}: {line!r}")
        k_raw, v_raw = line.split("=", 1)
        key = k_raw.strip()
        val_s = v_raw.strip()
        require(key not in forbidden_keys, "LAKEFILE_FORBIDDEN_KEY", f"Forbidden key {key!r} at line {lineno}")
        if current_target is root:
            require(key in allowed_root_keys, "LAKEFILE_UNKNOWN_KEY", f"Unexpected root key {key!r}")
        else:
            require(key in allowed_lib_keys, "LAKEFILE_UNKNOWN_LIB_KEY", f"Unexpected lean_lib key {key!r}")
        require(key not in current_target, "LAKEFILE_DUP_KEY", f"Duplicate key {key!r} at line {lineno}")

        if val_s.startswith('"'):
            m = re.fullmatch(r'"([A-Za-z0-9._-]+)"', val_s)
            require(m is not None, "LAKEFILE_BAD_STR", f"Invalid TOML string at line {lineno}: {val_s!r}")
            current_target[key] = m.group(1)
        elif val_s.startswith("["):
            m = re.fullmatch(r'\[\s*(?:"[A-Za-z0-9.*_-]+"\s*(?:,\s*"[A-Za-z0-9.*_-]+"\s*)*)?\]', val_s)
            require(m is not None, "LAKEFILE_BAD_LIST", f"Invalid TOML string list at line {lineno}: {val_s!r}")
            items = re.findall(r'"([A-Za-z0-9.*_-]+)"', val_s)
            current_target[key] = items
        else:
            raise VerificationError("LAKEFILE_BAD_VAL", f"Unsupported TOML value at line {lineno}: {val_s!r}")

    require(root.get("name") == "WhiteningHadamard", "LAKEFILE_BAD_NAME", f"Expected name='WhiteningHadamard', got {root.get('name')!r}")
    require(
        isinstance(root.get("version"), str) and re.fullmatch(r"\d+\.\d+\.\d+", root["version"]) is not None,
        "LAKEFILE_BAD_VERSION",
        f"Expected semver version, got {root.get('version')!r}",
    )
    require(root.get("license") == "Apache-2.0", "LAKEFILE_BAD_LICENSE", f"Expected Apache-2.0, got {root.get('license')!r}")
    require(root.get("defaultTargets") == ["WhiteningHadamard"], "LAKEFILE_BAD_TARGETS", "Expected defaultTargets=['WhiteningHadamard']")
    require(len(lean_libs) == 1, "LAKEFILE_LIB_COUNT", f"Expected 1 [[lean_lib]], got {len(lean_libs)}")
    lib = lean_libs[0]
    require(lib.get("name") == "WhiteningHadamard", "LAKEFILE_BAD_LIB_NAME", "Expected lean_lib name='WhiteningHadamard'")
    require(
        lib.get("globs") == ["WhiteningHadamard", "WhiteningHadamard.*"],
        "LAKEFILE_BAD_GLOBS",
        f"Expected globs=['WhiteningHadamard', 'WhiteningHadamard.*'], got {lib.get('globs')!r}",
    )
    root["lean_lib"] = lean_libs
    return root


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_outer = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matched_outer = False
                    break
        if matched_outer and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_arrows(sig_type: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(sig_type)
    while i < n:
        ch = sig_type[i]
        if ch in "([{⟨":
            depth += 1
            cur.append(ch)
            i += 1
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
            cur.append(ch)
            i += 1
        elif depth == 0 and ch == "→":
            parts.append("".join(cur).strip())
            cur = []
            i += 1
        elif depth == 0 and ch == "-" and i + 1 < n and sig_type[i + 1] == ">":
            parts.append("".join(cur).strip())
            cur = []
            i += 2
        else:
            cur.append(ch)
            i += 1
    parts.append("".join(cur).strip())
    return parts


def _is_contradictory_hypothesis(hyp: str) -> bool:
    h = _strip_outer_parens(hyp)
    if ":" in h:
        h = _strip_outer_parens(h.split(":", 1)[1])
    if h in ("False", "0 = 1", "1 = 0", "true = false", "false = true"):
        return True
    if re.fullmatch(r"¬\s*True|Not\s+True", h):
        return True
    if re.fullmatch(r"Fin\s+0", h):
        return True
    m_neq = re.fullmatch(r"([A-Za-z0-9_.']+)\s*(?:≠|!=)\s*\1", h)
    if m_neq is not None:
        return True
    m_lt_self = re.fullmatch(r"(?:[A-Za-z0-9_.']+\.lt\s+([A-Za-z0-9_.']+)\s+\1|([A-Za-z0-9_.']+)\s*<\s*\2)", h)
    if m_lt_self is not None:
        return True
    if re.search(r"\bF\.le\s+F\.one\s+F\.zero\b", h) or re.search(r"\bF\.lt\s+F\.one\s+F\.zero\b", h):
        return True
    if re.search(r"\bF\.zero\s*=\s*F\.one\b|\bF\.one\s*=\s*F\.zero\b", h):
        return True
    return False


def _has_vacuous_domain_binder(param_section: str) -> bool:
    for grp in re.findall(r"[\(\{\[]([^\)\}\]]+)[\)\}\]]", param_section):
        if _is_contradictory_hypothesis(grp):
            return True
    return False


def _is_vacuous_prop(type_expr: str) -> bool:
    segments = _split_top_level_arrows(type_expr)
    for hyp in segments[:-1]:
        if _is_contradictory_hypothesis(hyp):
            return True
    concl = _strip_outer_parens(segments[-1])
    if concl == "True":
        return True
    return False


def _extract_theorem_signature_spans(cleaned_src: str) -> list[tuple[str, str]]:
    lines = cleaned_src.splitlines()
    spans: list[tuple[str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].lstrip()
        m = re.match(r"^theorem\s+([A-Za-z_][A-Za-z0-9_'.]*)\b(.*)$", stripped)
        if m is None:
            i += 1
            continue
        tname = m.group(1)
        sig_parts: list[str] = [m.group(2)]
        j = i
        found_body = False
        while j < n:
            cur_line = lines[j] if j > i else m.group(2)
            if j > i:
                s_next = cur_line.lstrip()
                if s_next.startswith("|"):
                    found_body = True
                    break
                if re.match(r"^(?:theorem|def|abbrev|structure|inductive|end|namespace)\b", s_next):
                    break
                sig_parts.append(cur_line)
            if ":=" in cur_line:
                found_body = True
                break
            j += 1
        require(found_body, "LEAN_THEOREM_NO_ASSIGN", f"Missing `:=` or pattern match in theorem {tname}")
        full_sig = "\n".join(sig_parts).split(":=", 1)[0]
        spans.append((tname, full_sig))
        i = j + 1 if j > i and ":=" in lines[j] else max(i + 1, j)
    return spans


def _audit_lean_file_static(rel: str, raw_src: str) -> dict[str, Any]:
    cleaned = lex_clean_lean_source(raw_src, mask_literals=True)

    seen_non_import = False
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^module\b", s):
            raise VerificationError("LEAN_FORBIDDEN_MODULE", f"Forbidden `module` header in {rel}:{lineno}")
        if re.search(r"\bimport\b", s):
            require(not seen_non_import, "LEAN_MIDFILE_IMPORT", f"Mid-file or inline import in {rel}:{lineno}")
            m_imp = re.match(r"^import\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", s)
            require(m_imp is not None, "LEAN_BAD_IMPORT", f"Malformed/multi-token import in {rel}:{lineno}: {s!r}")
            mod_name = m_imp.group(1)
            allowed_imp = (
                mod_name == "WhiteningHadamard"
                or mod_name.startswith("WhiteningHadamard.")
                or mod_name == "Init"
                or mod_name.startswith("Init.")
            )
            require(allowed_imp, "LEAN_NON_INIT_IMPORT", f"Forbidden non-Init import {mod_name!r} in {rel}:{lineno}")
        else:
            seen_non_import = True

    if rel != "VerifyAxioms.lean":
        for bad_cmd in ("#eval", "#check", "#reduce", "#synth", "#print"):
            require(bad_cmd not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden command {bad_cmd!r} in {rel}")
    else:
        for bad_cmd in ("#eval", "#check", "#reduce", "#synth"):
            require(bad_cmd not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden command {bad_cmd!r} in {rel}")
    require("Grind.BVDecide" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden Grind.BVDecide in {rel}")
    require("Decidable.em" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden Decidable.em in {rel}")
    require(re.search(r"\bdecide\s*\(\s*config\s*:=", cleaned) is None, "LEAN_FORBIDDEN_TOKEN", f"Forbidden decide(config:=) in {rel}")
    require("@[" not in cleaned, "LEAN_FORBIDDEN_TOKEN", f"Forbidden attribute @[ in {rel}")
    require(
        re.search(r";\s*(?:structure|inductive|def|abbrev|theorem|axiom|opaque|instance|open)\b", cleaned) is None,
        "LEAN_SEMICOLON_DECL",
        f"Semicolon-chained declaration in {rel}",
    )

    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", cleaned):
        require(tok not in FORBIDDEN_LEAN_TOKENS, "LEAN_FORBIDDEN_TOKEN", f"Forbidden token {tok!r} in {rel}")

    where_header_pat = re.compile(r"^(?:structure|def)\s+[A-Za-z_][A-Za-z0-9_'.]*(?:\s+.*)?\s+where$")
    decl_keywords = frozenset({"structure", "inductive", "def", "abbrev", "theorem"})
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if re.search(r"\bwhere\b", s):
            require(
                where_header_pat.match(s) is not None and ":=" not in s and len(re.findall(r"\bwhere\b", s)) == 1,
                "LEAN_FORBIDDEN_WHERE",
                f"Forbidden auxiliary or clause `where` in {rel}:{lineno}: {s!r}",
            )
        line_toks = re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", s)
        for idx, tok in enumerate(line_toks):
            if tok in decl_keywords:
                require(idx == 0, "LEAN_NON_LEADING_DECL", f"Non-leading decl keyword {tok!r} in {rel}:{lineno}")

    if rel == "WhiteningHadamard.lean":
        for line in cleaned.splitlines():
            s = line.strip()
            if s:
                require(s.startswith("import "), "LEAN_ROOT_NON_IMPORT", f"Non-import in WhiteningHadamard.lean: {s!r}")

    thm_spans = _extract_theorem_signature_spans(cleaned)
    for tname, sig in thm_spans:
        for bad_kw in ("let", "letI", "have", "haveI", "suffices", "open"):
            if re.search(rf"\b{bad_kw}\b", sig):
                raise VerificationError(
                    "FAIL_TYPE_SIG_LOCAL_BINDING",
                    f"Local binding keyword {bad_kw!r} in theorem signature {tname} ({rel})",
                )
        depth = 0
        first_colon = -1
        for idx, ch in enumerate(sig):
            if ch in "([{⦃":
                depth += 1
            elif ch in ")]}⦄":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if (idx + 1 >= len(sig) or sig[idx + 1] != "=") and (idx == 0 or sig[idx - 1] != ":"):
                    first_colon = idx
                    break
        require(first_colon >= 0, "LEAN_THEOREM_NO_TYPE", f"Missing return type colon in theorem {tname} ({rel})")
        param_prefix = sig[:first_colon]
        ret_type_raw = sig[first_colon + 1:]
        require(not _has_vacuous_domain_binder(param_prefix), "LEAN_VACUOUS_TRUE_THEOREM", f"Vacuous binder in {tname} ({rel})")
        require(not _is_vacuous_prop(ret_type_raw), "LEAN_VACUOUS_TRUE_THEOREM", f"Vacuous prop in {tname} ({rel})")

    decls: list[str] = []
    thm_names: list[str] = []
    if rel in LEAN_LIBRARY_MODULE_FILES:
        scope_stack: list[tuple[str, list[str]]] = []
        decl_pat = re.compile(r"^(structure|inductive|def|abbrev|theorem)\s+([A-Za-z_][A-Za-z0-9_'.]*)")
        for line in cleaned.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("namespace "):
                ns_parts = [p for p in s[len("namespace "):].strip().split(".") if p]
                scope_stack.append(("namespace", ns_parts))
                continue
            if s == "section" or s.startswith("section "):
                sec_name = s[len("section"):].strip()
                sec_parts = [p for p in sec_name.split(".") if p] if sec_name else [""]
                scope_stack.append(("section", sec_parts))
                continue
            if s == "end" or s.startswith("end "):
                end_name = s[len("end"):].strip()
                if not end_name:
                    require(len(scope_stack) > 0, "LEAN_UNMATCHED_END", f"Unmatched `end` in {rel}")
                    scope_stack.pop()
                else:
                    end_parts = [p for p in end_name.split(".") if p]
                    while len(end_parts) > 0:
                        require(len(scope_stack) > 0, "LEAN_UNMATCHED_END", f"Unmatched `end {end_name}` in {rel}")
                        _, top_parts = scope_stack[-1]
                        if len(top_parts) <= len(end_parts) and end_parts[-len(top_parts):] == top_parts:
                            end_parts = end_parts[:-len(top_parts)]
                            scope_stack.pop()
                        else:
                            raise VerificationError("LEAN_MISMATCHED_END", f"Mismatched `end {end_name}` in {rel}")
                continue

            m_decl = decl_pat.match(s)
            if m_decl is not None:
                kind, short_name = m_decl.group(1), m_decl.group(2)
                active_ns: list[str] = []
                for sc_kind, sc_parts in scope_stack:
                    if sc_kind == "namespace":
                        active_ns.extend(sc_parts)
                fq_name = ".".join([*active_ns, short_name]) if active_ns else short_name
                decls.append(fq_name)
                if kind == "theorem":
                    thm_names.append(fq_name)

        require(len(scope_stack) == 0, "LEAN_UNCLOSED_SCOPE", f"Unclosed namespace/section in {rel}")

    return {
        "decls": decls,
        "theorems": thm_names,
        "decl_count": len(decls),
        "theorem_count": len(thm_names),
    }


def static_audit_lean_tree(lean_dir: Path) -> dict[str, Any]:
    require(lean_dir.is_dir() and not lean_dir.is_symlink(), "LEAN_DIR_INVALID", f"Invalid lean dir: {lean_dir}")

    discovered_lean: list[str] = []
    for root, dirs, files in os.walk(str(lean_dir), followlinks=False):
        root_p = Path(root)
        for d in list(dirs):
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "LEAN_SYMLINK_DIR", f"Symlink dir inside lean/: {dp}")
            require(d != ".lake", "LEAN_DOT_LAKE_PRESENT", f"Forbidden .lake directory in source tree: {dp}")
        for f in sorted(files):
            fp = root_p.joinpath(f)
            require(not fp.is_symlink(), "LEAN_SYMLINK_FILE", f"Symlink file inside lean/: {fp}")
            rel = fp.relative_to(lean_dir).as_posix()
            if f.endswith(".lean"):
                discovered_lean.append(rel)
            elif f.endswith((".olean", ".ilean", ".c", ".o")):
                raise VerificationError("LEAN_BUILD_ARTIFACT_IN_SRC", f"Forbidden compiled artifact in lean/: {rel}")
            else:
                require(rel in EXPECTED_META_FILES, "LEAN_UNEXPECTED_FILE", f"Unexpected file in lean/: {rel}")

    require(
        sorted(discovered_lean) == sorted(EXPECTED_LEAN_FILES),
        "LEAN_FILE_SET_MISMATCH",
        f"Expected {sorted(EXPECTED_LEAN_FILES)}, found {sorted(discovered_lean)}",
    )

    tc_txt = read_lf_utf8(lean_dir.joinpath("lean-toolchain")).strip()
    require(tc_txt == EXPECTED_LEAN_TOOLCHAIN, "TOOLCHAIN_MISMATCH", f"Expected {EXPECTED_LEAN_TOOLCHAIN!r}, got {tc_txt!r}")

    lakefile_txt = read_lf_utf8(lean_dir.joinpath("lakefile.toml"))
    _ = _parse_lakefile_toml_strict(lakefile_txt)

    manifest_txt = read_lf_utf8(lean_dir.joinpath("lake-manifest.json"))
    manifest = parse_json_strict(manifest_txt)
    require(isinstance(manifest, dict), "MANIFEST_NOT_OBJ", "lake-manifest.json must be a JSON object")
    require(manifest.get("packages") == [], "MANIFEST_NONEMPTY_PACKAGES", f"packages must be [], got {manifest.get('packages')!r}")
    require(manifest.get("name") == "WhiteningHadamard", "MANIFEST_BAD_NAME", f"Expected manifest name='WhiteningHadamard', got {manifest.get('name')!r}")

    staged_bytes: dict[str, bytes] = {}
    for meta_rel in EXPECTED_META_FILES:
        staged_bytes[meta_rel] = read_regular_file_bytes(lean_dir.joinpath(meta_rel))

    all_decls: list[str] = []
    all_theorems: list[str] = []
    per_module_counts: dict[str, dict[str, int]] = {}
    for rel in EXPECTED_LEAN_FILES:
        raw_b = read_regular_file_bytes(lean_dir.joinpath(rel))
        staged_bytes[rel] = raw_b
        src = decode_lf_utf8(raw_b, rel)
        info = _audit_lean_file_static(rel, src)
        if rel in LEAN_LIBRARY_MODULE_FILES:
            per_module_counts[rel] = {
                "decl_count": info["decl_count"],
                "theorem_count": info["theorem_count"],
            }
            all_decls.extend(info["decls"])
            all_theorems.extend(info["theorems"])

    require(len(all_decls) == len(set(all_decls)), "LEAN_DUP_PUBLIC_DECL", "Duplicate public declaration names across modules")

    va_src = decode_lf_utf8(staged_bytes["VerifyAxioms.lean"], "VerifyAxioms.lean")
    va_clean = lex_clean_lean_source(va_src, mask_literals=True)
    printed_decls: list[str] = []
    seen_import = False
    for lineno, line in enumerate(va_clean.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        if s == "import WhiteningHadamard":
            require(not seen_import and len(printed_decls) == 0, "VERIFY_AXIOMS_IMPORT", "Duplicate or misplaced import in VerifyAxioms.lean")
            seen_import = True
            continue
        m_pa = re.fullmatch(r"#print\s+axioms\s+([A-Za-z_][A-Za-z0-9_'.]*)", s)
        require(m_pa is not None, "VERIFY_AXIOMS_LINE", f"Disallowed line in VerifyAxioms.lean:{lineno}: {s!r}")
        printed_decls.append(m_pa.group(1))

    require(seen_import, "VERIFY_AXIOMS_NO_IMPORT", "VerifyAxioms.lean must `import WhiteningHadamard`")
    require(len(printed_decls) == len(set(printed_decls)), "VERIFY_AXIOMS_DUP", "Duplicate `#print axioms` entry in VerifyAxioms.lean")
    require(
        set(printed_decls) == set(all_decls),
        "VERIFY_AXIOMS_DECL_MISMATCH",
        f"VerifyAxioms count={len(printed_decls)} vs public decls={len(all_decls)}; symdiff={sorted(set(printed_decls) ^ set(all_decls))[:5]}",
    )

    return {
        "lean_toolchain": tc_txt,
        "manifest_packages_count": 0,
        "total_explicit_decls": len(all_decls),
        "total_theorems": len(all_theorems),
        "per_module_counts": per_module_counts,
        "public_decls": all_decls,
        "staged_bytes": staged_bytes,
    }


# ==========================================================================
# Section 4: Isolated `/tmp` Live Lean 4.36.0 Build, Axiom, & Signature Audit
# ==========================================================================

def _find_lean_and_lake() -> tuple[str, str, dict[str, str]]:
    home = os.environ.get("HOME", "")
    search_dirs: list[str] = []
    if home:
        tc_bin = os.path.join(home, ".elan", "toolchains", "leanprover--lean4---v4.36.0", "bin")
        elan_bin = os.path.join(home, ".elan", "bin")
        search_dirs.extend([tc_bin, elan_bin])
    cur_path = os.environ.get("PATH", "")
    for seg in cur_path.split(":"):
        if seg and seg not in search_dirs:
            search_dirs.append(seg)

    lean_bin: str | None = None
    lake_bin: str | None = None
    for d in search_dirs:
        cand_lean = os.path.join(d, "lean")
        cand_lake = os.path.join(d, "lake")
        if lean_bin is None and os.path.isfile(cand_lean) and os.access(cand_lean, os.X_OK):
            lean_bin = cand_lean
        if lake_bin is None and os.path.isfile(cand_lake) and os.access(cand_lake, os.X_OK):
            lake_bin = cand_lake

    require(lean_bin is not None and lake_bin is not None, "LEAN_NOT_FOUND", "Lean 4.36.0 (`lean` / `lake`) not found on PATH or ~/.elan")
    clean_env = {
        "PATH": ":".join(search_dirs),
        "HOME": home if home else "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    return str(lean_bin), str(lake_bin), clean_env


_COMPILER_INTERNAL_TAIL_RE = re.compile(
    r"^(?:_f|_proof_\d+(?:_\d+)?|_sizeOf_\d+|_sizeOf_inst|_sparseCasesOn_\d+(?:\.else_eq)?|_sunfold|_unsafe_rec|match_\d+(?:_\d+)?|mk\._flat_ctor)$"
)
_PRIVATE_MATCH_TAIL_RE = re.compile(r"^match_\d+(?:_\d+)?\.(?:eq_\d+|splitter)$")
_STRUCT_AUX_TAILS = frozenset({"noConfusionType", "ctorIdx", "mk.inj", "mk.injEq", "mk.sizeOf_spec", "mk._flat_ctor"})

_FULL_ENV_AUDIT_LEAN_SRC = (
    "import Lean\n"
    "import WhiteningHadamard\n"
    "open Lean\n"
    "#eval show CoreM Unit from do\n"
    "  let env ← getEnv\n"
    "  let mods := env.header.moduleNames\n"
    "  let mdata := env.header.moduleData\n"
    "  for i in [:mods.size] do\n"
    "    let mname := mods[i]!\n"
    '    if mname.toString == "WhiteningHadamard" || mname.toString.startsWith "WhiteningHadamard." then\n'
    "      let md := mdata[i]!\n"
    "      for cname in md.constNames do\n"
    "        let axs ← Lean.collectAxioms cname\n"
    '        let axCsv := String.intercalate "," (axs.toList.map (·.toString))\n'
    "        let kind := match env.find? cname with\n"
    '          | some (.axiomInfo _) => "axiom"\n'
    '          | some (.defnInfo _) => "defn"\n'
    '          | some (.thmInfo _) => "thm"\n'
    '          | some (.opaqueInfo _) => "opaque"\n'
    '          | some (.quotInfo _) => "quot"\n'
    '          | some (.inductInfo _) => "induct"\n'
    '          | some (.ctorInfo _) => "ctor"\n'
    '          | some (.recInfo _) => "rec"\n'
    '          | none => "none"\n'
    '        IO.println s!"ENVCONST|{cname}|{kind}|{env.isConstructor cname}|{env.isProjectionFn cname}|{isAuxRecursor env cname}|{isNoConfusion env cname}|{cname.isInternalDetail}|{Meta.isMatcherCore env cname}|{axCsv}"\n'
)


def _collapse_ws(s: str) -> str:
    return " ".join(s.split())


def _longest_strict_owner_in(name: str, pub_set: set[str]) -> str | None:
    toks = name.split(".")
    for k in range(len(toks) - 1, 0, -1):
        cand = ".".join(toks[:k])
        if cand in pub_set:
            return cand
    return None


def _is_accounted_env_const(
    cname: str,
    kind: str,
    is_ctor: bool,
    is_proj: bool,
    is_auxrec: bool,
    is_noconf: bool,
    is_internal: bool,
    is_matcher: bool,
    pub_set: set[str],
) -> bool:
    if cname in pub_set:
        return True
    if cname.startswith("_private."):
        parts = cname.split(".0.", 1)
        if len(parts) != 2 or not parts[0].startswith("_private.WhiteningHadamard"):
            return False
        inner = parts[1]
        owner = _longest_strict_owner_in(inner, pub_set)
        if owner is None:
            return False
        tail = inner[len(owner) + 1:]
        return _PRIVATE_MATCH_TAIL_RE.match(tail) is not None
    owner = _longest_strict_owner_in(cname, pub_set)
    if owner is None:
        return False
    tail = cname[len(owner) + 1:]
    if is_ctor or is_proj or kind == "rec" or is_auxrec or is_noconf:
        return True
    if tail in _STRUCT_AUX_TAILS or tail == "eq_def":
        return True
    if (is_internal or is_matcher) and _COMPILER_INTERNAL_TAIL_RE.match(tail) is not None:
        return True
    return False


def _copy_lean_payload_to_tmp(staged_bytes: dict[str, bytes], dst_root: Path) -> None:
    dst_root.joinpath("WhiteningHadamard").mkdir(parents=True, exist_ok=False)
    for rel, raw_b in sorted(staged_bytes.items()):
        txt = decode_lf_utf8(raw_b, rel)
        atomic_write_lf_utf8(dst_root.joinpath(rel), txt)


def run_live_lean_verification(
    staged_bytes: dict[str, bytes],
    public_decls: list[str],
    milestone_pins: tuple[tuple[str, str], ...] = MILESTONE_TYPE_PINS,
) -> dict[str, Any]:
    lean_bin, lake_bin, clean_env = _find_lean_and_lake()

    ver_proc = subprocess.run([lean_bin, "--version"], env=clean_env, capture_output=True, text=True, timeout=30, check=False)
    require(ver_proc.returncode == 0, "LEAN_VERSION_EXEC_FAIL", f"lean --version failed: {ver_proc.stderr}")
    ver_out = ver_proc.stdout.strip()
    require(
        EXPECTED_LEAN_VERSION_SUBSTR in ver_out,
        "LEAN_VERSION_MISMATCH",
        f"Expected {EXPECTED_LEAN_VERSION_SUBSTR!r}, got {ver_out!r}",
    )

    lake_ver_proc = subprocess.run([lake_bin, "--version"], env=clean_env, capture_output=True, text=True, timeout=30, check=False)
    require(lake_ver_proc.returncode == 0, "LAKE_VERSION_EXEC_FAIL", f"lake --version failed: {lake_ver_proc.stderr}")
    lake_ver_out = lake_ver_proc.stdout.strip().splitlines()[0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="whitening_hadamard_live_"))
    had_error = True
    try:
        _copy_lean_payload_to_tmp(staged_bytes, tmp_dir)

        build_proc = subprocess.run(
            [lake_bin, "build"],
            cwd=str(tmp_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        combined_build = (build_proc.stdout or "") + "\n" + (build_proc.stderr or "")
        require(build_proc.returncode == 0, "LIVE_LAKE_BUILD_FAILED", f"lake build failed:\n{combined_build}")
        require(
            "warning:" not in combined_build.lower() and "sorry" not in combined_build.lower(),
            "LIVE_LEAN_BUILD_WARNING",
            f"Compiler warning or sorry emitted during lake build:\n{combined_build}",
        )

        # Fresh kernel replay via leanchecker --fresh WhiteningHadamard
        lc_proc = subprocess.run(
            [lake_bin, "env", "leanchecker", "--fresh", "WhiteningHadamard"],
            cwd=str(tmp_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        require(
            lc_proc.returncode == 0,
            "LIVE_LEANCHECKER_FAILED",
            f"leanchecker --fresh WhiteningHadamard failed:\n{lc_proc.stdout}\n{lc_proc.stderr}",
        )

        ax_proc = subprocess.run(
            [lake_bin, "env", lean_bin, "VerifyAxioms.lean"],
            cwd=str(tmp_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        require(ax_proc.returncode == 0, "LIVE_VERIFY_AXIOMS_FAILED", f"VerifyAxioms.lean failed:\n{ax_proc.stderr}\n{ax_proc.stdout}")
        require((ax_proc.stderr or "").strip() == "", "LIVE_VERIFY_AXIOMS_STDERR", f"Unexpected stderr:\n{ax_proc.stderr}")

        no_ax_pat = re.compile(r"^'([^']+)' does not depend on any axioms$")
        dep_ax_pat = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]+)\]$")
        observed_axioms: dict[str, list[str]] = {}
        zero_ax_count = 0
        propext_only_count = 0
        quot_only_count = 0
        both_ax_count = 0

        for line in ax_proc.stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            for bad_sub in FORBIDDEN_AXIOM_SUBSTRINGS:
                require(bad_sub not in s, "LIVE_FORBIDDEN_AXIOM", f"Forbidden axiom in output: {s}")
            m0 = no_ax_pat.match(s)
            if m0 is not None:
                dname = m0.group(1)
                require(dname not in observed_axioms, "LIVE_DUP_AXIOM_LINE", f"Duplicate axiom output for {dname}")
                observed_axioms[dname] = []
                zero_ax_count += 1
                continue
            m1 = dep_ax_pat.match(s)
            require(m1 is not None, "LIVE_UNEXPECTED_AXIOM_OUTPUT", f"Unrecognized VerifyAxioms output: {s!r}")
            dname = m1.group(1)
            axs = [a.strip() for a in m1.group(2).split(",") if a.strip()]
            require(dname not in observed_axioms, "LIVE_DUP_AXIOM_LINE", f"Duplicate axiom output for {dname}")
            for ax in axs:
                require(ax in ALLOWED_AXIOMS, "LIVE_DISALLOWED_AXIOM", f"Declaration {dname} uses disallowed axiom {ax!r}")
            observed_axioms[dname] = sorted(axs)
            ax_set = set(axs)
            if ax_set == {"propext"}:
                propext_only_count += 1
            elif ax_set == {"Quot.sound"}:
                quot_only_count += 1
            elif ax_set == {"propext", "Quot.sound"}:
                both_ax_count += 1

        public_set = set(public_decls)
        require(
            set(observed_axioms.keys()) == public_set,
            "LIVE_LEAN_DECL_MISMATCH",
            f"Observed {len(observed_axioms)} decls vs expected {len(public_set)}",
        )

        env_proc = subprocess.run(
            [lake_bin, "env", lean_bin, "--stdin"],
            input=_FULL_ENV_AUDIT_LEAN_SRC,
            cwd=str(tmp_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        require(env_proc.returncode == 0, "LIVE_FULL_ENV_AUDIT_FAIL", f"Full-env audit failed:\n{env_proc.stderr}\n{env_proc.stdout}")
        require((env_proc.stderr or "").strip() == "", "LIVE_FULL_ENV_STDERR", f"Non-empty full-env stderr:\n{env_proc.stderr}")

        env_consts: set[str] = set()
        unaudited_consts: list[str] = []
        forbidden_env_kinds: list[str] = []
        forbidden_env_axioms: list[str] = []
        for line in env_proc.stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            require(s.startswith("ENVCONST|"), "LIVE_ENV_PARSE", f"Unexpected env-audit line: {s!r}")
            parts = s.split("|")
            require(len(parts) == 10, "LIVE_ENV_PARSE", f"Malformed env-audit record: {s!r}")
            _, cname, kind, s_ctor, s_proj, s_auxrec, s_noconf, s_internal, s_matcher, ax_csv = parts
            require(cname not in env_consts, "LIVE_ENV_DUP", f"Duplicate env constant: {cname}")
            env_consts.add(cname)
            if kind in ("axiom", "opaque", "none"):
                forbidden_env_kinds.append(f"{cname}:{kind}")
            env_axs = {a for a in ax_csv.split(",") if a}
            if not env_axs <= ALLOWED_AXIOMS:
                forbidden_env_axioms.append(f"{cname}:{sorted(env_axs)}")
            if not _is_accounted_env_const(
                cname,
                kind,
                s_ctor == "true",
                s_proj == "true",
                s_auxrec == "true",
                s_noconf == "true",
                s_internal == "true",
                s_matcher == "true",
                public_set,
            ):
                unaudited_consts.append(cname)

        env_total = len(env_consts)
        require(env_total >= len(public_set), "LIVE_ENV_EMPTY", f"Too few env constants: {env_total}")
        missing_in_env = sorted(public_set - env_consts)
        require(len(missing_in_env) == 0, "LIVE_MISSING_ENV_DECL", f"Missing decls in env: {missing_in_env[:5]}")
        require(len(forbidden_env_kinds) == 0, "LIVE_USER_AXIOM_FOUND", f"Forbidden kinds in env: {forbidden_env_kinds[:5]}")
        require(
            len(forbidden_env_axioms) == 0,
            "LIVE_ENV_FORBIDDEN_AXIOM",
            f"Forbidden axioms in compiled env: {forbidden_env_axioms[:5]}",
        )
        require(
            len(unaudited_consts) == 0,
            "LIVE_LEAN_UNAUDITED_ENV_CONST",
            f"Unaudited constants in compiled env: {sorted(unaudited_consts)[:5]}",
        )

        check_lines = ["import WhiteningHadamard"]
        for m_name, _ in milestone_pins:
            check_lines.append(f"#check @{m_name}")
        sig_probe_path = tmp_dir.joinpath("_MilestoneSigAudit.lean")
        atomic_write_lf_utf8(sig_probe_path, "\n".join(check_lines) + "\n")
        sig_proc = subprocess.run(
            [lake_bin, "env", lean_bin, "_MilestoneSigAudit.lean"],
            cwd=str(tmp_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        require(sig_proc.returncode == 0, "LIVE_SIG_PROBE_FAIL", f"Signature probe failed:\n{sig_proc.stderr}\n{sig_proc.stdout}")

        raw_blocks: list[str] = []
        for ln in sig_proc.stdout.splitlines():
            if ln and not ln[0].isspace():
                raw_blocks.append(ln.strip())
            elif ln.strip() and len(raw_blocks) > 0:
                raw_blocks[-1] = raw_blocks[-1] + " " + ln.strip()

        require(
            len(raw_blocks) == len(milestone_pins),
            "LIVE_SIG_COUNT_MISMATCH",
            f"Expected {len(milestone_pins)} #check outputs, got {len(raw_blocks)}",
        )
        for (exp_name, exp_type), blk in zip(milestone_pins, raw_blocks):
            collapsed = _collapse_ws(blk)
            prefix = f"{exp_name} : "
            require(collapsed.startswith(prefix), "LIVE_LEAN_MILESTONE_NAME_FAIL", f"Expected prefix {prefix!r}, got {collapsed[:80]!r}")
            got_type = collapsed[len(prefix):]
            require(
                got_type == _collapse_ws(exp_type),
                "LIVE_LEAN_MILESTONE_TYPE_FAIL",
                f"Kernel type mismatch for {exp_name}:\n  expected: {_collapse_ws(exp_type)}\n  observed: {got_type}",
            )

        had_error = False
        return {
            "lean_version_observed": ver_out,
            "lake_version_observed": lake_ver_out,
            "lake_build_rc": 0,
            "leanchecker_rc": 0,
            "verify_axioms_rc": 0,
            "audited_decls": len(observed_axioms),
            "zero_axiom_decls": zero_ax_count,
            "propext_only_decls": propext_only_count,
            "quot_sound_only_decls": quot_only_count,
            "propext_and_quot_sound_decls": both_ax_count,
            "classical_choice_count": 0,
            "sorry_ax_count": 0,
            "reduce_bool_or_compiler_count": 0,
            "full_env_constants_audited": env_total,
            "full_env_unaudited_decls": 0,
            "full_env_forbidden_axioms": 0,
            "milestone_signatures_pinned": len(milestone_pins),
        }
    finally:
        _remove_tmp_tree(tmp_dir, ignore_os_errors=had_error)


# ==========================================================================
# Section 5: Independent Exact-Q (`Fraction` / `int`, Zero-Float) Oracles
# ==========================================================================

def _q(num: int, den: int = 1) -> Fraction:
    require(den != 0, "Q_DIV_ZERO", "Zero denominator in _q")
    return Fraction(num, den)


def q_div(a: Fraction, b: Fraction) -> Fraction:
    require(b != 0, "Q_DIV_ZERO", "Division by zero in q_div")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def q_pow(x: Fraction, k: int) -> Fraction:
    require(k >= 0, "Q_NEG_EXP", "Negative exponent in q_pow")
    acc = _q(1)
    for _ in range(k):
        acc = acc * x
    return acc


def q_dot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    require(len(u) == len(v), "Q_DIM", "Dimension mismatch in q_dot")
    return sum((x * y for x, y in zip(u, v)), _q(0))


def q_sq_norm(u: list[Fraction]) -> Fraction:
    return q_dot(u, u)


def q_mat_transpose(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    rows = len(mat)
    cols = len(mat[0])
    return [[mat[i][j] for i in range(rows)] for j in range(cols)]


def q_mat_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(a)
    d = len(a[0])
    require(len(b) == d, "Q_MAT_DIM", "Inner dimension mismatch in q_mat_mul")
    n = len(b[0])
    return [
        [sum((a[i][t] * b[t][j] for t in range(d)), _q(0)) for j in range(n)]
        for i in range(m)
    ]


def q_mat_vec(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    require(len(a[0]) == len(x), "Q_MATVEC_DIM", "Dimension mismatch in q_mat_vec")
    return [q_dot(row, x) for row in a]


def q_mat_sub(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def q_mat_scale(s: Fraction, a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[s * x for x in row] for row in a]


def q_mat_id(d: int) -> list[list[Fraction]]:
    return [[_q(1) if i == j else _q(0) for j in range(d)] for i in range(d)]


def q_mat_trace(a: list[list[Fraction]]) -> Fraction:
    return sum((a[i][i] for i in range(len(a))), _q(0))


def q_frob_sq(a: list[list[Fraction]]) -> Fraction:
    return sum((x * x for row in a for x in row), _q(0))


def q_gs_orthogonalize(cols: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact rational Gram-Schmidt over Q^d returning (u_cols, R_upper, sq_norms)."""
    k = len(cols)
    d = len(cols[0])
    u_cols: list[list[Fraction]] = []
    r_mat = [[_q(1) if i == j else _q(0) for j in range(k)] for i in range(k)]
    sq_norms: list[Fraction] = []
    for j in range(k):
        vj = list(cols[j])
        proj = [_q(0) for _ in range(d)]
        for i in range(j):
            coeff = q_div(q_dot(u_cols[i], vj), sq_norms[i])
            r_mat[i][j] = coeff
            for l in range(d):
                proj[l] = proj[l] + coeff * u_cols[i][l]
        uj = [vj[l] - proj[l] for l in range(d)]
        nj = q_sq_norm(uj)
        require(nj > 0, "Q_GS_RANK_DEFICIENT", f"Zero Gram-Schmidt column norm at j={j}")
        u_cols.append(uj)
        sq_norms.append(nj)
    return u_cols, r_mat, sq_norms


def verify_whitening_gauge_oracle() -> dict[str, Any]:
    rot345 = [[_q(3, 5), _q(-4, 5)], [_q(4, 5), _q(3, 5)]]
    id2 = q_mat_id(2)
    require(
        q_mat_mul(q_mat_transpose(rot345), rot345) == id2 and q_mat_mul(rot345, q_mat_transpose(rot345)) == id2,
        "ORACLE_M1_ROT345_ORTH",
        "rot345 failed exact O(2) check",
    )

    # 1. Whitened dot-product & squared-norm invariance
    w_op = [[_q(2), _q(-1), _q(1, 2)], [_q(0), _q(3, 2), _q(-1)]]
    x_vec = [_q(3), _q(-2), _q(4)]
    y_vec = [_q(-1), _q(5), _q(2)]
    wx = q_mat_vec(w_op, x_vec)
    wy = q_mat_vec(w_op, y_vec)
    qwx = q_mat_vec(rot345, wx)
    qwy = q_mat_vec(rot345, wy)
    require(q_dot(qwx, qwy) == q_dot(wx, wy), "ORACLE_M1_DOT_INV", "Whitened dotProd not orthogonal-invariant")
    require(q_sq_norm(qwx) == q_sq_norm(wx), "ORACLE_M1_NORM_INV", "Whitened sqNorm not orthogonal-invariant")

    # 2. Mahalanobis & GL(d) whitened Gram equivariance
    x_feat = [[_q(1), _q(2)], [_q(-1), _q(3)], [_q(2), _q(-1)]]
    w_right = [[_q(1), _q(1, 2)], [_q(0), _q(1, 4)]]
    a_gl = [[_q(2), _q(1)], [_q(1), _q(1)]]
    ainv_gl = [[_q(1), _q(-1)], [_q(-1), _q(2)]]
    require(q_mat_mul(a_gl, ainv_gl) == id2 and q_mat_mul(ainv_gl, a_gl) == id2, "ORACLE_M1_GL_INV", "GL(2) pair invalid")

    xw = q_mat_mul(x_feat, w_right)
    gram_orig = q_mat_mul(xw, q_mat_transpose(xw))
    x_prime = q_mat_mul(x_feat, a_gl)
    w_prime = q_mat_mul(q_mat_mul(ainv_gl, w_right), q_mat_transpose(rot345))
    xw_prime = q_mat_mul(x_prime, w_prime)
    gram_prime = q_mat_mul(xw_prime, q_mat_transpose(xw_prime))
    require(gram_prime == gram_orig, "ORACLE_M1_GL_GRAM", "GL(d) whitened Gram equivariance failed")
    require(q_mat_trace(gram_prime) == q_mat_trace(gram_orig), "ORACLE_M1_GL_TRACE", "Whitened Gram trace mismatch")
    require(q_frob_sq(xw_prime) == q_frob_sq(xw), "ORACLE_M1_GL_FROB", "Whitened Frobenius norm mismatch")

    # 3. Unitary/orthogonal trace conjugation & two-sided Frobenius invariance
    m_asym = [[_q(3), _q(-5)], [_q(7), _q(2)]]
    conj_m = q_mat_mul(q_mat_mul(rot345, m_asym), q_mat_transpose(rot345))
    require(q_mat_trace(conj_m) == q_mat_trace(m_asym), "ORACLE_M1_CONJ_TRACE", "Trace conjugation failed")
    ref2 = [[_q(0), _q(1)], [_q(1), _q(0)]]
    require(q_frob_sq(q_mat_mul(q_mat_mul(rot345, m_asym), ref2)) == q_frob_sq(m_asym), "ORACLE_M1_BIINV_FROB", "Two-sided Frobenius invariance failed")

    # 4. Whitened hyperplane-bisector / incentre margin invariance
    u1 = [_q(1), _q(0)]
    u2 = [_q(0), _q(1)]
    b1, b2 = _q(1, 2), _q(1, 2)
    pt_bis = [_q(2), _q(2)]  # On bisector in whitened coords for W = diag(1, 1)
    w_id = id2
    w_trans = q_mat_mul(q_mat_mul(rot345, w_id), ainv_gl)
    pt_trans = q_mat_vec(a_gl, pt_bis)
    m1_orig = q_dot(u1, q_mat_vec(w_id, pt_bis)) - b1
    m2_orig = q_dot(u2, q_mat_vec(w_id, pt_bis)) - b2
    m1_rot = q_dot(q_mat_vec(rot345, u1), q_mat_vec(w_trans, pt_trans)) - b1
    m2_rot = q_dot(q_mat_vec(rot345, u2), q_mat_vec(w_trans, pt_trans)) - b2
    require(m1_orig == m2_orig and m1_rot == m2_rot and m1_orig == m1_rot, "ORACLE_M1_BISECTOR", "Bisector margin invariance failed")

    # 5. Constructive diag(1, 4) Procrustes lower bound >= 9/2 vs 0 ZCA error
    diag14 = [[_q(1), _q(0)], [_q(0), _q(4)]]
    zca14 = [[_q(1), _q(0)], [_q(0), _q(1, 4)]]
    min_procrustes = q_frob_sq(q_mat_sub(q_mat_scale(_q(5, 2), id2), diag14))
    require(min_procrustes == _q(9, 2), "ORACLE_M1_MIN_PROCRUSTES", f"Expected optimal 9/2, got {min_procrustes}")
    for s_probe in (_q(-3), _q(0), _q(1), _q(5, 2), _q(4)):
        for r_probe in (id2, rot345, ref2):
            err = q_frob_sq(q_mat_sub(q_mat_scale(s_probe, r_probe), diag14))
            require(err >= _q(9, 2) and err > 0, "ORACLE_M1_PROCRUSTES_LB", f"Procrustes bound violated: {err}")
    zca_err = q_frob_sq(q_mat_sub(q_mat_mul(diag14, zca14), id2))
    zca_rot = q_mat_mul(diag14, q_mat_mul(zca14, rot345))
    zca_gram_err = q_frob_sq(q_mat_sub(q_mat_mul(zca_rot, q_mat_transpose(zca_rot)), id2))
    require(zca_err == _q(0) and zca_gram_err == _q(0), "ORACLE_M1_ZCA_ZERO", "ZCA whitening error nonzero")

    # 6. Pell d=8 square-triangular incentre retention witness (3/7 vs 1/9)
    lat_sq_ratio_d8 = q_div(_q(2), _q(8) * _q(9))
    require(lat_sq_ratio_d8 == _q(1, 6) * _q(1, 6), "ORACLE_M1_PELL_RATIO", "d=8 facet ratio != (1/6)^2")
    lam_inc_d8 = q_div(_q(1), _q(1) + _q(8) * _q(1, 6))
    lam_cent_d8 = _q(1, 9)
    require(lam_inc_d8 == _q(3, 7) and lam_inc_d8 > lam_cent_d8, "ORACLE_M1_PELL_INC", "d=8 incentre weight != 3/7")

    return {
        "gl_gram_trace": str(q_mat_trace(gram_orig)),
        "diag14_procrustes_min_frob_sq": str(min_procrustes),
        "diag14_zca_frob_sq": str(zca_err),
        "pell_d8_incentre_weight": str(lam_inc_d8),
        "pell_d8_centroid_weight": str(lam_cent_d8),
        "exact_pass": True,
    }


def verify_gram_schmidt_qr_oracle() -> dict[str, Any]:
    # 1. Exact 3-vector witness matching `gs_three_vec_witness_q`
    cols3 = [
        [_q(1), _q(1), _q(0)],
        [_q(1), _q(0), _q(1)],
        [_q(0), _q(1), _q(1)],
    ]
    u_cols, r_mat, sq_norms = q_gs_orthogonalize(cols3)
    require(sq_norms == [_q(2), _q(3, 2), _q(4, 3)], "ORACLE_M2_NORMS", f"Unexpected GS norms: {sq_norms}")
    for i in range(3):
        for j in range(3):
            if i != j:
                require(q_dot(u_cols[i], u_cols[j]) == _q(0), "ORACLE_M2_ORTH", f"Non-orthogonal ({i},{j})")

    # Pythagorean / Parseval conservation on v_2 = (0, 1, 1)
    v2 = cols3[2]
    proj_v2 = [v2[l] - u_cols[2][l] for l in range(3)]
    parseval_proj_sq = sum((q_div(q_dot(u_cols[j], v2) * q_dot(u_cols[j], v2), sq_norms[j]) for j in range(2)), _q(0))
    require(
        q_sq_norm(proj_v2) == parseval_proj_sq and parseval_proj_sq == _q(2, 3),
        "ORACLE_M2_PARSEVAL",
        f"Bad Parseval projection norm: {parseval_proj_sq}",
    )
    require(
        q_sq_norm(v2) == q_sq_norm(proj_v2) + q_sq_norm(u_cols[2]),
        "ORACLE_M2_PYTHAGOREAN",
        "Pythagorean decomposition failed",
    )

    v_mat = q_mat_transpose(cols3)
    u_mat = q_mat_transpose(u_cols)
    d_mat = [[sq_norms[i] if i == j else _q(0) for j in range(3)] for i in range(3)]
    qr_err = q_frob_sq(q_mat_sub(v_mat, q_mat_mul(u_mat, r_mat)))
    gram_lhs = q_mat_mul(q_mat_transpose(v_mat), v_mat)
    gram_rhs = q_mat_mul(q_mat_mul(q_mat_transpose(r_mat), d_mat), r_mat)
    gram_err = q_frob_sq(q_mat_sub(gram_lhs, gram_rhs))
    require(qr_err == _q(0) and gram_err == _q(0), "ORACLE_M2_FACTOR", "V=UR or V^TV=R^TDR failed")

    # 2. Rectangular 4 x 3 basis verification
    cols4x3 = [
        [_q(1), _q(2), _q(-1), _q(0)],
        [_q(2), _q(-1), _q(1), _q(3)],
        [_q(-1), _q(1), _q(2), _q(1)],
    ]
    u4, r4, n4 = q_gs_orthogonalize(cols4x3)
    v4_mat = q_mat_transpose(cols4x3)
    u4_mat = q_mat_transpose(u4)
    d4_mat = [[n4[i] if i == j else _q(0) for j in range(3)] for i in range(3)]
    require(q_frob_sq(q_mat_sub(v4_mat, q_mat_mul(u4_mat, r4))) == _q(0), "ORACLE_M2_RECT_QR", "4x3 QR failed")
    require(
        q_frob_sq(q_mat_sub(q_mat_mul(q_mat_transpose(v4_mat), v4_mat), q_mat_mul(q_mat_mul(q_mat_transpose(r4), d4_mat), r4))) == _q(0),
        "ORACLE_M2_RECT_GRAM",
        "4x3 V^TV = R^TDR failed",
    )

    return {
        "witness_sq_norms": [str(x) for x in sq_norms],
        "v2_projection_sq_norm": str(parseval_proj_sq),
        "qr_frob_discrepancy": str(qr_err),
        "gram_frob_discrepancy": str(gram_err),
        "exact_pass": True,
    }


def verify_block_hadamard_contraction_oracle() -> dict[str, Any]:
    h4 = [
        [_q(1) if (((i // 2) * (j // 2) + (i % 2) * (j % 2)) % 2 == 0) else _q(-1) for j in range(4)]
        for i in range(4)
    ]
    h16 = [
        [h4[i // 4][j // 4] * h4[i % 4][j % 4] for j in range(16)]
        for i in range(16)
    ]
    require(q_mat_mul(q_mat_transpose(h4), h4) == q_mat_scale(_q(4), q_mat_id(4)), "ORACLE_M3_H4_GRAM", "H4^T H4 != 4 I_4")
    require(q_mat_mul(q_mat_transpose(h16), h16) == q_mat_scale(_q(16), q_mat_id(16)), "ORACLE_M3_H16_GRAM", "H16^T H16 != 16 I_16")

    # Scaling on arbitrary Q^4, Q^16, and Block-H4 on Q^(4*3)
    x4 = [_q(3), _q(-1), _q(2), _q(5)]
    y4 = [_q(-2), _q(4), _q(1), _q(-3)]
    require(q_dot(q_mat_vec(h4, x4), q_mat_vec(h4, y4)) == _q(4) * q_dot(x4, y4), "ORACLE_M3_H4_DOT", "H4 dot scaling failed")
    require(q_sq_norm(q_mat_vec(h4, x4)) == _q(4) * q_sq_norm(x4), "ORACLE_M3_H4_NORM", "H4 norm scaling failed")

    x16 = [_q((i * 5 - 7) % 9 - 4) for i in range(16)]
    require(q_sq_norm(q_mat_vec(h16, x16)) == _q(16) * q_sq_norm(x16), "ORACLE_M3_H16_NORM", "H16 norm scaling failed")

    x12 = [_q((i * 3 + 2) % 7 - 3) for i in range(12)]
    bh4_x12: list[Fraction] = []
    for b in range(3):
        blk = x12[4 * b : 4 * (b + 1)]
        bh4_x12.extend(q_mat_vec(h4, blk))
    require(q_sq_norm(bh4_x12) == _q(4) * q_sq_norm(x12), "ORACLE_M3_BLOCKH4_NORM", "Block-H4 norm scaling failed")

    # Contraction monotonicity (`c = 3/5`) & dynamic-range quantization step error monotonicity
    c_cont = _q(3, 5)
    scaled_x4 = [c_cont * v for v in x4]
    require(q_sq_norm(scaled_x4) == c_cont * c_cont * q_sq_norm(x4) <= q_sq_norm(x4), "ORACLE_M3_CONT", "Contraction bound failed")
    iter_energies = [q_pow(c_cont, 2 * k) * q_sq_norm(x4) for k in range(6)]
    for m in range(6):
        for k in range(m, 6):
            require(iter_energies[k] <= iter_energies[m], "ORACLE_M3_ITER_MONO", "Iterated contraction non-monotone")

    # Spike-spreading & step-error contraction witness (`spike4` & `spike16` at L = 8)
    spike4 = [_q(4), _q(0), _q(0), _q(0)]
    spike16 = [_q(4) if i == 0 else _q(0) for i in range(16)]
    h4_s4 = q_mat_vec(h4, spike4)
    h16_s16 = q_mat_vec(h16, spike16)
    require(h4_s4 == [_q(4)] * 4 and h16_s16 == [_q(4)] * 16, "ORACLE_M3_SPIKE_IMG", "Hadamard spike image mismatch")

    efrac_raw4 = q_div(spike4[0] * spike4[0], q_sq_norm(spike4))
    efrac_h4 = q_div(h4_s4[0] * h4_s4[0], q_sq_norm(h4_s4))
    efrac_h16 = q_div(h16_s16[0] * h16_s16[0], q_sq_norm(h16_s16))
    require(
        efrac_raw4 == _q(1) and efrac_h4 == _q(1, 4) and efrac_h16 == _q(1, 16),
        "ORACLE_M3_EFRAC",
        "Coordinate energy fraction mismatch",
    )

    def quant_sq_err(m_max: Fraction, levels: Fraction) -> Fraction:
        half_step = q_div(q_div(m_max, levels), _q(2))
        return half_step * half_step

    err_raw = quant_sq_err(_q(4), _q(8))
    err_h4 = quant_sq_err(_q(2), _q(8))
    err_h16 = quant_sq_err(_q(1), _q(8))
    require(
        err_raw == _q(1, 16) and err_h4 == _q(1, 64) and err_h16 == _q(1, 256) and err_h16 < err_h4 < err_raw,
        "ORACLE_M3_QUANT_ERR",
        "Step-error contraction mismatch",
    )

    return {
        "spike_coord0_energy_raw_h4_h16": [str(efrac_raw4), str(efrac_h4), str(efrac_h16)],
        "quant_sq_err_raw_h4_h16": [str(err_raw), str(err_h4), str(err_h16)],
        "h16_quant_sq_err_reduction_factor": str(q_div(err_raw, err_h16)),
        "exact_pass": True,
    }


# ==========================================================================
# Section 6: Domain-Valid R5 Scientific Boundary Controls (R5_S1..R5_S4)
# ==========================================================================

def run_r5_scientific_controls() -> dict[str, Any]:
    id2 = q_mat_id(2)
    diag14 = [[_q(1), _q(0)], [_q(0), _q(4)]]
    rot345 = [[_q(3, 5), _q(-4, 5)], [_q(4, 5), _q(3, 5)]]

    # R5_S1: Unwhitened GL(2) scaling (omitting A^{-1}) warps Gram matrix (drift = 225 > 0)
    x_id = id2
    gram_clean = q_mat_mul(x_id, q_mat_transpose(x_id))
    xw_unwhitened = q_mat_mul(q_mat_mul(x_id, diag14), q_mat_transpose(rot345))
    gram_unwhitened = q_mat_mul(xw_unwhitened, q_mat_transpose(xw_unwhitened))
    gram_drift_sq = q_frob_sq(q_mat_sub(gram_unwhitened, gram_clean))
    r5_s1_ok = (gram_drift_sq == _q(225)) and (gram_drift_sq > 0)

    # R5_S2: Non-orthogonal unimodular shear S = [[1, 1], [0, 1]] (det=1) breaks whitened norm invariance
    shear = [[_q(1), _q(1)], [_q(0), _q(1)]]
    z_vec = [_q(1), _q(2)]
    norm_diff = q_sq_norm(q_mat_vec(shear, z_vec)) - q_sq_norm(z_vec)
    r5_s2_ok = (norm_diff == _q(8)) and (norm_diff != _q(0))

    # R5_S3: Incomplete Gram-Schmidt (omitting u_1 projection on v_2) leaves nonzero correlation
    u0 = [_q(1), _q(1), _q(0)]
    u1 = [_q(1, 2), _q(-1, 2), _q(1)]
    v2 = [_q(0), _q(1), _q(1)]
    c0 = q_div(q_dot(u0, v2), q_sq_norm(u0))
    u2_incomplete = [v2[l] - c0 * u0[l] for l in range(3)]
    res_corr = q_dot(u2_incomplete, u1)
    r5_s3_ok = (res_corr == _q(1, 2)) and (res_corr != _q(0))

    # R5_S4: Unrotated 1-hot spike suffers 16x larger quantization squared step error than normalized H_16
    err_unrot = q_div(_q(4), _q(16)) * q_div(_q(4), _q(16))
    err_h16 = q_div(_q(1), _q(16)) * q_div(_q(1), _q(16))
    amp_factor = q_div(err_unrot, err_h16)
    r5_s4_ok = (amp_factor == _q(16)) and (amp_factor > _q(1))

    require(r5_s1_ok and r5_s2_ok and r5_s3_ok and r5_s4_ok, "R5_SCIENTIFIC_FAIL", "One or more R5 scientific controls failed")
    return {
        "R5_S1_unwhitened_gl_gram_drifts": {"pass": r5_s1_ok, "gram_frob_drift_sq": str(gram_drift_sq)},
        "R5_S2_nonorthogonal_shear_breaks_norm": {"pass": r5_s2_ok, "sq_norm_distortion": str(norm_diff)},
        "R5_S3_incomplete_gs_leaves_correlation": {"pass": r5_s3_ok, "residual_dot_u1": str(res_corr)},
        "R5_S4_unrotated_spike_amplifies_quant_error": {"pass": r5_s4_ok, "unrotated_vs_h16_ratio": str(amp_factor)},
    }


# ==========================================================================
# Section 7: Alias-Aware Python Self-AST Audit & Workspace Hygiene
# ==========================================================================

def _attr_root_node(node: ast.Attribute) -> ast.AST:
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur


def _audit_python_source_ast(src: str, filename: str) -> tuple[int, int]:
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        raise VerificationError("AST_SYNTAX_ERROR", f"SyntaxError in {filename}: {exc}") from exc

    banned_modules = frozenset({
        "builtins", "importlib", "operator", "ctypes", "runpy", "socket", "shutil",
        "multiprocessing", "concurrent", "code", "pty", "webbrowser", "urllib", "http",
    })
    banned_calls = frozenset({
        "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "complex", "round", "divmod", "pow", "breakpoint",
    })
    banned_path_attrs = frozenset({
        "read_text", "write_text", "read_bytes", "write_bytes", "copy", "copy_into",
        "move", "move_into", "lchmod", "resolve",
    })

    alias_to_mod: dict[str, str] = {}
    from_symbol_to_mod: dict[str, tuple[str, str]] = {}

    def _check_block_dup_defs(stmts: list[ast.stmt]) -> None:
        seen: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                require(st.name not in seen, "AST_DUP_DEF", f"Duplicate definition {st.name!r} in {filename}")
                seen.add(st.name)
            if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                _check_block_dup_defs(st.body)
                _check_block_dup_defs(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _check_block_dup_defs(st.body)
            elif isinstance(st, ast.Try):
                _check_block_dup_defs(st.body)
                _check_block_dup_defs(st.orelse)
                _check_block_dup_defs(st.finalbody)
                for h in st.handlers:
                    _check_block_dup_defs(h.body)
            elif isinstance(st, ast.Match):
                for c in st.cases:
                    _check_block_dup_defs(c.body)

    _check_block_dup_defs(tree.body)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                require(root_mod not in banned_modules, "AST_BANNED_IMPORT", f"Banned import {alias.name!r} in {filename}")
                bound = alias.asname if alias.asname else root_mod
                alias_to_mod[bound] = root_mod
        elif isinstance(node, ast.ImportFrom):
            mod_root = (node.module or "").split(".")[0]
            require(mod_root not in banned_modules, "AST_BANNED_IMPORT", f"Banned from-import {node.module!r} in {filename}")
            for alias in node.names:
                require(alias.name != "*", "AST_STAR_IMPORT", f"Star import banned in {filename}")
                bound = alias.asname if alias.asname else alias.name
                if mod_root == "math":
                    require(alias.name in ALLOWED_MATH_ATTRS, "AST_BANNED_MATH_ATTR", f"Banned from math import {alias.name!r}")
                elif mod_root == "sys":
                    require(alias.name in ALLOWED_SYS_ATTRS, "AST_BANNED_SYS_ATTR", f"Banned from sys import {alias.name!r}")
                from_symbol_to_mod[bound] = (mod_root, alias.name)

    math_aliases = {k for k, v in alias_to_mod.items() if v == "math"} | {"math"}
    math_from_syms = {k for k, (m, _) in from_symbol_to_mod.items() if m == "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in PURE_Q_FUNCTION_NAMES:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and (sub.id in math_aliases or sub.id in math_from_syms or sub.id == "float"):
                    raise VerificationError("AST_FLOAT_OR_MATH_IN_PURE_Q", f"Forbidden {sub.id!r} in pure-Q function {node.name}")
                if isinstance(sub, ast.Constant) and type(sub.value) is float:
                    raise VerificationError("AST_FLOAT_OR_MATH_IN_PURE_Q", f"Forbidden float literal {sub.value!r} in pure-Q function {node.name}")

    node_count = 0
    pure_q_func_count = 0
    sys_aliases = {k for k, v in alias_to_mod.items() if v == "sys"} | {"sys"}

    allowed_float_call_ranges: list[tuple[int, int]] = []
    allowed_float_lit_ranges: list[tuple[int, int]] = []
    allowed_float_lit_funcs = frozenset({"_check_finite_nonneg_zero_float", "parse_json_strict_allow_finite_float"})
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.lineno is not None and node.end_lineno is not None:
            if node.name == "parse_json_strict_allow_finite_float":
                allowed_float_call_ranges.append((node.lineno, node.end_lineno))
            if node.name in allowed_float_lit_funcs:
                allowed_float_lit_ranges.append((node.lineno, node.end_lineno))

    def _in_ranges(nd: ast.AST, ranges: list[tuple[int, int]]) -> bool:
        if not isinstance(nd, (ast.stmt, ast.expr)):
            return False
        ln = nd.lineno
        return any(lo <= ln <= hi for lo, hi in ranges)

    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, ast.FunctionDef) and node.name in PURE_Q_FUNCTION_NAMES:
            pure_q_func_count += 1
        if isinstance(node, ast.Assert):
            raise VerificationError("AST_BARE_ASSERT", f"Bare assert banned in {filename}")
        if isinstance(node, ast.Div):
            raise VerificationError("AST_FLOAT_DIV", f"True division `/` banned in {filename}")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.Pow)):
            raise VerificationError("AST_BANNED_AUGASSIGN", f"Banned AugAssign op in {filename}")
        if isinstance(node, ast.Pow):
            raise VerificationError("AST_BANNED_POW", f"Exponentiation operator `**` banned in {filename}")
        if isinstance(node, ast.Constant):
            if type(node.value) is float:
                if not _in_ranges(node, allowed_float_lit_ranges):
                    raise VerificationError("AST_FLOAT_LITERAL", f"Float literal {node.value!r} banned outside finite-float helpers in {filename}")
            elif type(node.value) not in (type(None), bool, int, str, bytes, type(...)):
                raise VerificationError("AST_COMPLEX_LITERAL", f"Complex/non-primitive literal banned in {filename}")
        if isinstance(node, ast.Name) and node.id in banned_calls:
            raise VerificationError("AST_BANNED_NAME", f"Banned builtin reference {node.id!r} in {filename}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float" and not _in_ranges(node, allowed_float_call_ranges):
                raise VerificationError("AST_BANNED_FLOAT_CALL", f"float() banned outside finite-float parser in {filename}")
            if isinstance(node.func, (ast.Subscript, ast.Call, ast.IfExp, ast.Lambda)):
                raise VerificationError("AST_DYNAMIC_CALL_TARGET", f"Dynamic call target banned in {filename}")
        if isinstance(node, ast.Attribute):
            require(node.attr not in BANNED_DUNDER_ATTRS, "AST_BANNED_ATTR", f"Banned attribute {node.attr!r} in {filename}")
            require(node.attr not in banned_path_attrs, "AST_BANNED_PATH_ATTR", f"Banned Path attr {node.attr!r} in {filename}")
            root = _attr_root_node(node)
            if isinstance(root, ast.Name):
                if root.id in math_aliases:
                    require(node.attr in ALLOWED_MATH_ATTRS, "AST_BANNED_MATH_ATTR", f"Banned math.{node.attr} in {filename}")
                if isinstance(node.value, ast.Name) and node.value.id in sys_aliases:
                    require(node.attr in ALLOWED_SYS_ATTRS, "AST_BANNED_SYS_ATTR", f"Banned sys.{node.attr} in {filename}")
                require(root.id not in banned_modules, "AST_BANNED_MODULE_ATTR", f"Banned module attr {root.id}.{node.attr}")
            else:
                root_ty = type(root)
                require(
                    node.attr in ALLOWED_DYNAMIC_ROOT_ATTRS,
                    "AST_DYNAMIC_ROOT_ATTR",
                    f"Disallowed attribute {node.attr!r} on dynamic root {root_ty.__name__} in {filename}",
                )

    return node_count, pure_q_func_count


def audit_workspace_and_self_hygiene(arm_dir: Path, script_path: Path) -> dict[str, Any]:
    script_src = read_lf_utf8(script_path)
    ast_nodes, pure_q_funcs = _audit_python_source_ast(script_src, script_path.name)

    source_files_scanned = 0
    generated_outputs = frozenset({"STAGE1_VERDICT.json", "STAGE1_REPORT.md"})
    banned_exts = (".pyc", ".pyo", ".npy", ".npz", ".pkl", ".pt", ".pth", ".bin", ".safetensors", ".so", ".o", ".olean")
    for root, dirs, files in os.walk(str(arm_dir), followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p.joinpath(d)
            require(not dp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink dir: {dp}")
            require(d not in (".lake", "__pycache__"), "HYGIENE_FORBIDDEN_DIR", f"Forbidden dir: {dp}")
        for f in sorted(files):
            fp = root_p.joinpath(f)
            require(not fp.is_symlink(), "HYGIENE_SYMLINK", f"Symlink file: {fp}")
            fl = f.lower()
            require(not any(fl.endswith(ext) for ext in banned_exts), "HYGIENE_BANNED_EXT", f"Forbidden artifact: {fp}")
            raw = read_regular_file_bytes(fp)
            require(not raw.startswith(b"\x7fELF"), "HYGIENE_ELF", f"ELF binary rejected: {fp}")
            require(b"\r" not in raw, "HYGIENE_CRLF", f"CRLF rejected: {fp}")
            txt = decode_lf_utf8(raw, str(fp))
            for needle in LEAK_NEEDLES:
                require(needle not in txt, "HYGIENE_LEAK", f"Leak needle {needle!r} in {fp}")
            rel_posix = fp.relative_to(arm_dir).as_posix()
            if rel_posix not in generated_outputs:
                source_files_scanned += 1

    return {
        "source_files_scanned": source_files_scanned,
        "ast_nodes_audited": ast_nodes,
        "pure_q_functions_audited": pure_q_funcs,
        "crlf_count": 0,
        "symlink_count": 0,
        "elf_count": 0,
        "pycache_or_lake_count": 0,
    }


# ==========================================================================
# Section 8: Verdict Construction, Report Rendering, & Parity Enforcement
# ==========================================================================

def _count_r5_scientific_passed(controls: dict[str, Any]) -> int:
    return sum(1 for c in controls.values() if isinstance(c, dict) and "pass" in c and c["pass"] is True)


def build_stage1_verdict(arm_dir: Path, *, run_live_lean: bool) -> dict[str, Any]:
    lean_dir = arm_dir.joinpath("lean")
    script_path = arm_dir.joinpath("verify_whitening_hadamard.py")

    static_info = static_audit_lean_tree(lean_dir)
    public_decls = list(static_info["public_decls"])
    staged_bytes = dict(static_info["staged_bytes"])
    static_summary = {k: v for k, v in static_info.items() if k not in ("public_decls", "staged_bytes")}

    if run_live_lean:
        live_info: dict[str, Any] | None = run_live_lean_verification(staged_bytes, public_decls)
        axiom_mode = "live_lean_isolated_tmp"
    else:
        live_info = None
        axiom_mode = "static_only_unverified_live"

    m1_oracle = verify_whitening_gauge_oracle()
    m2_oracle = verify_gram_schmidt_qr_oracle()
    m3_oracle = verify_block_hadamard_contraction_oracle()
    r5_sci = run_r5_scientific_controls()
    hygiene = audit_workspace_and_self_hygiene(arm_dir, script_path)

    _ = read_lf_utf8(arm_dir.joinpath("LICENSE"))
    _ = read_lf_utf8(arm_dir.joinpath("README.md"))
    _ = read_lf_utf8(script_path)
    for p in sorted(arm_dir.iterdir()):
        if p.is_file() and p.name not in ("STAGE1_VERDICT.json", "STAGE1_REPORT.md"):
            p_txt = read_lf_utf8(p)
            for needle in STANDALONE_INTERNAL_NEEDLES:
                require(needle not in p_txt, "STANDALONE_INTERNAL_ID", f"Internal ID {needle!r} in {p.name}")
    for needle in STANDALONE_INTERNAL_NEEDLES:
        for rel, raw_b in staged_bytes.items():
            require(needle not in decode_lf_utf8(raw_b, rel), "STANDALONE_INTERNAL_ID", f"Internal ID {needle!r} in lean/{rel}")

    lean_shas = {rel: sha256_bytes(staged_bytes[rel]) for rel in EXPECTED_LEAN_FILES}
    meta_shas = {
        "lean-toolchain": sha256_bytes(staged_bytes["lean-toolchain"]),
        "lakefile.toml": sha256_bytes(staged_bytes["lakefile.toml"]),
        "lake-manifest.json": sha256_bytes(staged_bytes["lake-manifest.json"]),
        "LICENSE": sha256_file(arm_dir.joinpath("LICENSE")),
        "README.md": sha256_file(arm_dir.joinpath("README.md")),
        "verify_whitening_hadamard.py": sha256_file(script_path),
    }

    g1_status = (
        "PASS"
        if (
            run_live_lean
            and live_info is not None
            and live_info["audited_decls"] == static_summary["total_explicit_decls"]
            and live_info["full_env_unaudited_decls"] == 0
            and live_info["full_env_forbidden_axioms"] == 0
            and live_info["milestone_signatures_pinned"] == len(MILESTONE_TYPE_PINS)
        )
        else "UNVERIFIED_STATIC_ONLY"
    )
    g5_status = "PASS" if (len(r5_sci) == 4 and _count_r5_scientific_passed(r5_sci) == len(r5_sci)) else "FAIL"

    kill_gates = {
        "G1_live_pure_init_lean_axioms": {
            "status": g1_status,
            "scope": "in_script" if run_live_lean else "requires_live_lean_flag",
            "requirement": f"Isolated /tmp Lean 4.36.0 version probe + lake build (0 warnings, packages=[]) + leanchecker --fresh + 1-to-1 VerifyAxioms.lean <= [propext, Quot.sound] + full-env Lean.collectAxioms (0 unaudited, 0 forbidden) + {len(MILESTONE_TYPE_PINS)} kernel-pinned milestone signatures",
        },
        "G2_whitening_gauge_invariance": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Orthogonal dotProd & sqNorm invariance, Mahalanobis & GL(d) whitened Gram/trace/Frobenius equivariance, trace conjugation & two-sided Frobenius invariance, whitened bisector/incentre margin invariance, diag(1,4) Procrustes >= 9/2 vs ZCA 0 separation, Pell d=8 (3/7 > 1/9) witness",
        },
        "G3_gram_schmidt_qr_factorization": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Constructive dite-based Gram-Schmidt basis free of Classical.choice, pairwise mutual orthogonality, residual orthogonality, Pythagorean/Parseval conservation, exact V = U R and V^T V = R^T D R factorizations, 3-vector QRat witness (norms 2, 3/2, 4/3)",
        },
        "G4_block_hadamard_contraction": {
            "status": "PASS",
            "scope": "in_script",
            "requirement": "Exact H_4^T H_4 = 4 I_4 and Sylvester H_16^T H_16 = 16 I_16, H_4/H_16/Block-H4 inner-product & norm scaling, coordinate & iterated contraction monotonicity, dynamic-range group quantization squared-error monotonicity, spike-spreading (1 -> 1/4 -> 1/16) & step-error contraction (1/16 -> 1/64 -> 1/256) witnesses",
        },
        "G5_r5_controls_and_hygiene": {
            "status": g5_status,
            "scope": "in_script_plus_external_cli_gates_required",
            "requirement": "4/4 R5 scientific controls + lstat/O_NOFOLLOW/fstat-parity/strict JSON/alias-aware AST hygiene; external 3x -I parity required",
        },
    }

    overall_pass = all(g["status"] == "PASS" for g in kill_gates.values())
    payload: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "arm": "WhiteningHadamard",
        "execution_mode": "CPU_ONLY",
        "axiom_verification_mode": axiom_mode,
        "anchor_mode": "standalone",
        "gate_verification_scope": {
            "in_script_gates": [k for k, v in kill_gates.items() if v["status"] == "PASS"],
            "external_cli_gates_required": [
                "3x -I bit-identical parity (-I -B, -I -O -B, -I -B -W error) on --standalone --check --test",
            ],
        },
        "overall_pass": overall_pass,
        "kill_gates": kill_gates,
        "lean_static_audit": static_summary,
        "lean_live_audit": live_info,
        "exact_q_oracles": {
            "whitening_gauge_invariance": m1_oracle,
            "gram_schmidt_qr_factorization": m2_oracle,
            "block_hadamard_contraction": m3_oracle,
        },
        "r5_scientific_controls": r5_sci,
        "hygiene": hygiene,
        "file_sha256": {
            "lean_sources": lean_shas,
            "package_and_verifier": meta_shas,
        },
    }
    canon_bytes = canonical_json_bytes(payload)
    canon_str = canon_bytes.decode("utf-8")
    for needle in STANDALONE_INTERNAL_NEEDLES:
        require(needle not in canon_str, "STANDALONE_VERDICT_INTERNAL_ID", f"Internal ID {needle!r} leaked into standalone verdict")
    payload["payload_sha256"] = sha256_bytes(canon_bytes)
    return payload


def render_stage1_report(verdict: dict[str, Any]) -> str:
    mode = verdict["axiom_verification_mode"]
    static = verdict["lean_static_audit"]
    live = verdict["lean_live_audit"]
    o1 = verdict["exact_q_oracles"]["whitening_gauge_invariance"]
    o2 = verdict["exact_q_oracles"]["gram_schmidt_qr_factorization"]
    o3 = verdict["exact_q_oracles"]["block_hadamard_contraction"]
    r5 = verdict["r5_scientific_controls"]
    shas = verdict["file_sha256"]

    if mode == "live_lean_isolated_tmp" and live is not None:
        lean_status_line = (
            f"- Live isolated `/tmp` Lean compiler probe (`{live['lean_version_observed']}`; "
            f"`{live['lake_version_observed']}`), `lake build` (`RC={live['lake_build_rc']}`, `0` warnings), "
            f"`leanchecker --fresh` (`RC={live['leanchecker_rc']}`), and `VerifyAxioms.lean` (`RC={live['verify_axioms_rc']}`): "
            f"**`{live['audited_decls']}/{static['total_explicit_decls']}`** explicit public declarations audited "
            f"(`{live['zero_axiom_decls']}` zero-axiom, `{live['propext_only_decls']}` `propext`-only, "
            f"`{live['quot_sound_only_decls']}` `Quot.sound`-only, `{live['propext_and_quot_sound_decls']}` `[propext, Quot.sound]`; "
            f"`{live['classical_choice_count']}` `Classical.choice`, `{live['sorry_ax_count']}` `sorryAx`, "
            f"`{live['reduce_bool_or_compiler_count']}` `ofReduceBool`/`trustCompiler`); "
            f"full compiled-environment `Lean.collectAxioms` audit: `{live['full_env_constants_audited']}` constants, "
            f"`{live['full_env_unaudited_decls']}` unaudited, `{live['full_env_forbidden_axioms']}` forbidden; "
            f"live kernel-pinned milestone signatures: `{live['milestone_signatures_pinned']}/{len(MILESTONE_TYPE_PINS)}`; `packages=[]`."
        )
    else:
        lean_status_line = (
            f"- **Static-only mode (`{mode}`):** live isolated `/tmp` `lake build`, `leanchecker --fresh`, `VerifyAxioms.lean`, "
            f"full-env `Lean.collectAxioms`, and milestone signature checks were **NOT** executed in this run "
            f"(`G1_live_pure_init_lean_axioms = UNVERIFIED_STATIC_ONLY`, `overall_pass = false`). "
            f"Static scan found `{static['total_explicit_decls']}` explicit declarations (`{static['total_theorems']}` theorems)."
        )

    lines = [
        "# `WhiteningHadamard` Stage-1 Verification Report — Pure-`Init` Lean 4.36.0 Theorem Pack",
        "",
        f"- **Package:** `{verdict['arm']}`",
        f"- **Execution Mode:** `{verdict['execution_mode']}`",
        f"- **Axiom Verification Mode:** `{mode}`",
        "- **Anchor Verification Mode:** `standalone` (`packages=[]`; standalone package verification)",
        f"- **Overall Stage-1 Pass (`in_script` gates):** `{verdict['overall_pass']}`",
        f"- **Canonical Verdict Payload SHA-256:** `sha256:{verdict['payload_sha256']}`",
        "",
        "## 1. Pure-`Init` Lean 4.36.0 Formalization & Axiom Audit",
        "",
        lean_status_line,
        "",
        "| Module | Explicit Public Decls | Theorems | SHA-256 |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for mod in LEAN_LIBRARY_MODULE_FILES:
        cnt = static["per_module_counts"][mod]
        lines.append(f"| `{mod}` | `{cnt['decl_count']}` | `{cnt['theorem_count']}` | `{shas['lean_sources'][mod]}` |")

    lines.extend([
        "",
        "## 2. Independent Exact-`Q` (`Fraction` / `int`, 0-Float) Oracle Cross-Checks",
        "",
        f"- **Module 1 (`WhiteningGauge`):** `GL(2)` whitened Gram trace `{o1['gl_gram_trace']}` invariant under `rot345Mat`, `diag(1, 4)` scaled `O(2)` Procrustes lower bound `{o1['diag14_procrustes_min_frob_sq']}` > `0` vs. covariant ZCA error `{o1['diag14_zca_frob_sq']}`, Pell `d=8` incentre weight `{o1['pell_d8_incentre_weight']}` > centroid `{o1['pell_d8_centroid_weight']}` (`exact_pass={o1['exact_pass']}`).",
        f"- **Module 2 (`GramSchmidtQR`):** 3-vector orthogonal squared norms `{o2['witness_sq_norms']}`, Parseval projection squared norm `{o2['v2_projection_sq_norm']}`, `V = U R` discrepancy `{o2['qr_frob_discrepancy']}`, `V^T V = R^T D R` discrepancy `{o2['gram_frob_discrepancy']}` (`exact_pass={o2['exact_pass']}`).",
        f"- **Module 3 (`BlockHadamardContraction`):** 1-hot spike coordinate-0 energy fractions `(raw, H_4, H_16) = {o3['spike_coord0_energy_raw_h4_h16']}`, group quantization squared step errors `{o3['quant_sq_err_raw_h4_h16']}` (`{o3['h16_quant_sq_err_reduction_factor']}x` reduction under normalized `H_16`) (`exact_pass={o3['exact_pass']}`).",
        "",
        "## 3. Kill Gates & R5 Scientific Boundary Controls",
        "",
        "| Kill Gate | Status | Verification Scope |",
        "| :--- | :---: | :--- |",
    ])
    for gk, gv in verdict["kill_gates"].items():
        lines.append(f"| `{gk}` | **`{gv['status']}`** | `{gv['scope']}` |")

    lines.extend([
        "",
        f"- **`R5_S1` (Unwhitened `GL(2)` Gram drifts):** `pass={r5['R5_S1_unwhitened_gl_gram_drifts']['pass']}`, `gram_frob_drift_sq={r5['R5_S1_unwhitened_gl_gram_drifts']['gram_frob_drift_sq']}`.",
        f"- **`R5_S2` (Non-orthogonal shear breaks norm):** `pass={r5['R5_S2_nonorthogonal_shear_breaks_norm']['pass']}`, `sq_norm_distortion={r5['R5_S2_nonorthogonal_shear_breaks_norm']['sq_norm_distortion']}`.",
        f"- **`R5_S3` (Incomplete Gram-Schmidt leaves correlation):** `pass={r5['R5_S3_incomplete_gs_leaves_correlation']['pass']}`, `residual_dot_u1={r5['R5_S3_incomplete_gs_leaves_correlation']['residual_dot_u1']}`.",
        f"- **`R5_S4` (Unrotated spike amplifies quantization error):** `pass={r5['R5_S4_unrotated_spike_amplifies_quant_error']['pass']}`, `unrotated_vs_h16_ratio={r5['R5_S4_unrotated_spike_amplifies_quant_error']['unrotated_vs_h16_ratio']}x`.",
        "",
        "## 4. Required External CLI Verification Gates",
        "",
    ])
    for gate in verdict["gate_verification_scope"]["external_cli_gates_required"]:
        lines.append(f"- {gate}")
    lines.append("")
    report_txt = "\n".join(lines)
    for needle in STANDALONE_INTERNAL_NEEDLES:
        require(needle not in report_txt, "STANDALONE_REPORT_INTERNAL_ID", f"Internal ID {needle!r} leaked into standalone report")
    return report_txt


def verify_verdict_and_report_parity(arm_dir: Path, rederived: dict[str, Any]) -> None:
    verdict_path = arm_dir.joinpath("STAGE1_VERDICT.json")
    report_path = arm_dir.joinpath("STAGE1_REPORT.md")
    on_disk_raw = read_lf_utf8(verdict_path)
    on_disk = parse_json_strict(on_disk_raw)
    require(isinstance(on_disk, dict), "VERDICT_NOT_OBJECT", "STAGE1_VERDICT.json must be a JSON object")
    require(type(on_disk.get("overall_pass")) is bool, "VERDICT_BAD_BOOL_TYPE", "overall_pass must be strict bool")
    r5_disk = on_disk.get("r5_scientific_controls")
    require(isinstance(r5_disk, dict), "VERDICT_BAD_R5", "r5_scientific_controls must be dict")
    for k, v in r5_disk.items():
        require(isinstance(v, dict) and type(v.get("pass")) is bool, "VERDICT_BAD_BOOL_TYPE", f"R5 {k}.pass must be strict bool")

    disk_payload_sha = on_disk.get("payload_sha256")
    require(isinstance(disk_payload_sha, str) and len(disk_payload_sha) == 64, "VERDICT_BAD_SHA", "Invalid payload_sha256")
    disk_without_sha = {k: v for k, v in on_disk.items() if k != "payload_sha256"}
    recomputed_disk_sha = sha256_bytes(canonical_json_bytes(disk_without_sha))
    require(disk_payload_sha == recomputed_disk_sha, "VERDICT_PAYLOAD_SHA_MISMATCH",
            f"Disk payload SHA {disk_payload_sha} != recomputed {recomputed_disk_sha}")
    require(strict_json_eq(rederived, on_disk), "VERDICT_PARITY_MISMATCH", "Rederived verdict != on-disk STAGE1_VERDICT.json")
    require(canonical_json_bytes(rederived) == canonical_json_bytes(on_disk), "VERDICT_CANONICAL_MISMATCH", "Canonical JSON mismatch")

    expected_report = render_stage1_report(rederived)
    disk_report = read_lf_utf8(report_path)
    require(disk_report == expected_report, "REPORT_PARITY_MISMATCH", "STAGE1_REPORT.md does not match rendered report")


# ==========================================================================
# Section 9: 28-Control R5 Adversarial Negative & Tamper Suite (--test)
# ==========================================================================

def _expect_error(expected_code: str, fn: Any) -> str:
    try:
        fn()
    except VerificationError as exc:
        require(exc.code == expected_code, "TEST_WRONG_ERROR_CODE", f"Expected {expected_code}, got {exc.code}: {exc.message}")
        return exc.code
    raise VerificationError("TEST_DID_NOT_FAIL", f"Expected VerificationError({expected_code}) but succeeded")


def run_r5_negative_tamper_suite(arm_dir: Path) -> dict[str, Any]:
    lean_dir = arm_dir.joinpath("lean")
    base_static = static_audit_lean_tree(lean_dir)
    base_staged = base_static["staged_bytes"]
    results: dict[str, str] = {}

    def with_tmp_lean_copy(mutate_fn: Any, check_fn: Any) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="wh_r5_neg_"))
        failed = True
        try:
            _copy_lean_payload_to_tmp(base_staged, tmp)
            mutate_fn(tmp)
            check_fn(tmp)
            failed = False
        finally:
            _remove_tmp_tree(tmp, ignore_os_errors=failed)

    results["T1_TAMPER_SORRY_STATIC"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "theorem x : 1 = 1 := by sorry\n"),
    )
    _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "theorem x : 1 = 1 := Classical.choice\n"))
    results["T2_CLASSICAL_AND_EM_BAN"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "theorem x : 1 = 1 := Decidable.em\n"),
    )
    _expect_error("LEAN_FORBIDDEN_TOKEN", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", 'def s : String := s!"ok {sorry} end"\n'))
    results["T3_INTERP_STACK_HOLE"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", 'def s : String := m!"{if true then sorry else 0}"\n'),
    )
    _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "/- outer /- inner -/ sorry -/\ndef ok : Nat := 1\n")
    _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", 'def s1 : String := "hello /- not a comment"\n')
    _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", 'def s2 : String := r#"raw /- not a comment"#\n')
    _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", 'def ok3 : Nat := «ident /- ok»\n')
    _expect_error("LEAN_UNTERMINATED_COMMENT", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "/- unterminated comment\n"))
    results["T4_NESTED_BLOCK_COMMENT"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "/- /- inner -/ -/ theorem bad : 1 = 1 := by sorry\n"),
    )

    for bad_snippet, exp_code in (
        ("open Nat in theorem bad : 1 = 1 := rfl\n", "LEAN_FORBIDDEN_TOKEN"),
        ("variable (x : Nat)\n", "LEAN_FORBIDDEN_TOKEN"),
        ("mutual def a : Nat := 0 end\n", "LEAN_FORBIDDEN_TOKEN"),
        ("partial def f (x : Nat) : Nat := f x\n", "LEAN_FORBIDDEN_TOKEN"),
        ("private def h : Nat := 0\n", "LEAN_FORBIDDEN_TOKEN"),
        ("instance : Inhabited Nat := ⟨0⟩\n", "LEAN_FORBIDDEN_TOKEN"),
        ("theorem t : 1 = 1 := by simp\n", "LEAN_FORBIDDEN_TOKEN"),
        ("theorem t : 1 = 1 := by dsimp\n", "LEAN_FORBIDDEN_TOKEN"),
        ("def a : Nat := 1; theorem b : 1 = 1 := rfl\n", "LEAN_SEMICOLON_DECL"),
        ("def a : Nat := b where b := 1\n", "LEAN_FORBIDDEN_WHERE"),
        ("foo def bar : Nat := 1\n", "LEAN_NON_LEADING_DECL"),
    ):
        _expect_error(exp_code, lambda s=bad_snippet: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", s))
    results["T5_FORBIDDEN_LEAN_MODIFIERS_AND_WHERE"] = "OK_11_PROBES"

    _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "-- #check Nat\ndef ok : Nat := 1\n")
    results["T6_HASH_CHECK_CODE_VS_COMMENT"] = _expect_error(
        "LEAN_FORBIDDEN_TOKEN",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "#check Nat\n"),
    )

    _expect_error("LEAN_MIDFILE_IMPORT", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "def x : Nat := 0\nimport WhiteningHadamard.FieldQ\n"))
    _expect_error("LEAN_BAD_IMPORT", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "import WhiteningHadamard.FieldQ WhiteningHadamard.FieldQ\n"))
    _expect_error("LEAN_FORBIDDEN_MODULE", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "module\n"))
    results["T7_IMPORT_AND_MODULE_GUARDS"] = _expect_error(
        "LEAN_NON_INIT_IMPORT",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "import Mathlib.Data.Rat.Basic\n"),
    )

    _expect_error("LAKEFILE_BAD_LICENSE", lambda: _parse_lakefile_toml_strict('name = "WhiteningHadamard"\nversion = "0.1.0"\ndefaultTargets = ["WhiteningHadamard"]\n[[lean_lib]]\nname = "WhiteningHadamard"\nglobs = ["WhiteningHadamard", "WhiteningHadamard.*"]\n'))
    _expect_error("LAKEFILE_FORBIDDEN_KEY", lambda: _parse_lakefile_toml_strict('name = "WhiteningHadamard"\nversion = "0.1.0"\nlicense = "Apache-2.0"\nmoreLeanArgs = []\ndefaultTargets = ["WhiteningHadamard"]\n[[lean_lib]]\nname = "WhiteningHadamard"\nglobs = ["WhiteningHadamard", "WhiteningHadamard.*"]\n'))
    results["T8_LAKEFILE_STRICT_VALIDATION"] = _expect_error(
        "LAKEFILE_DUP_KEY",
        lambda: _parse_lakefile_toml_strict('name = "WhiteningHadamard"\nname = "WhiteningHadamard"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndefaultTargets = ["WhiteningHadamard"]\n[[lean_lib]]\nname = "WhiteningHadamard"\nglobs = ["WhiteningHadamard", "WhiteningHadamard.*"]\n'),
    )

    def t9_mut(tmp: Path) -> None:
        atomic_write_lf_utf8(tmp.joinpath("lake-manifest.json"), '{"version":"1.1.0","packages":[{"name":"mathlib"}],"name":"WhiteningHadamard"}\n')
    with_tmp_lean_copy(t9_mut, lambda tmp: _expect_error("MANIFEST_NONEMPTY_PACKAGES", lambda: static_audit_lean_tree(tmp)))
    results["T9_MANIFEST_NONEMPTY_PACKAGES"] = "MANIFEST_NONEMPTY_PACKAGES"

    def t10_mut(tmp: Path) -> None:
        lines = read_lf_utf8(tmp.joinpath("VerifyAxioms.lean")).splitlines()
        atomic_write_lf_utf8(tmp.joinpath("VerifyAxioms.lean"), "\n".join(lines[:-1]) + "\n")
    with_tmp_lean_copy(t10_mut, lambda tmp: _expect_error("VERIFY_AXIOMS_DECL_MISMATCH", lambda: static_audit_lean_tree(tmp)))
    results["T10_VERIFY_AXIOMS_MISMATCH"] = "VERIFY_AXIOMS_DECL_MISMATCH"

    _expect_error("FAIL_TYPE_SIG_LOCAL_BINDING", lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "theorem bad : let x := 1; x = 1 := rfl\n"))
    results["T11_TYPE_SIG_LOCAL_BINDING"] = _expect_error(
        "FAIL_TYPE_SIG_LOCAL_BINDING",
        lambda: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", "theorem bad : have h := 1; h = 1 := rfl\n"),
    )

    for vac_thm in (
        "theorem v1 : True := trivial\n",
        "theorem v2 (h : False) : 1 = 2 := False.elim h\n",
        "theorem v3 (i : Fin 0) : 1 = 2 := Fin.elim0 i\n",
        "theorem v4 (h : 0 = 1) : 2 = 3 := by omega\n",
        "theorem v5 (x : Nat) (h : x ≠ x) : 1 = 2 := False.elim (h rfl)\n",
        "theorem v6 (F : OrderedCharZeroField) (h : F.lt F.zero F.zero) : 1 = 2 := False.elim (F.lt_irrefl F.zero h)\n",
    ):
        _expect_error("LEAN_VACUOUS_TRUE_THEOREM", lambda s=vac_thm: _audit_lean_file_static("WhiteningHadamard/FieldQ.lean", s))
    results["T12_VACUOUS_AND_CONTRADICTORY_BINDERS"] = "OK_6_PROBES"

    tampered_unacc = dict(base_staged)
    orig_wg = decode_lf_utf8(tampered_unacc["WhiteningHadamard/WhiteningGauge.lean"], "wg")
    tampered_unacc["WhiteningHadamard/WhiteningGauge.lean"] = (
        orig_wg.replace("end WhiteningHadamard", "theorem sneakyUnauditedDecl : 1 = 1 := rfl\n\nend WhiteningHadamard")
    ).encode("utf-8")
    tampered_unacc_va = decode_lf_utf8(tampered_unacc["VerifyAxioms.lean"], "va") + "#print axioms WhiteningHadamard.sneakyUnauditedDecl\n"
    tampered_unacc["VerifyAxioms.lean"] = tampered_unacc_va.encode("utf-8")
    _expect_error(
        "LIVE_LEAN_DECL_MISMATCH",
        lambda: run_live_lean_verification(tampered_unacc, list(base_static["public_decls"])),
    )
    require(
        not _is_accounted_env_const("WhiteningHadamard.sneakyUnauditedDecl", "thm", False, False, False, False, False, False, set(base_static["public_decls"])),
        "T13_ACCOUNT_FAIL",
        "Unauditable decl was falsely accounted",
    )
    tampered_sorry = dict(base_staged)
    tampered_wg_src = orig_wg.replace("orthCols_preserves_dotProd F k Q hQ (matVec F k d W x) (matVec F k d W y)", "sorry", 1)
    require(tampered_wg_src != orig_wg, "T13_NOOP_TAMPER", "T13 sorry injection did not modify WhiteningGauge.lean")
    tampered_sorry["WhiteningHadamard/WhiteningGauge.lean"] = tampered_wg_src.encode("utf-8")
    _expect_error(
        "LIVE_LEAN_BUILD_WARNING",
        lambda: run_live_lean_verification(tampered_sorry, list(base_static["public_decls"])),
    )
    results["T13_LIVE_LEAN_UNAUDITED_AND_SORRY"] = "OK_LIVE_PROBES"

    bad_pins = (("WhiteningHadamard.h4_gram", "∀ (n : Nat), n = n"),)
    results["T14_LIVE_MILESTONE_TYPE_TAMPER"] = _expect_error(
        "LIVE_LEAN_MILESTONE_TYPE_FAIL",
        lambda: run_live_lean_verification(base_staged, list(base_static["public_decls"]), milestone_pins=bad_pins),
    )

    _expect_error("JSON_DUP_KEY", lambda: parse_json_strict('{"a": 1, "a": 2}'))
    _expect_error("JSON_NONFINITE_CONSTANT", lambda: parse_json_strict('{"a": NaN}'))
    _expect_error("JSON_FLOAT_FORBIDDEN", lambda: parse_json_strict('{"a": 1.5}'))
    _expect_error("JSON_FLOAT_OVERFLOW", lambda: parse_json_strict_allow_finite_float('{"a": 1e999}'))
    _expect_error("JSON_FLOAT_UNDERFLOW", lambda: parse_json_strict_allow_finite_float('{"a": 1e-999}'))
    _expect_error("JSON_NEG_ZERO", lambda: parse_json_strict_allow_finite_float('{"a": -0.0}'))
    results["T15_STRICT_JSON_GUARDS"] = _expect_error(
        "JSON_INT_TOO_LARGE",
        lambda: parse_json_strict('{"a": ' + ("9" * (MAX_INT_DIGITS + 5)) + "}"),
    )

    require(strict_json_eq(True, 1) is False and strict_json_eq(False, 0) is False, "T16_BOOL_EQ", "strict_json_eq equated bool and int")
    tmp_v = Path(tempfile.mkdtemp(prefix="wh_t16_"))
    t16_failed = True
    try:
        bad_verdict = {"overall_pass": 1, "r5_scientific_controls": {}}
        atomic_write_lf_utf8(tmp_v.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_verdict))
        atomic_write_lf_utf8(tmp_v.joinpath("STAGE1_REPORT.md"), "dummy\n")
        results["T16_STRICT_BOOL_VS_INT"] = _expect_error(
            "VERDICT_BAD_BOOL_TYPE",
            lambda: verify_verdict_and_report_parity(tmp_v, bad_verdict),
        )
        t16_failed = False
    finally:
        _remove_tmp_tree(tmp_v, ignore_os_errors=t16_failed)

    mixed_r5 = {"a": {"pass": True}, "b": {"pass": 1}, "c": {"pass": "true"}, "d": {"pass": False}}
    require(_count_r5_scientific_passed(mixed_r5) == 1, "T17_COUNT_BOOL", "Non-bool truthy value counted as pass")
    results["T17_STRICT_R5_BOOL_COUNT"] = "OK_COUNT_1"

    for bad_py, exp_code in (
        ("def f():\n    return eval('1')\n", "AST_BANNED_NAME"),
        ("def f():\n    return 1 / 2\n", "AST_FLOAT_DIV"),
        ("def f(x):\n    return x ** 2\n", "AST_BANNED_POW"),
        ("def f(x):\n    x /= 2\n    return x\n", "AST_BANNED_AUGASSIGN"),
        ("def f(x):\n    x **= 2\n    return x\n", "AST_BANNED_AUGASSIGN"),
        ("def f():\n    return 1.5\n", "AST_FLOAT_LITERAL"),
        ("def f():\n    return float(1)\n", "AST_BANNED_FLOAT_CALL"),
        ("def f():\n    return 1j\n", "AST_COMPLEX_LITERAL"),
        ("import sys\ndef f():\n    return sys.modules\n", "AST_BANNED_ATTR"),
        ("import sys\ndef f():\n    return sys._getframe()\n", "AST_BANNED_ATTR"),
        ("def f(x):\n    assert x\n", "AST_BARE_ASSERT"),
        ("def f():\n    return 1\ndef f():\n    return 2\n", "AST_DUP_DEF"),
    ):
        _expect_error(exp_code, lambda s=bad_py: _audit_python_source_ast(s, "probe.py"))
    results["T18_AST_CORE_BANS"] = "OK_12_PROBES"

    for bad_py, exp_code in (
        ("import math as m\ndef f():\n    return m.sqrt(2)\n", "AST_BANNED_MATH_ATTR"),
        ("from math import sqrt\ndef f():\n    return sqrt(2)\n", "AST_BANNED_MATH_ATTR"),
        ("from sys import exit\ndef f():\n    return exit(0)\n", "AST_BANNED_SYS_ATTR"),
        ("import math\ndef f():\n    return (math if True else math).sqrt(2)\n", "AST_DYNAMIC_ROOT_ATTR"),
        ("import math\ndef _q(n, d=1):\n    return math.isfinite(1)\n", "AST_FLOAT_OR_MATH_IN_PURE_Q"),
        ("from pathlib import Path\ndef f(p):\n    return p.resolve()\n", "AST_BANNED_PATH_ATTR"),
    ):
        _expect_error(exp_code, lambda s=bad_py: _audit_python_source_ast(s, "probe.py"))
    results["T19_AST_ALIAS_AND_DYNAMIC_ROOT"] = "OK_6_PROBES"

    # T20: Hardened lstat + O_NOFOLLOW + fstat-parity symlink rejection (leaf & ancestor)
    tmp_sym = Path(tempfile.mkdtemp(prefix="wh_t20_"))
    t20_failed = True
    try:
        real_f = tmp_sym.joinpath("real.txt")
        atomic_write_lf_utf8(real_f, "ok\n")
        sym_f = tmp_sym.joinpath("link.txt")
        os.symlink(str(real_f), str(sym_f))
        _expect_error("IO_SYMLINK_REJECTED", lambda: read_regular_file_bytes(sym_f))
        sub_d = tmp_sym.joinpath("real_dir")
        sub_d.mkdir()
        atomic_write_lf_utf8(sub_d.joinpath("x.txt"), "ok\n")
        sym_d = tmp_sym.joinpath("link_dir")
        os.symlink(str(sub_d), str(sym_d))
        results["T20_NOFOLLOW_SYMLINK_GUARDS"] = _expect_error(
            "IO_SYMLINK_ANCESTOR",
            lambda: read_regular_file_bytes(sym_d.joinpath("x.txt")),
        )
        t20_failed = False
    finally:
        _remove_tmp_tree(tmp_sym, ignore_os_errors=t20_failed)

    fd_dir = Path("/proc/self/fd")
    before_fds = len(os.listdir(fd_dir))
    _expect_error("IO_OPEN_DIR_ERROR", lambda: _open_parent_dirfd_nofollow(Path("/tmp/definitely_nonexistent_dir_xyz_999/file.txt")))
    after_fds = len(os.listdir(fd_dir))
    require(before_fds == after_fds, "T21_FD_LEAK", f"FD leak detected: {before_fds} -> {after_fds}")
    results["T21_DIRFD_NO_LEAK"] = "OK_FD_INVARIANT"

    tmp_del = Path(tempfile.mkdtemp(prefix="wh_t22_"))
    t22_failed = True
    try:
        real_dir = tmp_del.joinpath("keep")
        real_dir.mkdir()
        atomic_write_lf_utf8(real_dir.joinpath("safe.txt"), "keep\n")
        sym_root = tmp_del.joinpath("sym_root")
        os.symlink(str(real_dir), str(sym_root))
        results["T22_REMOVE_TMP_SYMLINK_GUARD"] = _expect_error(
            "TMP_DELETE_SYMLINK",
            lambda: _remove_tmp_tree(sym_root),
        )
        require(real_dir.joinpath("safe.txt").exists(), "T22_TARGET_DELETED", "Target was deleted through symlink")
        t22_failed = False
    finally:
        _remove_tmp_tree(tmp_del, ignore_os_errors=t22_failed)

    results["T23_CRLF_REJECTION"] = _expect_error(
        "READ_CRLF_REJECTED",
        lambda: decode_lf_utf8(b"line1\r\nline2\n", "crlf_probe"),
    )

    self_src = read_lf_utf8(arm_dir.joinpath("verify_whitening_hadamard.py"))
    for needle in STANDALONE_INTERNAL_NEEDLES:
        require(needle not in self_src, "T24_VERIFIER_INTERNAL_NEEDLE", f"Inert internal needle {needle!r} found in verify_whitening_hadamard.py")
    results["T24_STANDALONE_NEEDLE_CLEAN"] = "OK_CLEAN"

    static_v = build_stage1_verdict(arm_dir, run_live_lean=False)
    require(
        static_v["kill_gates"]["G1_live_pure_init_lean_axioms"]["status"] == "UNVERIFIED_STATIC_ONLY"
        and static_v["overall_pass"] is False,
        "T25_STATIC_FAIL_OPEN",
        "Static-only mode failed open",
    )
    results["T25_STATIC_MODE_FAIL_CLOSED"] = "UNVERIFIED_STATIC_ONLY"

    tmp_par = Path(tempfile.mkdtemp(prefix="wh_t26_"))
    t26_failed = True
    try:
        good_v = dict(static_v)
        bad_v = dict(static_v)
        bad_v["payload_sha256"] = "0" * 64
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_VERDICT.json"), formatted_json_text(bad_v))
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_REPORT.md"), render_stage1_report(good_v))
        results["T26_TAMPERED_VERDICT_SHA"] = _expect_error(
            "VERDICT_PAYLOAD_SHA_MISMATCH",
            lambda: verify_verdict_and_report_parity(tmp_par, good_v),
        )
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_VERDICT.json"), formatted_json_text(good_v))
        atomic_write_lf_utf8(tmp_par.joinpath("STAGE1_REPORT.md"), render_stage1_report(good_v) + "tampered\n")
        results["T27_TAMPERED_REPORT_PARITY"] = _expect_error(
            "REPORT_PARITY_MISMATCH",
            lambda: verify_verdict_and_report_parity(tmp_par, good_v),
        )
        t26_failed = False
    finally:
        _remove_tmp_tree(tmp_par, ignore_os_errors=t26_failed)

    r5_sci = run_r5_scientific_controls()
    require(_count_r5_scientific_passed(r5_sci) == 4, "T28_SCI_R5_FAIL", "Scientific R5 controls failed")
    results["T28_SCIENTIFIC_CONTROLS_4OF4"] = "PASS_4OF4"

    return {
        "negative_tamper_controls_passed": len(results),
        "controls": results,
    }


# ==========================================================================
# Section 10: Fail-Closed CLI Entrypoint
# ==========================================================================

def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    valid_flags = {
        "--generate",
        "--check",
        "--test",
        "--standalone",
        "--static-lean",
    }
    for a in args:
        if a not in valid_flags:
            sys.stderr.write(f"Unknown argument: {a}\n")
            return 2

    do_generate = "--generate" in args
    do_check = "--check" in args
    do_test = "--test" in args
    if not (do_generate or do_check or do_test):
        do_check = True

    run_live = "--static-lean" not in args
    arm_dir = Path(__file__).parent

    try:
        verdict = build_stage1_verdict(arm_dir, run_live_lean=run_live)
        if do_generate:
            require(
                run_live and verdict["overall_pass"] is True,
                "GENERATE_REQUIRES_LIVE_PASS",
                "Refusing --generate without full live Lean verification pass",
            )
            atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_VERDICT.json"), formatted_json_text(verdict))
            atomic_write_lf_utf8(arm_dir.joinpath("STAGE1_REPORT.md"), render_stage1_report(verdict))

        if do_check:
            verify_verdict_and_report_parity(arm_dir, verdict)
            require(
                verdict["overall_pass"] is True,
                "CHECK_OVERALL_FAIL",
                "STAGE1_VERDICT overall_pass is False (live Lean verification required for PASS)",
            )

        tamper_summary: dict[str, Any] | None = None
        if do_test:
            tamper_summary = run_r5_negative_tamper_suite(arm_dir)

        out: dict[str, Any] = {
            "status": "PASS",
            "schema": SCHEMA_ID,
            "anchor_mode": verdict["anchor_mode"],
            "axiom_verification_mode": verdict["axiom_verification_mode"],
            "overall_pass": verdict["overall_pass"],
            "total_explicit_decls": verdict["lean_static_audit"]["total_explicit_decls"],
            "total_theorems": verdict["lean_static_audit"]["total_theorems"],
            "payload_sha256": verdict["payload_sha256"],
        }
        if tamper_summary is not None:
            out["negative_tamper_controls_passed"] = tamper_summary["negative_tamper_controls_passed"]
        sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
        return 0
    except VerificationError as exc:
        sys.stderr.write(f"VERIFICATION_FAILED {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
