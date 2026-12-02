# Arm 1 Study Protocol: Smooth & Gated Neural DAG Theory + Pure-`Init` Lean 4.36.0 Core

## 1. Scope & Research Objectives

This module formalizes and verifies the mathematical foundations of **Transverse Defect Tomography** across three pillars:

1. **Pure-`Init` Lean 4.36.0 Neural DAG Core (`lean/TransverseDAG/`):**
   - Zero external dependencies (`"packages": []` in `lake-manifest.json`, `0` Mathlib).
   - Every explicit declaration (`191/191` structures, inductives, defs, abbrevs, theorems) audited via live `#print axioms` inside an isolated temporary `lake build`: permitted axioms at most `propext` and `Quot.sound` (`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`/`Lean.ofReduceNat`/`Lean.trustCompiler`).
   - Four formal modules:
     - `TransverseDAG/FieldQ.lean`: constructive ordered characteristic-zero field, quotient rationals `QRat`, and `Fin n` inner-product algebra.
     - `TransverseDAG/DirectedDAGCumulant.lean`: parametric finite-`List` and recursive arbitrary-depth/width series-parallel DAG (`SPNeuralDAG`) cumulant $\kappa_2$ sign laws, clone-splitting invariance, and concrete acyclic `FiniteDAG` `(-1, 0, +1)` triple witness.
     - `TransverseDAG/BilinearCurl.lean`: arbitrary-dimension antisymmetric Jacobian curl `jacCurl`, zero-curl theorem for scalar-potential / tied blocks, exact algebraic directional derivative and curl identity for multiplicatively gated bilinear maps, collinearity necessity collapse, non-collinear hyperplane sufficiency, exact 2nd-difference cross-Hessian derivation, and rational 3D separating witness.
     - `TransverseDAG/GaugeObstructions.lean`: clone-splitting 0th/1st/2nd-order blindness, SwiGLU value-vs-down rescaling gauge invariance contrasted with nonlinear gate symmetry breaking, and projective/RMSNorm radial invariance plus Euler radial annihilation.

2. **Analytic Smooth $\beta$-Homotopy & Gated Commutator Verification (`Decimal(96)`):**
   - Working precision floor `>= 80` decimal digits (executed at `Decimal(96)`).
   - `Softplus_beta` homotopy of $\mathcal{E}_\delta[F_2]$ on the exact 8/8 `L2_w8` vs. `L3_4_4` twin, exact universal transfer function $\Phi_{\mathrm{SP}}(\eta)$, and direct multi-crossing finite-difference checks (`err <= 1e-26`).
   - Direct smooth activation (`Softplus_beta`, `SiLU_beta`, `GELU_beta`) 3rd-order Faà di Bruno separation ($D^3 f_{L2_{\mathrm{adv}}}(0) \equiv 0$ vs. $D^3 f_{L3}(0) \propto \beta^2$) and ridge-bending verification.
   - Multiplicatively gated `SwiGLU` and `GeGLU` parallel-vs-serial 0th/1st/2nd-order matched twins separated at 3rd order ($D^3$), Lie-bracket commutators $[J_{\mathrm{up}}, J_{\mathrm{gate}}]$, and untied vector Jacobian curl $D_{\mathrm{skew}}^{\mathrm{tan}}(x) = \frac{1}{2}(J(x) - J(x)^\top)$ surviving as $\beta \to 0$.

3. **Scientific Boundary Negative Controls (`R5_1..R5_6`) & Integrity Gates:**
   - `R5_1`: `L=1` linear collapse (`D2 = D3 = F2 = 0`).
   - `R5_2`: Smooth $\beta \to 0$ quadratic washout boundary at $\beta = 10^{-6}$.
   - `R5_3`: Tied scalar-potential gradient block exact zero curl.
   - `R5_4`: Exact clone-splitting gauge blindness at 0th, 1st, and 2nd order.
   - `R5_5`: SwiGLU value-vs-down gauge invariance vs. nonlinear gate symmetry break.
   - `R5_6`: RMSNorm radial-scaling gauge invariance & Euler radial annihilation $\|J(x)x\|_2 = 0$.

## 2. Verification Gates

| Gate ID | Acceptance Criterion |
| :--- | :--- |
| `G1_LEAN_PURE_INIT` | Isolated `/tmp` Lean 4.36.0 `lake build` (`RC=0`) + `VerifyAxioms.lean` (`RC=0`), `191/191` explicit declarations audited, `packages=[]`, `0` forbidden axioms or tokens. |
| `G2_DAG_CUMULANT_LAWS` | Machine-checked cumulant sign laws, clone-split invariance, and `(-1, 0, +1)` triple cross-checked in `Decimal(96)`. |
| `G3_SMOOTH_GATED_THEORY` | Smooth $\beta$-homotopy, direct 3rd-order smooth separation, and `SwiGLU`/`GeGLU` cross-Hessian commutator & curl FD errors `<= 1e-26`. |
| `G4_BOUNDARY_CONTROLS` | All 6 scientific negative/gauge controls (`R5_1..R5_6`) pass cleanly. |
| `G5_WORKSPACE_HYGIENE` | Zero bare asserts, zero `.lake`/`__pycache__`/ELF/CRLF/symlinks/host leaks, deterministic `verdict.json` & `REPORT.md` parity. |
