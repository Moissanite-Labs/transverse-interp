# Exact stability guards

An edit can preserve a span without preserving any particular vector in it. A coefficient can be zero while another answer's gradient raises its probability. `exact_stability` keeps the two tests separate in each case. It works on small operators; there are no hooks to install in a model and nothing runs at import time beyond defining the library.

Import the package from the checkout, or put the `exact_stability` directory alongside your code. Use integers and `fractions.Fraction` in ordinary Python sequences. Matrix operands are limited to 32 rows and columns. No array package, checkpoint or accelerator is needed.

```python
from fractions import Fraction as F
from exact_stability import (
    a_safe_advantages, check_invariance, looped_contraction_margin,
    projected_gram_nonpositive, right_project_edit,
)

p = ((1, 0), (0, 0))
edit = right_project_edit(((0, 3), (5, 2)), p)
check_invariance(edit, p)                 # invariant=True, pointwise=True
check_invariance(p, p)                    # invariant=True, pointwise=False

z = a_safe_advantages((0, F(3, 4), 1))   # (-7/12, 0, 5/12)
projected_gram_nonpositive(((-1, F(1, 4), F(3, 4)),), z)  # False

q = looped_contraction_margin(((F(3, 4),),), eta=1, alpha=1, epsilon=F(1, 4))
q.at_most(1)                              # True
q.contractive                             # False: equality is not contraction
```

| Question | What the guard certifies | Where it stops |
| --- | --- | --- |
| Which writes compose? | `right_project_edit` keeps the entire free-input block, including the output energy that a left mask would discard. `check_invariance` tests both span preservation and zero action on the span. `schur_forgone_gain(A,B,y)` prices freezing the protected coordinate at a given free displacement. | Composition needs the base maps to keep intermediates in the span. ReLU, SiLU and LayerNorm need not do so. |
| Which answers have a positive coefficient? | `a_safe_advantages` clips centred coefficients by their reward class. `partial_credit_positive_check` tests the sign of the partial tier **before** clipping. `projected_gram_nonpositive` takes the monitored wrong rows of the projected score Gram and checks their actual slopes. | Clipping can lose centering. A wrong slope can be positive despite clipping; a cone repair can be needed. Nonpositive slopes certify a finite step for affine softmax logits, not for arbitrary nonlinear features. |
| Does every perturbed step contract? | `looped_contraction_margin` represents the largest singular value of the matched nominal step plus the perturbation budget. `at_most` and `below` compare it exactly with rational targets. `jordan_destabilization_threshold` gives the reverse bridge to a unit root; `jordan_neutral_growth` gives the upper-entry first variation in the neutral limit. | A uniform trajectory error bound compares to the **matched damped** reference. `walsh_error_negation_check` separates nominal gauge commutation from raw error reversal; alternating opposite errors can still amplify through their products. |
| Does a risk-optimal shift preserve conditioning? | `risk_psd_phase_check` compares the optimum with a finite storage floor, with equality admitted only for an included tie. For true and stored SPD forms `C,B`, `inverse_distortion_envelope(C,B)` bounds the ratio of their inverse quadratic forms (stored over true). | Falling below the floor can mean a singular, still-semidefinite block. Clearing it does not restore radial precision. A shift comparable to a small eigenvalue materially changes its inverse even if the factorization succeeds. |
| Can a label disappear? | `tropical_label_radius` gives half the distance from a slope/intercept pair to the downward hull of its rivals. `fwht_sign_variance` gives the expected spatial variance of **squared** coordinates after independent signs and a normalized Walsh transform. | Label survival means winning somewhere on the real line, not winning at one fixed input. The box model moves slopes and intercepts independently. Walsh mixing flattens a spike but can introduce variance on an already flat vector. |

The contraction factor and inverse envelope need not be rational. For the former, `q.bounds(bits)` encloses the factor between two rationals. For the latter, `forward_squared` is the trace of `(C^-1 B - I)^2`, **not** the sum of its squared entries: even when `B` and `C` are symmetric, `C^-1 B` need not be. This value `f` and its reversed counterpart `r` specify the interval `[1/(1+sqrt(f)), 1+sqrt(r)]`. Use `contains(ratio)` for exact membership, or `bounds(bits)` for outward rational endpoints.

For example, `C = diag(1, 1/1000000)` has the exact factor `diag(1, 1/1000)`. Adding `I/1000` leaves the stored matrix positive definite, but along the weak axis its inverse quadratic form is now only `1/1001` of the original. Storing that factor exactly gives a ratio of one. This comparison depends on what the format can retain; it is not a guarantee for arbitrarily rounded factors.

Run the unit tests and the independent witness replay from the checkout root:

```sh
python3 -B -m unittest discover -s tests -p test_exact_stability.py
python3 -I -B verify_exact_stability.py
```
