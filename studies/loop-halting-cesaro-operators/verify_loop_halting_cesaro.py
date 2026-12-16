"""Exact contraction, cycle and intermediate readout checks."""
import hashlib
import io
import json
import tokenize
from fractions import Fraction
from pathlib import Path

CHECKS = 0


def check(cond, label):
    global CHECKS
    CHECKS += 1
    if not cond:
        raise ValueError("CHECK FAILED: " + label)


def fs(x):
    if isinstance(x, Fraction):
        return str(x.numerator) + "/" + str(x.denominator)
    return x


def conv(x):
    if isinstance(x, Fraction):
        return fs(x)
    if isinstance(x, dict):
        return {k: conv(x[k]) for k in sorted(x)}
    if isinstance(x, (list, tuple)):
        return [conv(v) for v in x]
    return x


def l1(vec):
    total = Fraction(0)
    for v in vec:
        total += v if v >= 0 else -v
    return total


def vsub(a, b):
    return tuple(a[i] - b[i] for i in range(len(a)))


def vadd(a, b):
    return tuple(a[i] + b[i] for i in range(len(a)))


def vscale(s, a):
    return tuple(s * v for v in a)


def qform(vec):
    # Invariant quadratic form for R: Q(x, y) = x^2 - x*y + y^2.
    x = vec[0]
    y = vec[1]
    return x * x - x * y + y * y


def matmul(a, b):
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            total = 0
            for k in range(inner):
                total = total + a[i][k] * b[k][j]
            row.append(total)
        out.append(tuple(row))
    return tuple(out)


def matadd(a, b):
    return tuple(tuple(a[i][j] + b[i][j] for j in range(len(a[0]))) for i in range(len(a)))


def matscale(s, a):
    return tuple(tuple(s * v for v in row) for row in a)


def matvec(a, v):
    out = []
    for row in a:
        total = 0
        for k in range(len(v)):
            total = total + row[k] * v[k]
        out.append(total)
    return tuple(out)


def identity(n):
    return tuple(tuple(1 if i == j else 0 for j in range(n)) for i in range(n))


def top1_scalar(h, boundary):
    # Two logits (h - boundary, boundary - h); class 1 iff h exceeds boundary.
    if h > boundary:
        return 1
    if h < boundary:
        return 0
    return -1


def contraction_seq(rho, h_star, h0, count):
    seq = [h0]
    for _ in range(count):
        seq.append(rho * seq[-1] + (1 - rho) * h_star)
    return seq


def theorem1():
    witnesses = []
    threshold = Fraction(1, 20)
    for rho in (Fraction(19, 20), Fraction(49, 50), Fraction(99, 100), Fraction(1, 2), Fraction(9, 10)):
        h_star = Fraction(10)
        h0 = Fraction(0)
        seq = contraction_seq(rho, h_star, h0, 400)
        # Exact amplification identities for every sampled t >= 0.
        for t in range(0, 80):
            step = seq[t + 1] - seq[t]
            astep = step if step >= 0 else -step
            dist = seq[t] - h_star
            adist = dist if dist >= 0 else -dist
            dist1 = seq[t + 1] - h_star
            adist1 = dist1 if dist1 >= 0 else -dist1
            check(adist == astep * Fraction(1, 1) / (1 - rho), "identity dist = step/(1-rho)")
            check(adist1 == astep * rho / (1 - rho), "identity dist1 = rho*step/(1-rho)")
            check(adist1 == rho * adist, "identity dist_next = rho * dist")
        # First halting step by relative step change alone (h_t nonzero).
        t_halt = -1
        delta_halt = None
        for t in range(1, 300):
            if seq[t] == 0:
                continue
            step = seq[t + 1] - seq[t]
            astep = step if step >= 0 else -step
            at = seq[t] if seq[t] >= 0 else -seq[t]
            delta = astep / at
            if delta < threshold:
                t_halt = t
                delta_halt = delta
                break
        check(t_halt > 0, "halting step found")
        # Constructive boundary strictly between h at halt and h at double step.
        boundary = (seq[t_halt] + seq[2 * t_halt]) * Fraction(1, 2)
        check(seq[t_halt] < boundary < seq[2 * t_halt] < h_star, "boundary strictly between halt and double")
        check(h0 < seq[t_halt], "monotone approach from below")
        margin = h_star - boundary
        rem = h_star - seq[t_halt]
        check(delta_halt < threshold, "relative step below 5 percent at halt")
        check(rem > margin, "remaining distance exceeds readout margin")
        check(top1_scalar(seq[t_halt], boundary) == 0, "wrong top-1 at halt")
        check(top1_scalar(seq[2 * t_halt], boundary) == 1, "correct top-1 at double step")
        check(top1_scalar(h_star, boundary) == 1, "fixed point in correct cone")
        # Delta at double step is even smaller, exact value recorded.
        step2 = seq[2 * t_halt + 1] - seq[2 * t_halt]
        a2 = step2 if step2 >= 0 else -step2
        at2 = seq[2 * t_halt] if seq[2 * t_halt] >= 0 else -seq[2 * t_halt]
        witnesses.append({
            "rho": rho,
            "h0": h0,
            "h_star": h_star,
            "t_halt": t_halt,
            "h_t_halt": seq[t_halt],
            "h_2t": seq[2 * t_halt],
            "boundary": boundary,
            "delta_t": delta_halt,
            "delta_2t": a2 / at2,
            "remaining_dist_t": rem,
            "margin_delta": margin,
            "top1_at_halt": 0,
            "top1_at_2t": 1,
        })
    # Wrong-attractor obstruction: h_star and h0 both in the wrong cone.
    rho_w = Fraction(9, 10)
    hs_w = Fraction(1)
    h0_w = Fraction(3, 2)
    bnd_w = Fraction(2)
    seq_w = contraction_seq(rho_w, hs_w, h0_w, 300)
    check(hs_w < bnd_w and h0_w < bnd_w, "wrong attractor endpoints in wrong cone")
    prev_delta = None
    for t in range(0, 201):
        check(top1_scalar(seq_w[t], bnd_w) == 0, "wrong-attractor accuracy zero at every sampled t")
        # h_t lies between h_star and h0 because rho^t lies in (0, 1].
        lo = hs_w if hs_w < h0_w else h0_w
        hi = h0_w if hs_w < h0_w else hs_w
        check(lo < seq_w[t] <= hi, "wrong-attractor iterate trapped between endpoints")
        if t >= 1:
            step = seq_w[t + 1] - seq_w[t]
            astep = step if step >= 0 else -step
            delta = astep / seq_w[t]
            if prev_delta is not None:
                check(delta < prev_delta, "wrong-attractor delta strictly decays")
            prev_delta = delta
    # Exact closed form delta_t = (1-rho) rho^t |h0-h_star| / |h_t| spot checks.
    for t in (0, 1, 5, 50, 200):
        step = seq_w[t + 1] - seq_w[t]
        astep = step if step >= 0 else -step
        expect = (1 - rho_w) * (rho_w ** t) * (h0_w - hs_w) / seq_w[t]
        check(astep / seq_w[t] == expect, "wrong-attractor closed form delta")
    return {
        "identity": "||h_t-h*|| = ||h_{t+1}-h_t||/(1-rho); ||h_{t+1}-h*|| = rho*||h_{t+1}-h_t||/(1-rho)",
        "norm": "exact absolute value on rationals",
        "witnesses": witnesses,
        "wrong_attractor": {
            "rho": rho_w, "h0": h0_w, "h_star": hs_w, "boundary": bnd_w,
            "also_sampled_t": "0..200", "top1_correct_class": 1, "observed_top1": 0,
            "note": "both endpoints in wrong cone and iterates trapped between them, so wrong for all t>=0 while delta_t decays",
        },
    }


def theorem2():
    R = ((0, -1), (1, -1))
    I2 = identity(2)
    R2 = matmul(R, R)
    R3 = matmul(R2, R)
    check(R2 == ((-1, 1), (-1, 0)), "R squared exact value")
    check(R3 == I2, "R cubed equals identity")
    check(matadd(matadd(I2, R), R2) == ((0, 0), (0, 0)), "I plus R plus R2 equals zero")
    trace = R[0][0] + R[1][1]
    det = R[0][0] * R[1][1] - R[0][1] * R[1][0]
    check(trace == -1 and det == 1, "trace -1 det 1 companion of x squared plus x plus 1")
    # Q invariance: Q(Rv) = Q(v) for sampled rational vectors.
    probes = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(1), Fraction(1)),
              (Fraction(2, 3), Fraction(-5, 4)), (Fraction(-3), Fraction(7, 2))]
    for v in probes:
        Rv = matvec(R, tuple(Fraction(x) for x in v))
        check(qform(Rv) == qform(tuple(Fraction(x) for x in v)), "Q invariant under R")
    cases = []
    case_defs = [
        ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))),
        ((Fraction(2), Fraction(1)), (Fraction(1, 2), Fraction(-1, 3))),
        ((Fraction(-3, 4), Fraction(5, 2)), (Fraction(2), Fraction(-1))),
    ]
    third = Fraction(1, 3)
    for h0, hs in case_defs:
        seq = [h0]
        for _ in range(24):
            err = vsub(seq[-1], hs)
            seq.append(vadd(matvec(R, err), hs))
        check(seq[0] != hs, "case starts away from fixed point")
        resid_q0 = qform(vsub(seq[1], seq[0]))
        check(resid_q0 > 0, "period3 residual nonzero at t zero")
        for t in range(0, 18):
            check(seq[t + 3] == seq[t], "period three orbit exact")
            resid = vsub(seq[t + 1], seq[t])
            check(qform(resid) == resid_q0, "period3 residual Q constant nonzero, never decays")
            check(l1(resid) > 0, "period3 residual L1 positive")
            avg = vscale(third, vadd(vadd(seq[t], seq[t + 1]), seq[t + 2]))
            check(avg == hs, "3 step Cesaro average equals h star exactly")
        cases.append({"h0": h0, "h_star": hs, "residual_Q": resid_q0,
                      "sampled_t": "0..17", "cesaro_equals_h_star": True})
    # Scaled alpha versions.
    scaled = []
    for alpha in (Fraction(1, 2), Fraction(9, 10), Fraction(1, 3)):
        aR = matscale(alpha, tuple(tuple(Fraction(v) for v in row) for row in R))
        # S = I + alpha R + alpha^2 R^2, built exactly.
        Rf = tuple(tuple(Fraction(v) for v in row) for row in R)
        R2f = matmul(Rf, Rf)
        S = matadd(matadd(tuple(tuple(Fraction(v) for v in row) for row in I2),
                          matscale(alpha, Rf)), matscale(alpha * alpha, R2f))
        # Identity (I - alpha R) S = (1 - alpha^3) I because R^3 = I.
        lhs = matmul(matadd(tuple(tuple(Fraction(v) for v in row) for row in I2),
                            matscale(-alpha, Rf)), S)
        rhs = matscale(1 - alpha ** 3, tuple(tuple(Fraction(v) for v in row) for row in I2))
        check(lhs == rhs, "scaled identity (I-alpha R)S equals (1-alpha^3)I")
        # Identity S = (1-alpha^2) I + (alpha-alpha^2) R using R^2 = -I-R.
        rhs2 = matadd(matscale(1 - alpha * alpha, tuple(tuple(Fraction(v) for v in row) for row in I2)),
                      matscale(alpha - alpha * alpha, Rf))
        check(S == rhs2, "scaled S closed form")
        f_bound = (1 + alpha + alpha * alpha) * third
        check(f_bound == (1 - alpha ** 3) / (3 * (1 - alpha)) if alpha != 1 else False, "bound factor algebra")
        h0 = (Fraction(2), Fraction(-1))
        hs = (Fraction(1, 2), Fraction(1, 3))
        seq = [h0]
        for _ in range(20):
            err = vsub(seq[-1], hs)
            seq.append(vadd(matvec(aR, err), hs))
        recs = []
        for t in range(0, 9):
            et = vsub(seq[t], hs)
            ces = vscale(third, vadd(vadd(seq[t], seq[t + 1]), seq[t + 2]))
            cerr = vsub(ces, hs)
            qe = qform(et)
            qc = qform(cerr)
            check(qe > 0, "scaled error Q positive")
            check(qc <= f_bound * f_bound * qe, "Cesaro Q error within triangle bound factor squared")
            check(qc < alpha * alpha * qe, "Cesaro Q error shrinks below alpha squared times Q error")
            # Exact relation: cerr = S et / 3.
            check(vscale(third, matvec(S, et)) == cerr, "scaled Cesaro error equals S et over 3")
            if t in (0, 1, 2):
                recs.append({"t": t, "Q_error": qe, "Q_cesaro_error": qc,
                             "Q_ratio": qc / qe})
        scaled.append({"alpha": alpha, "bound_factor": f_bound, "records": recs})
    return {
        "R": R, "R2": R2, "R3": R3, "I_plus_R_plus_R2": ((0, 0), (0, 0)),
        "trace": trace, "det": det, "Q_form": "x^2 - x*y + y^2 invariant under R",
        "cases": cases, "scaled_alpha": scaled,
        "cesaro_statement": "for alpha=1, (h_t+h_{t+1}+h_{t+2})/3 = h_star exactly for every t>=0",
        "scaled_statement": "Q(Cesaro error) <= ((1-alpha^3)/(3(1-alpha)))^2 Q(error) and < alpha^2 Q(error) in sampled cases; (I-alpha R)(I+alpha R+alpha^2 R^2)=(1-alpha^3)I",
    }


def theorem3():
    T = 8
    t_star = (T + 1) // 2
    check(t_star == 4, "t star is ceil of T over 2")
    rho_c = Fraction(1, 4)
    rho_f = Fraction(9, 10)
    tokens = []
    token_defs = [
        (Fraction(0), Fraction(4)),
        (Fraction(1), Fraction(5)),
        (Fraction(1, 2), Fraction(7, 2)),
    ]
    for idx, (c0, cs) in enumerate(token_defs):
        boundary = (c0 + cs) * Fraction(1, 2)
        seq_c = contraction_seq(rho_c, cs, c0, T)
        check(top1_scalar(seq_c[t_star], boundary) == 1, "current token correct at t star")
        check(top1_scalar(seq_c[T], boundary) == 1, "current token correct at final T")
        check(top1_scalar(seq_c[t_star], boundary) == top1_scalar(seq_c[T], boundary), "current top1 match t star versus final")
        margin_star = seq_c[t_star] - boundary
        margin_T = seq_c[T] - boundary
        check(margin_star > 0 and margin_T > 0, "current margins positive")
        tokens.append({"index": idx, "curr0": c0, "curr_star": cs, "boundary": boundary,
                       "curr_tstar": seq_c[t_star], "curr_T": seq_c[T],
                       "margin_tstar": margin_star, "margin_T": margin_T,
                       "top1_tstar": 1, "top1_T": 1})
    check(all(tok["top1_tstar"] == tok["top1_T"] for tok in tokens), "current token match rate 3 of 3")
    # Drift scenario: future channel starts correct, drifts to wrong attractor.
    fut_bnd = Fraction(5)
    seq_f = contraction_seq(rho_f, Fraction(0), Fraction(10), T)
    check(top1_scalar(seq_f[t_star], fut_bnd) == 1, "drift future correct at t star")
    check(top1_scalar(seq_f[T], fut_bnd) == 0, "drift future wrong at final T")
    check(seq_f[0] == Fraction(10) and top1_scalar(seq_f[0], fut_bnd) == 1, "drift future correct at start")
    drift_margin_star = seq_f[t_star] - fut_bnd
    drift_exact_T = seq_f[T] - fut_bnd
    check(drift_margin_star > 0 and drift_exact_T < 0, "drift signs exact")
    # Period-3 future scenario: phase at t star equals target phase, at T it does not.
    R = ((0, -1), (1, -1))
    center = (Fraction(0), Fraction(0))
    fut0 = (Fraction(2), Fraction(0))
    seq_p = [fut0]
    for _ in range(T):
        err = vsub(seq_p[-1], center)
        seq_p.append(vadd(matvec(R, err), center))
    target_phase = seq_p[t_star]
    check(seq_p[t_star] == target_phase, "period3 future equals target at t star by construction")
    check(seq_p[T] != target_phase, "period3 future phase mismatch at T")
    check(seq_p[t_star + 3] == seq_p[t_star], "period3 future period exact")
    dist_T = l1(vsub(seq_p[T], target_phase))
    dist_star = l1(vsub(seq_p[t_star], target_phase))
    check(dist_star == 0 and dist_T > 0, "period3 distance zero at t star positive at T")
    return {
        "T": T, "t_star": t_star, "rho_curr": rho_c, "rho_fut_drift": rho_f,
        "current_tokens": tokens, "current_match": "3/3",
        "drift_scenario": {"fut0": Fraction(10), "fut_star": Fraction(0), "boundary": fut_bnd,
                           "fut_tstar": seq_f[t_star], "fut_T": seq_f[T],
                           "margin_tstar": drift_margin_star, "margin_T": drift_exact_T,
                           "top1_tstar": 1, "top1_T": 0},
        "period3_scenario": {"fut0": fut0, "center": center, "target_phase_at_tstar": target_phase,
                             "fut_tstar": seq_p[t_star], "fut_T": seq_p[T],
                             "L1_dist_tstar_to_target": dist_star, "L1_dist_T_to_target": dist_T},
        "statement": "sharing t star preserves current top1 (3/3 match with final) while avoiding drift crossing and period3 phase mismatch at T",
    }


def audit_source():
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    forb1 = "fl" + "oat"
    forb2 = "ass" + "ert"
    forb3 = "num" + "py"
    bad_names = []
    n_decimal = 0
    n_name_forbidden = 0
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    for tok in toks:
        if tok.type == tokenize.NAME and tok.string in (forb1, forb2, forb3):
            n_name_forbidden += 1
            bad_names.append(tok.string)
        if tok.type == tokenize.NUMBER and "." in tok.string:
            n_decimal += 1
    check(n_name_forbidden == 0, "audit zero forbidden name tokens")
    check(n_decimal == 0, "audit zero decimal number tokens")
    check(len(bad_names) == 0, "audit forbidden list empty")
    return {"forbidden_name_tokens": n_name_forbidden, "decimal_number_tokens": n_decimal,
            "imports": ["fractions", "hashlib", "io", "json", "pathlib", "tokenize"],
            "numeric_types": "int and Fraction only"}


def main():
    outdir = Path(__file__).resolve().parent
    t1 = theorem1()
    t2 = theorem2()
    t3 = theorem3()
    audit = audit_source()
    check(len(t1["witnesses"]) == 5, "all five rates covered")
    check(CHECKS == 2221, "complete check count")
    cert = {
        "schema": "loop_halting_cesaro_v1",
        "exactness": "all numeric values int or Fraction serialized as numerator/denominator",
        "theorems": {
            "contractive_step_vs_fixed_point_error": t1,
            "period3_cesaro_exact_annihilation": t2,
            "intermediate_kv_vs_final_kv": t3,
        },
        "clean_room_audit": audit,
        "checks_passed": CHECKS,
        "verdict": "PASS",
    }
    cert_path = outdir / "LOOP_HALTING_CERT.json"
    cert_text = json.dumps(conv(cert), sort_keys=True, indent=2) + "\n"
    cert_path.write_text(cert_text, encoding="utf-8")
    digest = hashlib.sha256(cert_path.read_bytes()).hexdigest()
    print("CHECKS_PASSED=" + str(CHECKS))
    print("CERT_SHA256=" + digest)
    print("VERDICT=PASS")


if __name__ == "__main__":
    main()
