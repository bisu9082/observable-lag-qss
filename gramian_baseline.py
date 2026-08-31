"""
gramian_baseline.py — the honest baseline for a reduction criterion.

Comparing an observable timescale against the spectral abscissa is a comparison no
model-reduction specialist would defend: that eigenvalues are the wrong object for
input-output error is the founding argument of Gramian-based reduction.  This script
computes the balanced-truncation quantities for the linearised map from C to T, so the
manuscript can state what the honest reduced order is and what the static (order-zero)
reduction actually costs.

    realisation   xdot = A x + B u,  y = Cout x + D u
                  B    = A'y* + b'          (input to state)
                  Cout = dT/dy = -[S_G'/S_ref] e_1
                  D    = dT/dC|_y           (feedthrough; the paper's reduction is D)

Reported: Hankel singular values, the a priori balanced-truncation error bounds
2*sum_{k>r} sigma_k, and the actual H-infinity error of the static reduction
||G(jw) - G(0)||_inf, which is what the quasi-steady-state map commits.

Writes gramian_baseline.json.
"""
import os
import sys
import json
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, eigh, cholesky, svd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q
import negative_control as nc


def realisation(C, h=1e-6):
    A, _ = q.A_b(C)
    ys = q.y_star(C)
    dA, db = q.dA_db()
    B = (dA @ ys + db).reshape(-1, 1)
    Cout = np.zeros((1, 4))
    Cout[0, 0] = -q.dS_G(ys[0]) / q.S_ref(C)
    dSref = (q.S_ref(C * (1 + h)) - q.S_ref(C * (1 - h))) / (2 * C * h)
    D = q.S_G(ys[0]) * dSref / q.S_ref(C) ** 2
    return A, B, Cout, float(D)


def hankel(A, B, Cout):
    P = solve_continuous_lyapunov(A, -B @ B.T)          # controllability Gramian
    Q = solve_continuous_lyapunov(A.T, -Cout.T @ Cout)  # observability Gramian
    # sigma_k = sqrt(eig(PQ)), computed via a Cholesky factor for conditioning
    Lc = cholesky(P + 1e-30 * np.eye(4), lower=True)
    M = Lc.T @ Q @ Lc
    ev = np.clip(eigh(M, eigvals_only=True), 0.0, None)
    return np.sqrt(np.sort(ev)[::-1])


def hinf_static(A, B, Cout, D, n=4000):
    """||G(jw) - G(0)||_inf : the error the static (order-zero) reduction commits."""
    w = np.logspace(-8, 2, n)
    G0 = float((Cout @ np.linalg.solve(-A, B)).item() + D)
    vals = []
    for wi in w:
        Gi = complex((Cout @ np.linalg.solve(1j * wi * np.eye(4) - A, B)).item() + D)
        vals.append(abs(Gi - G0))
    return float(max(vals)), G0


def realisation6(C, k_down, k_up, h=1e-6):
    """Same construction for the six-state variant, so the frozen mode is present."""
    A, _ = nc.A_b6(C, k_down, k_up)
    ys = nc.y_star6(C, k_down, k_up)
    dys = (nc.y_star6(C * (1 + h), k_down, k_up)
           - nc.y_star6(C * (1 - h), k_down, k_up)) / (2 * C * h)
    B = (-A @ dys).reshape(-1, 1)
    Cout = np.zeros((1, 5))
    Cout[0, 0] = -q.dS_G(ys[0]) / q.S_ref(C)
    dSref = (q.S_ref(C * (1 + h)) - q.S_ref(C * (1 - h))) / (2 * C * h)
    D = q.S_G(ys[0]) * dSref / q.S_ref(C) ** 2
    return A, B, Cout, float(D)


def hankel_n(A, B, Cout, n):
    P = solve_continuous_lyapunov(A, -B @ B.T)
    Q = solve_continuous_lyapunov(A.T, -Cout.T @ Cout)
    Lc = cholesky(P + 1e-30 * np.eye(n), lower=True)
    ev = np.clip(eigh(Lc.T @ Q @ Lc, eigvals_only=True), 0.0, None)
    return np.sqrt(np.sort(ev)[::-1])


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for C in (47.5, 143.0, 190.7):
        A, B, Cout, D = realisation(C)
        s = hankel(A, B, Cout)
        hinf, G0 = hinf_static(A, B, Cout, D)
        bounds = {f"order {r}": float(2 * s[r:].sum()) for r in range(4)}
        out[f"C={C}"] = dict(hsv=s.tolist(), G0=G0, D=D,
                             hinf_static=hinf, bt_bounds=bounds)
        print("C = %6.1f nM   G(0) = %.4e   D/G(0) = %+.2f" % (C, G0, D / G0))
        print("   Hankel singular values:", "  ".join("%.3e" % x for x in s))
        print("   ||G(jw)-G(0)||_inf = %.4e   (static reduction, what the paper does)"
              % hinf)
        for r in (1, 2, 3):
            print("   balanced truncation to order %d: a priori bound %.4e  (%.0fx "
                  "tighter than static)" % (r, bounds[f"order {r}"],
                                            hinf / bounds[f"order {r}"]))
    # the frozen mode lives in the six-state variant, not in the nominal module
    kd, ku = 1 / (9 * 3600.0), 1 / (28 * 3600.0)
    A6, B6, C6, D6 = realisation6(143.0, kd, ku)
    s6 = hankel_n(A6, B6, C6, 5)
    tau6 = sorted((-1 / e / 60 for e in np.linalg.eigvals(A6).real if e < 0),
                  reverse=True)
    out["six-state, C=143"] = dict(hsv=s6.tolist(), taus_min=tau6)
    print("\nsix-state variant (the one with the frozen pool), C = 143 nM")
    print("   relaxation times (min):", "  ".join("%.3g" % t for t in tau6))
    print("   Hankel singular values:", "  ".join("%.3e" % x for x in s6))
    print("   sigma_min/sigma_max = %.2e" % (s6[-1] / s6[0]))
    json.dump(out, open(os.path.join(here, "gramian_baseline.json"), "w"), indent=1)
