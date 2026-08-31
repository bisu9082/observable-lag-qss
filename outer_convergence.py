"""
outer_convergence.py — convergence order of the first-order outer estimate.

An earlier version of this study compared max|T-g| with max|L Cdot| and reported the
ratio of the two peaks.  That statistic is blind to the leading correction: under
sinusoidal forcing the second-order term is in quadrature with the first, so it
contributes nothing at the peak and the ratio flatters the approximation.

Here the residual of the approximation itself is measured,

    e(eps) = max_t | (T - g) + L(C) Cdot |      (sup norm over one cycle)

normalised by max_t |T-g|, and its convergence order in eps is fitted.  The peak-ratio
statistic is reported alongside so the difference is visible.

Writes outer_convergence.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0
MU = 1.0321e-3                    # uniform bound over the nominal ranges, 1/s
C0, AMP = 30.0, np.log(8.0)       # log-sinusoidal forcing, as in Section 4.1


def L_of(C):
    A, _ = q.A_b(C)
    return q.dS_G(q.y_star(C)[0]) * np.linalg.solve(A, q.dy_star(C))[0] / q.S_ref(C)


def one(P, n=6000):
    Cs = lambda t: C0 * np.exp(AMP * np.sin(2 * np.pi * t / P))
    Cd = lambda t: Cs(t) * AMP * (2 * np.pi / P) * np.cos(2 * np.pi * t / P)
    te = np.linspace(2 * P, 3 * P, n)
    tt, C, T, _ = q.integrate(Cs, (0, 3 * P), te)
    g = np.array([q.g_map(c) for c in C])
    pred = np.array([-L_of(c) * Cd(t) for c, t in zip(C, tt)])
    resid = (T - g)
    return dict(eps=(1.0 / MU) / P,
                peak_obs=float(np.abs(resid).max()),
                peak_pred=float(np.abs(pred).max()),
                peak_ratio=float(np.abs(resid).max() / np.abs(pred).max()),
                sup_residual=float(np.abs(resid - pred).max()),
                rel_residual=float(np.abs(resid - pred).max() / np.abs(resid).max()))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    Ps = np.array([0.25, 0.5, 1, 2, 4, 8, 24, 48]) * H
    rows = [one(P) for P in Ps]
    print("   eps    peak ratio   |peak-1|    sup|resid-pred|/max|resid|")
    for r in rows:
        print("%7.4f  %9.4f  %9.4f    %14.4f"
              % (r["eps"], r["peak_ratio"], abs(r["peak_ratio"] - 1), r["rel_residual"]))

    e = np.array([r["eps"] for r in rows])
    pk = np.abs(np.array([r["peak_ratio"] for r in rows]) - 1)
    rr = np.array([r["rel_residual"] for r in rows])
    m = e < 0.5                                    # fit where the expansion applies
    op = np.polyfit(np.log(e[m]), np.log(pk[m]), 1)[0]
    orr = np.polyfit(np.log(e[m]), np.log(rr[m]), 1)[0]
    print("\nfitted order:  peak-ratio statistic  eps^%.2f" % op)
    print("               true relative residual eps^%.2f" % orr)
    print("understatement factor at the smallest eps: %.0fx" % (rr[-1] / pk[-1]))
    json.dump(dict(rows=rows, order_peak=op, order_residual=orr),
              open(os.path.join(here, "outer_convergence.json"), "w"), indent=1)
