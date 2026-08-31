"""
moment_identity.py — tau_obs is the first moment of the linearised input-output map.

Section 4.2 states that

    tau_obs(C) = L(C)/g'(C) = -G'(0)/G(0),

where G is the transfer function of the linearisation about (C, y*(C)),

    xdot = A x + B u,  y = grad_h . x + D u,
    B    = A' y* + b' = -A dy*/dC,
    grad_h = -[S_G'(y_1*)/S_ref] e_1,
    D    = dT/dC|_y   (feedthrough),

so that G(0) = D - grad_h A^-1 B and -G'(0) = grad_h A^-2 B.  The identity is not new;
it is moment matching, and the point of stating it is attribution rather than
discovery.  This script is what checks it, at every operating point quoted in the text,
so that the claim is deposited rather than asserted.

Writes moment_identity.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

POINTS = (1.0, 10.0, 47.5, 72.3, 143.0, 190.7, 500.0)


def realisation(C, h=1e-6):
    A, _ = q.A_b(C)
    ys = q.y_star(C)
    B = -(A @ q.dy_star(C))
    grad = np.zeros(4)
    grad[0] = -q.dS_G(ys[0]) / q.S_ref(C)
    dSref = (q.S_ref(C * (1 + h)) - q.S_ref(C * (1 - h))) / (2 * C * h)
    D = q.S_G(ys[0]) * dSref / q.S_ref(C) ** 2
    return A, B, grad, float(D)


def moments(C):
    A, B, grad, D = realisation(C)
    G0 = float(D - grad @ np.linalg.solve(A, B))
    m1 = float(grad @ np.linalg.solve(A, np.linalg.solve(A, B)))   # = -G'(0)
    return G0, m1, D


def closed_form(C, h=1e-6):
    """L(C)/g'(C), the expression actually used in the manuscript."""
    A, _ = q.A_b(C)
    L = q.dS_G(q.y_star(C)[0]) * np.linalg.solve(A, q.dy_star(C))[0] / q.S_ref(C)
    gp = (q.g_map(C * (1 + h)) - q.g_map(C * (1 - h))) / (2 * C * h)
    return float(L / gp), float(L), float(gp)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    print("%9s %14s %14s %16s %16s %10s"
          % ("C (nM)", "G(0)", "-G'(0)", "-G'(0)/G(0) min", "L/g' (min)", "rel. diff"))
    for C in POINTS:
        G0, m1, D = moments(C)
        a = m1 / G0 / 60.0
        b, L, gp = closed_form(C)
        b /= 60.0
        rel = abs(a - b) / abs(a)
        rows.append(dict(C=C, G0=G0, minus_Gprime0=m1, D=D, D_over_G0=D / G0,
                         tau_from_moments_min=a, tau_from_closed_form_min=b,
                         L=L, gprime=gp, rel_difference=rel,
                         m1_over_strictly_proper_min=m1 / (G0 - D) / 60.0))
        print("%9.1f %14.6e %14.6e %16.6f %16.6f %10.1e"
              % (C, G0, m1, a, b, rel))
    worst = max(r["rel_difference"] for r in rows)
    print("\nlargest relative difference over the seven operating points: %.1e"
          % worst)
    print("the residual is the central difference in g'; halving the step reduces it")
    r143 = [r for r in rows if r["C"] == 143.0][0]
    print("at C = 143 nM: D/G(0) = %+.4f, m1/(G(0)-D) = %+.3f min, m1/G(0) = %+.6f min"
          % (r143["D_over_G0"], r143["m1_over_strictly_proper_min"],
             r143["tau_from_moments_min"]))
    json.dump(dict(points=rows, worst_relative_difference=float(worst)),
              open(os.path.join(here, "moment_identity.json"), "w"), indent=1)
