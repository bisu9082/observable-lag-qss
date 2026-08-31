"""
dichotomy_constants.py — the constants in the slowly-varying-linear-system estimate.

Section 4 proves the outer error bound

    ||y(t) - y*(C(t))||  <=  (K/mu) sup_s ||d/ds y*(C(s))||  +  K e^{-mu t} ||y(0)-y*(C(0))||

for the system ydot = A(C(t)) y + b(C(t)) with A uniformly Hurwitz.  The two constants
are properties of the matrix family, not fitted:

    mu = min over the evaluation range of the spectral abscissa |Re lambda_max(A)|
    K  = sup_{C, tau>=0}  ||e^{A(C) tau}|| e^{mu tau}      (transient-growth constant)

Both are computed here over two declared ranges: the nominal one (over which the
uniform bound must hold for the estimate to apply at all) and the one the q4h regimen
actually traverses.  Writes dichotomy_constants.json.
"""
import os
import sys
import json
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

TAU = np.logspace(-3, np.log10(4000.0), 600)


def constants(C_grid, bias_grid=(0.0,)):
    mu = np.inf
    K = 0.0
    for c in C_grid:
        for b in bias_grid:
            A, _ = q.A_b(c, b)
            ev = np.linalg.eigvals(A).real
            m = min(-e for e in ev if e < 0)
            mu = min(mu, m)
    for c in C_grid:                      # K must use the same mu
        for b in bias_grid:
            A, _ = q.A_b(c, b)
            K = max(K, max(np.linalg.norm(expm(A * t), 2) * np.exp(mu * t) for t in TAU))
    return float(mu), float(K)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ranges = {
        "nominal (C 1e-2..1e3 nM, bias -2.5..2.5)":
            (np.logspace(-2, 3, 30), np.linspace(-2.5, 2.5, 7)),
        "traversed (C 47.5..190.7 nM, reference bias)":
            (np.linspace(47.5, 190.7, 20), (0.0,)),
    }
    out = {}
    for name, (cg, bg) in ranges.items():
        mu, K = constants(cg, bg)
        out[name] = dict(mu=mu, inv_mu_min=1 / mu / 60, K=K,
                         K_over_mu_min=K / mu / 60)
        print("%-46s mu=%.4e  1/mu=%6.2f min  K=%5.2f  K/mu=%6.2f min"
              % (name, mu, 1 / mu / 60, K, K / mu / 60))
    json.dump(out, open(os.path.join(here, "dichotomy_constants.json"), "w"), indent=1)
