"""
layer_bound_check.py — why the a priori layer bound was withdrawn.

Section 4.3 attempted  |dT(tau)| <= K |dT(0)| e^{-mu(C+) tau}  with K the
transient-growth constant of exp(A(C+)tau).  The step from a bound on the matrix
exponential to a bound on a scalar output normalised by dT(0) is invalid, because
dT(0) is the near-cancelled quantity.  This script quantifies the failure:

  K available = sup_tau ||e^{A tau}||_2 e^{mu tau}      (what the matrix supplies)
  K required  = sup_tau |dT(tau)| e^{mu tau} / |dT(0)|  (what the bound would need)

Writes layer_bound_check.json.
"""
import os
import sys
import json
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0


def check(tau_bias, t_dose=24 * H):
    Cf = q.bolus_profile()
    Cm, Cp = Cf(t_dose - 1e-6), Cf(t_dose + 1e-6)
    A, _ = q.A_b(Cp, tau_bias)
    dy0 = q.y_star(Cm, tau_bias) - q.y_star(Cp, tau_bias)
    s = q.dS_G(q.y_star(Cp, tau_bias)[0]) / q.S_ref(Cp)
    mu = min(-e for e in np.linalg.eigvals(A).real if e < 0)
    # tau = 0 must be in the grid: the normalising quantity is |dT(0)|, and the
    # 0.05 s mode has already removed a quarter of it by tau = 1e-3 s, so starting
    # the grid at 1e-3 understates the denominator and inflates K_required.
    tau = np.concatenate([[0.0], np.logspace(-6, np.log10(3000.0), 4000)])
    k_avail = max(np.linalg.norm(expm(A * x), 2) * np.exp(mu * x) for x in tau)
    dT = np.array([abs(-s * (expm(A * x) @ dy0)[0]) for x in tau])
    k_req = float(np.max(dT * np.exp(mu * tau)) / dT[0])
    return dict(tau_bias=tau_bias, mu=float(mu), k_available=float(k_avail),
                k_required=k_req, shortfall=k_req / float(k_avail))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = [check(b) for b in (-2.5, -1.0, 0.0, 1.0, 2.5)]
    print("bias   K available   K required   required/available")
    for r in out:
        print("%5.1f %13.2f %12.2f %18.2f"
              % (r["tau_bias"], r["k_available"], r["k_required"], r["shortfall"]))
    worst = max(out, key=lambda r: r["shortfall"])
    print("worst shortfall %.1f-fold at bias %+.1f" % (worst["shortfall"], worst["tau_bias"]))
    json.dump(out, open(os.path.join(here, "layer_bound_check.json"), "w"), indent=1)
