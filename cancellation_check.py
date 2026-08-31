"""
cancellation_check.py — what actually produces the boundary-layer excursion?

An earlier draft attributed the excursion in delta_T(tau) to non-normal transient
growth, citing the hydrodynamic-stability literature.  That attribution is wrong, and
this script is what shows it.  delta_T is a SCALAR output, a signed sum of exponentials

    delta_T(tau) = sum_k c_k exp(lambda_k tau),   c_k = w_k(nabla h . v_k)(u_k . delta_y(0)),

and a small value at tau = 0 followed by a large excursion is a statement about
cancellation among the c_k, not about the conditioning of the eigenvector basis.  A
NORMAL matrix carrying the same eigenvalues and the same c_k produces the identical
delta_T(tau); the script constructs one and checks it.

It also measures what the excursion actually is: a sign reversal completed in under a
second, driven by one sub-second mode, and it quantifies how little that mode matters
to the quantity the criterion uses (I_layer).

Writes cancellation_check.json.
"""
import os
import sys
import json
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

CM, CP = 47.66, 190.66          # trough and peak of the steady-state q4h cycle


def modal_decomposition(Cm=CM, Cp=CP):
    """delta_T(tau) = sum_k c_k exp(lam_k tau); returns (lam, c, s) with s the readout
    slope -S_G'/S_ref, so that delta_T(0) = sum c_k."""
    A, _ = q.A_b(Cp)
    d0 = q.y_star(Cm) - q.y_star(Cp)
    s = -q.dS_G(q.y_star(Cp)[0]) / q.S_ref(Cp)
    lam, V = np.linalg.eig(A)
    a = np.linalg.solve(V, d0)                 # modal amplitudes of delta_y(0)
    c = s * V[0, :] * a                        # contribution of each mode to delta_T
    if np.max(np.abs(c.imag)) > 1e-12 * np.max(np.abs(c.real)):
        raise RuntimeError("complex modal contributions at this operating point")
    return lam.real, c.real, float(s), d0


def dT_modal(tau, lam, c):
    return (c[None, :] * np.exp(np.outer(tau, lam))).sum(axis=1)


def dT_direct(tau, Cm=CM, Cp=CP):
    A, _ = q.A_b(Cp)
    d0 = q.y_star(Cm) - q.y_star(Cp)
    s = -q.dS_G(q.y_star(Cp)[0]) / q.S_ref(Cp)
    return np.array([s * (expm(A * t) @ d0)[0] for t in tau])


def normal_surrogate(lam, c):
    """A NORMAL system with the same eigenvalues and the same modal contributions.

    Take A_n = diag(lam) (symmetric, hence normal), state x(0) = c/s and readout
    nabla h_n = s * (1,1,1,1).  Then delta_T_n(tau) = sum_k c_k exp(lam_k tau), which is
    delta_T(tau) identically.  Non-normality is therefore not the mechanism: the
    excursion survives the removal of every non-normal feature of A.
    """
    An = np.diag(lam)
    x0 = c.copy()
    return An, x0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    lam, c, s, d0 = modal_decomposition()
    order = np.argsort(-lam)                   # slowest first
    tau_k = -1.0 / lam

    tau = np.concatenate([np.linspace(0.0, 1.0, 20001),
                          np.linspace(1.0, 3600.0, 200001)[1:]])
    dT = dT_modal(tau, lam, c)
    dTd = dT_direct(np.array([0.0, 0.01, 0.5, 1.0, 30.0, 300.0]))

    i_pk = int(np.argmax(np.abs(dT)))
    # first sign change after tau = 0
    sgn = np.sign(dT)
    idx = np.where(sgn[1:] != sgn[0])[0]
    t_flip = float(tau[idx[0] + 1]) if len(idx) else float("nan")

    # normal surrogate: identical output, by construction and by check
    An, x0 = normal_surrogate(lam, c)
    dT_n = np.array([(np.exp(np.diag(An) * t) * x0).sum() for t in tau[::200]])
    max_dev = float(np.max(np.abs(dT_n - dT[::200])))

    # how much does the sub-second content matter to I_layer?
    fast = tau_k < 1.0                          # modes with relaxation time under 1 s
    I_all = float(np.trapz(np.abs(dT), tau))
    I_slow = float(np.trapz(np.abs(dT_modal(tau, lam[~fast], c[~fast])), tau))

    print("modal decomposition of delta_T at the steady-state dose "
          f"(C: {CM} -> {CP} nM), slowest first")
    print("%-14s %14s %14s" % ("relax time", "c_k (x1e-3)", "share of |c|"))
    for k in order:
        t = tau_k[k]
        lab = f"{t:.4g} s" if t < 60 else f"{t/60:.3g} min"
        print("%-14s %14.4f %13.1f%%"
              % (lab, c[k] * 1e3, 100 * abs(c[k]) / np.abs(c).sum()))
    print("sum of contributions (= delta_T(0)) = %+.4e   largest single mode %.4e"
          % (c.sum(), np.abs(c).max()))
    print("cancellation factor: largest |c_k| / |sum c_k| = %.1f"
          % (np.abs(c).max() / abs(c.sum())))
    print()
    print("delta_T(0)   = %+.4e" % dT[0])
    print("first sign change at tau = %.4f s" % t_flip)
    print("peak |delta_T| = %.4e at tau = %.4f s  (sign %+d)"
          % (abs(dT[i_pk]), tau[i_pk], np.sign(dT[i_pk])))
    print("=> the 'growth' is a sign reversal completed in under a second, not a "
          "sustained amplification")
    print()
    print("normal surrogate with the same eigenvalues and the same c_k:")
    print("   max |delta_T_normal - delta_T| = %.3e  (identically zero up to round-off)"
          % max_dev)
    print("=> the excursion does not require non-normality of A")
    print()
    print("I_layer with all modes      = %.6f" % I_all)
    print("I_layer without sub-second modes = %.6f   (difference %.3f%%)"
          % (I_slow, 100 * abs(I_slow - I_all) / I_all))
    print()
    print("direct check against expm at tau = 0, 0.01, 0.5, 1, 30, 300 s:")
    print("   ", "  ".join("%+.4e" % v for v in dTd))

    json.dump(dict(C_minus=CM, C_plus=CP, readout_slope=s,
                   delta_y0=d0.tolist(),
                   relax_times_s=[float(tau_k[k]) for k in order],
                   modal_contributions=[float(c[k]) for k in order],
                   dT0=float(dT[0]), t_sign_change_s=t_flip,
                   peak_abs=float(abs(dT[i_pk])), peak_tau_s=float(tau[i_pk]),
                   peak_sign=int(np.sign(dT[i_pk])),
                   cancellation_factor=float(np.abs(c).max() / abs(c.sum())),
                   normal_surrogate_max_deviation=max_dev,
                   I_layer_all=I_all, I_layer_slow_only=I_slow,
                   I_layer_rel_change=float(abs(I_slow - I_all) / I_all)),
              open(os.path.join(here, "cancellation_check.json"), "w"), indent=1)
