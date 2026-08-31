"""
layer_proof_check.py — the three approximations inside the boundary-layer proposition.

The layer statement delta_y(tau) = exp(A(C^+) tau) delta_y(0), delta_y(0) = y*(C^-) -
y*(C^+), is not exact.  Writing the exact solution from t_b with the transition matrix,

    delta_y(tau) = Phi(t_b+tau, t_b) [ Delta + delta_y^- ]
                   - int_{t_b}^{t_b+tau} Phi(t_b+tau, s) ydot*(s) ds ,

    Delta = y*(C^-) - y*(C^+),   delta_y^- = y(t_b^-) - y*(C^-),

three things are dropped: (E1) the pre-dose off-manifold offset delta_y^-, which the
proposition sets to zero; (E2) the forcing accumulated during the layer; and (E3) the
replacement of Phi by the frozen-coefficient exponential exp(A(C^+) tau).

This script measures all three against the trajectory, and then measures the total
error of the proposition directly, in the state norm and in the observable.  Nothing
here is asserted: each term is computed.

Writes layer_proof_check.json.
"""
import os
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0
TB = 24 * H                       # a steady-state dose instant
LAYER = 900.0                     # 15 min: comfortably longer than the layer
MU = 5.0273e-3                    # dichotomy rate, from dichotomy_check.py
K = 8.012                         # dichotomy constant, from dichotomy_check.py


def main():
    Cf = q.bolus_profile()
    Cm, Cp = Cf(TB - 1e-6), Cf(TB + 1e-6)
    ysm, ysp = q.y_star(Cm), q.y_star(Cp)
    Delta = ysm - ysp
    Ap, _ = q.A_b(Cp)
    s_read = -q.dS_G(ysp[0]) / q.S_ref(Cp)

    # --- true trajectory through the dose -----------------------------------------
    te = np.concatenate([np.linspace(0.0, TB, 40001),
                         TB + np.logspace(-3, np.log10(LAYER), 1200)])
    te = np.unique(te)
    sol = solve_ivp(lambda t, y: (lambda Ab: Ab[0] @ y + Ab[1])(q.A_b(Cf(t))),
                    (0.0, TB + LAYER), q.y_star(Cf(0.0)), method="Radau",
                    rtol=1e-11, atol=1e-14, t_eval=te)
    if not sol.success:
        raise RuntimeError(sol.message)
    i_b = int(np.searchsorted(te, TB))
    y_pre = sol.y[:, i_b - 1]
    dy_minus = y_pre - ysm                                   # (E1)

    tau = te[te >= TB] - TB
    y_true = sol.y[:, te >= TB]
    dy_true = y_true - ysp[:, None]

    # --- the proposition ------------------------------------------------------------
    dy_prop = np.array([expm(Ap * t) @ Delta for t in tau]).T

    # --- (E2) forcing accumulated during the layer ----------------------------------
    kel = np.log(2) / (2 * H)
    sup_ydot = max(np.linalg.norm(q.dy_star(Cf(TB + t)) * (-kel * Cf(TB + t)))
                   for t in np.linspace(0, LAYER, 400))
    forcing_bound = K / MU * sup_ydot * (1 - np.exp(-MU * LAYER))

    # --- (E3) frozen-coefficient replacement ----------------------------------------
    I = np.eye(4)

    def rhs(t, Y):
        A, _ = q.A_b(Cf(t))
        return (A @ Y.reshape(4, 4)).ravel()
    tg = np.linspace(TB, TB + LAYER, 600)
    sp = solve_ivp(rhs, (TB, TB + LAYER), I.ravel(), method="Radau",
                   rtol=1e-11, atol=1e-14, t_eval=tg)
    dPhi = [np.linalg.norm(sp.y[:, k].reshape(4, 4) - expm(Ap * (tg[k] - TB)), 2)
            for k in range(len(tg))]
    frozen_dev = float(max(dPhi))

    # --- totals ----------------------------------------------------------------------
    nD = float(np.linalg.norm(Delta))
    state_err = float(np.max(np.linalg.norm(dy_true - dy_prop, axis=0)))
    state_ref = float(np.max(np.linalg.norm(dy_prop, axis=0)))
    dT_true = s_read * dy_true[0]
    dT_prop = s_read * dy_prop[0]
    obs_err = float(np.max(np.abs(dT_true - dT_prop)))
    obs_ref = float(np.max(np.abs(dT_prop)))
    I_true = float(np.trapezoid(np.abs(dT_true), tau))
    I_prop = float(np.trapezoid(np.abs(dT_prop), tau))

    out = dict(
        C_minus=float(Cm), C_plus=float(Cp), norm_Delta=nD,
        E1_pre_dose_offset=float(np.linalg.norm(dy_minus)),
        E1_relative=float(np.linalg.norm(dy_minus) / nD),
        E2_forcing_bound=float(forcing_bound),
        E2_relative=float(forcing_bound / nD),
        E3_frozen_deviation=frozen_dev,
        state_error=state_err, state_reference=state_ref,
        state_relative=state_err / state_ref,
        obs_error=obs_err, obs_reference=obs_ref,
        obs_relative=obs_err / obs_ref,
        I_layer_true=I_true, I_layer_proposition=I_prop,
        I_layer_relative=abs(I_prop - I_true) / I_true)

    print("dose at t = %.0f h:  C %.2f -> %.2f nM,  ||Delta|| = %.4e"
          % (TB / H, Cm, Cp, nD))
    print()
    print("dropped terms, each relative to ||Delta||")
    print("  (E1) pre-dose off-manifold offset  %.4e   %6.2f%%"
          % (out["E1_pre_dose_offset"], 100 * out["E1_relative"]))
    print("  (E2) forcing bound over %4.0f s     %.4e   %6.2f%%"
          % (LAYER, out["E2_forcing_bound"], 100 * out["E2_relative"]))
    print("  (E3) sup ||Phi - exp(A(C+) tau)||  %.4e   (dimensionless operator norm)"
          % frozen_dev)
    print()
    print("total error of the proposition over the layer")
    print("  state norm:   %.4e against %.4e   -> %.2f%%"
          % (state_err, state_ref, 100 * out["state_relative"]))
    print("  observable:   %.4e against %.4e   -> %.2f%%"
          % (obs_err, obs_ref, 100 * out["obs_relative"]))
    print("  I_layer:      %.6f against %.6f      -> %.2f%%"
          % (I_prop, I_true, 100 * out["I_layer_relative"]))

    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, "layer_proof_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
