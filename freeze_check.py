"""
freeze_check.py — does the slow pool track its quasi-steady value, or is it frozen?

The down-regulated variant has a mode of several hundred minutes, which the eigenvalue
criterion reads as a reason to reject the reduction.  The reduction nevertheless stays
accurate.  This script separates the two explanations: the slow variable is invisible
to the readout, or the slow variable never moves.  It measures how much of the
excursion that quasi-steady state demands the variable actually completes.

Writes freeze.npz (used by fig_04) and freeze_check.json.
"""
import os
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q
import negative_control as nc

H = 3600.0
K_DOWN = 1 / (9 * H)          # diversion into the slowly recovering pool
K_UP = 1 / (28 * H)           # recovery out of it


def run(k_down=K_DOWN, k_up=K_UP, hours=72.0, npts=20001):
    Cf = q.bolus_profile()
    te = np.linspace(0, hours * H, npts)
    s = solve_ivp(lambda t, y: (lambda Ab: Ab[0] @ y + Ab[1])(nc.A_b6(Cf(t), k_down, k_up)),
                  (0, hours * H), nc.y_star6(Cf(0.0), k_down, k_up),
                  method="Radau", rtol=1e-10, atol=1e-13, t_eval=te)
    if not s.success:
        raise RuntimeError(s.message)
    C = np.array([Cf(t) for t in te])
    grid = np.logspace(np.log10(C[C > 0].min() * 0.9), np.log10(C.max() * 1.1), 200)
    qss = np.interp(C, grid, np.array([nc.y_star6(c, k_down, k_up)[4] for c in grid]))
    return te, C, s.y[4], qss


def tracking(k_down, k_up):
    t, C, fD, fDs = run(k_down, k_up)
    m = (t >= 24 * H) & (t <= 28 * H)
    return float(np.ptp(fD[m]) / np.ptp(fDs[m]))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    t, C, fD, fDs = run()
    np.savez(os.path.join(here, "freeze.npz"), t=t, C=C, fD=fD, fDs=fDs)

    out = dict(parameters=dict(k_down_recovery_h=9.0, k_up_recovery_h=28.0))
    print("reference variant: 1/k_down = 9 h, 1/k_up = 28 h")
    for name, mask in (("one cycle (24-28 h)", (t >= 24 * H) & (t <= 28 * H)),
                       ("steady state (>12 h)", t > 12 * H)):
        act, req = float(np.ptp(fD[mask])), float(np.ptp(fDs[mask]))
        out[name] = dict(actual=act, required=req, tracking=act / req)
        print("%-22s actual %.3e | quasi-steady %.3e | tracking %.1f%%"
              % (name, act, req, 100 * act / req))

    # The reference variant above is deliberately extreme: it is the clearest display
    # of freezing, but 1/k_up = 28 h is one of the cases excluded from the ten-case
    # comparison because its layer never closes.  Freezing is not confined to it, and
    # the sweep below is what shows how the effect turns on across the scored cases.
    sweep = {}
    print("\ntracking over one cycle, across the down-regulation sweep "
          "(1/k_down = 9 h throughout)")
    print("%12s %12s %10s" % ("1/k_up (h)", "tracking", "scored?"))
    for h in (0.5, 1, 2, 3, 5, 9, 15, 28, 50, 100, 300):
        tr = tracking(K_DOWN, 1 / (h * H))
        scored = h <= 5
        sweep[str(h)] = dict(tracking=tr, scored_in_ten_case_set=scored)
        print("%12g %11.1f%% %10s" % (h, 100 * tr, "yes" if scored else "no"))
    out["sweep"] = sweep
    json.dump(out, open(os.path.join(here, "freeze_check.json"), "w"), indent=1)
