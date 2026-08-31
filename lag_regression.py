"""
lag_regression.py — measure the observable lag without using its closed form.

Definition 1 gives tau_obs = |L(C)/g'(C)|.  That expression comes out of the same
first-order expansion it is meant to characterise, so on its own it is not evidence.
Here the lag is measured instead: under slow sinusoidal forcing the outer-region
residual should satisfy  T - g = -tau_obs * gdot,  so regressing the residual on
-gdot returns the realised lag as the slope, with R^2 reporting how well the
first-order form describes the residual at all.

Also tabulates tau_obs for several observables of the same module, which is the
point of Definition 1: the lag belongs to the readout, not to the module.

Writes lag_regression.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0


def gprime(C, h=1e-6):
    return (q.g_map(C * (1 + h)) - q.g_map(C * (1 - h))) / (2 * C * h)


def L_of(C):
    """L(C) of eq. (11), signed.  Note the A^{-1}, not (-A)^{-1}: the manuscript's
    gradient of T carries a minus sign because T = 1 - S_G/S_ref."""
    A, _ = q.A_b(C)
    return q.dS_G(q.y_star(C)[0]) * np.linalg.solve(A, q.dy_star(C))[0] / q.S_ref(C)


def _fit(actual, reduced, dreduced):
    """Slope of (actual - reduced) on -d(reduced)/dt: the realised, signed lag."""
    resid = actual - reduced
    slope = float(-np.dot(resid, dreduced) / np.dot(dreduced, dreduced))
    ss_res = float(np.sum((resid + slope * dreduced) ** 2))
    ss_tot = float(np.sum((resid - resid.mean()) ** 2))
    return slope / 60.0, 1 - ss_res / ss_tot


def regress(C0=30.0, amp=np.log(8.0), P=24 * H, n=6000, h=1e-6):
    """Realised lag of every readout in the table, measured rather than derived."""
    Cs = lambda t: C0 * np.exp(amp * np.sin(2 * np.pi * t / P))
    Cd = lambda t: Cs(t) * amp * (2 * np.pi / P) * np.cos(2 * np.pi * t / P)
    te = np.linspace(2 * P, 3 * P, n)
    tt, C, T, Y = q.integrate(Cs, (0, 3 * P), te)
    Cdot = np.array([Cd(t) for t in tt])

    def reduced(f):
        r = np.array([f(c) for c in C])
        dr = np.array([(f(c * (1 + h)) - f(c * (1 - h))) / (2 * c * h) for c in C])
        return r, dr * Cdot

    out = {}
    for name, actual, f in (
            ("T", T, q.g_map),
            ("f_L", Y[0], lambda c: q.y_star(c)[0]),
            ("f_i", Y[3], lambda c: q.y_star(c)[3]),
            ("total occupancy", Y.sum(axis=0), lambda c: q.y_star(c).sum())):
        r, dr = reduced(f)
        slope, r2 = _fit(actual, r, dr)
        out[name] = dict(slope_min=slope, r2=r2)
    closed = np.array([L_of(c) / gprime(c) for c in C]) / 60.0
    out["_meta"] = dict(period_h=P / H, C_mean=float(C.mean()),
                        closed_T_lo=float(closed.min()), closed_T_hi=float(closed.max()))
    return out


def lag_of_observable(C, grad):
    """SIGNED lag of an arbitrary readout h(y):  grad.(-A)^-1 v / (grad.v), v = dy*/dC.

    A positive value is a lag: the readout trails its quasi-steady value.  A negative
    value is a lead: the readout overshoots and is clawed back.  Taking the absolute
    value, as the manuscript originally did, hides that distinction, and it is not
    cosmetic -- an eigenvalue of a stable system can never describe a lead.
    """
    A, _ = q.A_b(C)
    v = q.dy_star(C)
    return float(-(grad @ np.linalg.solve(A, v)) / (grad @ v) / 60.0)


def observable_table(C=143.0):
    y = q.y_star(C)
    e1 = np.array([1.0, 0, 0, 0])
    rows = {
        "f_L (bound fraction)": lag_of_observable(C, e1),
        "S_G(f_L) (saturable signal)": lag_of_observable(C, q.dS_G(y[0]) * e1),
        "f_i (internalised pool)": lag_of_observable(C, np.array([0, 0, 0, 1.0])),
        "total occupancy sum(y)": lag_of_observable(C, np.ones(4)),
        "T = 1 - S_G/S_ref(C)": float(L_of(C) / gprime(C) / 60.0),
    }
    rows["slowest eigen-time"] = float(q.tau_rec(C))
    rows["1/k_r"] = float(1.0 / q.THETA["k_r"] / 60.0)
    return rows


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    reg = {f"P{p}h": regress(P=p * H) for p in (12, 24, 48)}
    tab = observable_table()
    print("--- realised lag by regression, every readout (P = 24 h) ---")
    for name, r in reg["P24h"].items():
        if name == "_meta":
            continue
        print("  %-18s slope %+8.3f min   R^2 %.5f" % (name, r["slope_min"], r["r2"]))
    print("  T at P = 12, 24, 48 h: %s min"
          % ", ".join("%+.2f" % reg[k]["T"]["slope_min"] for k in reg))
    print("\n--- the lag belongs to the readout (C = 143 nM); sign matters ---")
    for k, v in tab.items():
        kind = "" if k in ("slowest eigen-time", "1/k_r") else \
               ("  (lag)" if v > 0 else "  (lead)")
        print("  %-30s %+9.3f min%s" % (k, v, kind))
    json.dump({"regression": reg, "observables": tab},
              open(os.path.join(here, "lag_regression.json"), "w"), indent=1)
