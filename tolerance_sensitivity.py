"""
tolerance_sensitivity.py — how much of the headline comparison is the tolerance?

Both sweeps decide where the boundary layer ends by the first time |dT| falls below a
fixed fraction `tol` of its peak.  That decision does two things: it sets the mask used
to measure the outer error, and it decides which cases enter the comparison at all
(a case whose layer never closes before the next dose has no outer region).  Section 5
argues that a fixed-fraction layer duration is not a relaxation time, so it would be
indefensible to let an undeclared choice of `tol` set the headline number.

This script re-runs the whole ten-case comparison at tol = 5%, 1% and 0.1% and reports
the resulting spreads.  The trajectories are solved once per case and the three masks
applied to the same solution, so nothing but the tolerance differs between columns.

Writes tolerance_sensitivity.json.
"""
import os
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q
import negative_control as nc
import criterion_consistency as cons

H = 3600.0
TEXP = 240.0
KD = 1 / (9 * H)
TOLS = (0.05, 0.01, 0.001)
DOWNREG = [0.5, 1, 2, 3, 5, 9, 15, 28, 50, 100, 200, 300]      # 1/k_up, hours
KRS = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5]

Cf = q.bolus_profile()
DOSES = np.arange(18) * 4 * H


def layer_durations6(ku, Cm, Cp, tols, horizon=4.0 * H):
    """Layer duration at each tolerance; None when it never closes in the horizon."""
    A, _ = nc.A_b6(Cp, KD, ku)
    dy0 = nc.y_star6(Cm, KD, ku) - nc.y_star6(Cp, KD, ku)
    s = q.dS_G(nc.y_star6(Cp, KD, ku)[0]) / q.S_ref(Cp)
    tau = np.logspace(-3, np.log10(horizon), 3000)
    d = np.array([abs(-s * (expm(A * x) @ dy0)[0]) for x in tau])
    k = d.argmax()
    out = {}
    for t in tols:
        b = np.where(d[k:] < t * d[k])[0]
        out[t] = float(tau[k + b[0]]) if len(b) else None
    return out


def layer_durations5(Cp, th, tols, horizon=4000.0):
    tau = np.logspace(-3, np.log10(horizon), 3000)
    lp = q.layer_predicted(Cf(24 * H - 1e-6), Cp, tau, th=th)
    k = lp.argmax()
    out = {}
    for t in tols:
        b = np.where(lp[k:] < t * lp[k])[0]
        out[t] = float(tau[k + b[0]]) if len(b) else None
    return out


def masked_outer(tt, resid, rng, tlay):
    """Max |T-g| outside the layers, relative to the observable range."""
    if tlay is None or tlay >= 4 * H:
        return None
    inl = np.zeros_like(tt, bool)
    for d in DOSES:
        inl |= (tt >= d) & (tt < d + tlay)
    m = (tt > 12 * H) & ~inl
    return float(resid[m].max() / rng)


def run_downreg(th_h):
    ku = 1 / (th_h * H)
    te = np.linspace(0, 72 * H, 9601)
    Ct = np.array([Cf(t) for t in te])
    Cgrid = np.logspace(np.log10(Ct[Ct > 0].min() * 0.9),
                        np.log10(Ct.max() * 1.1), 140)
    s = solve_ivp(lambda t, y: (lambda Ab: Ab[0] @ y + Ab[1])(nc.A_b6(Cf(t), KD, ku)),
                  (0, 72 * H), nc.y_star6(Cf(0.0), KD, ku), method="Radau",
                  rtol=1e-9, atol=1e-12, t_eval=te)
    T = 1.0 - q.S_G(s.y[0]) / np.array([q.S_ref(c) for c in Ct])
    gv = np.interp(Ct, Cgrid, np.array([nc.g_map6(c, KD, ku) for c in Cgrid]))
    rng = float(np.ptp(T[te > 12 * H]))
    lay = layer_durations6(ku, Cf(24 * H - 1e-6), Cf(24 * H + 1e-6), TOLS)
    return dict(eps_slow=cons.tau_slow6(KD, ku) / TEXP,
                eps_obs=cons.tau_obs6(KD, ku) / TEXP,
                layer_min={str(t): (None if lay[t] is None else lay[t] / 60)
                           for t in TOLS},
                realised={str(t): masked_outer(te, np.abs(T - gv), rng, lay[t])
                          for t in TOLS})


def run_kr(kr):
    th = dict(q.THETA); th["k_r"] = kr
    coarse = kr < 5e-5
    te = np.unique(np.concatenate(
        [np.linspace(0, 72 * H, 12001 if coarse else 30001)] +
        [d + np.logspace(-3, np.log10(900.0), 200 if coarse else 500) for d in DOSES]))
    te = te[te <= 72 * H]
    if coarse:
        Cg = np.array([Cf(t) for t in te])
        Ci = lambda t: float(np.interp(t, te, Cg))
        s = solve_ivp(lambda t, y: (lambda Ab: Ab[0] @ y + Ab[1])(q.A_b(Ci(t), th=th)),
                      (0, 72 * H), q.y_star(Cg[0], th=th), method="Radau",
                      rtol=1e-8, atol=1e-11, t_eval=te)
        tt, C = te, Cg
        T = 1.0 - q.S_G(s.y[0]) / np.array([q.S_ref(c) for c in Cg])
    else:
        tt, C, T, _ = q.integrate(Cf, [0, 72 * H], te, th=th)
    g = np.array([q.g_map(c, th=th) for c in C])
    rng = float(np.ptp(T[tt > 12 * H]))
    lay = layer_durations5(Cf(24 * H + 1e-6), th, TOLS)
    return dict(eps_slow=cons.tau_slow5(th) / TEXP,
                eps_obs=cons.tau_obs5(th) / TEXP,
                layer_min={str(t): (None if lay[t] is None else lay[t] / 60)
                           for t in TOLS},
                realised={str(t): masked_outer(tt, np.abs(T - g), rng, lay[t])
                          for t in TOLS})


def spread(v):
    v = np.asarray(v)
    return float(v.max() / v.min())


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    cases = {}
    for h in DOWNREG:
        cases[f"down-reg 1/k_up={h} h"] = run_downreg(h)
        print("solved down-reg 1/k_up = %g h" % h, flush=True)
    for kr in KRS:
        cases[f"recycling k_r={kr:g}"] = run_kr(kr)
        print("solved recycling k_r = %g" % kr, flush=True)

    summary = {}
    print("\n%-8s %7s %14s %14s %10s" %
          ("tol", "cases", "spread eps_slow", "spread eps_obs", "advantage"))
    for t in TOLS:
        k = str(t)
        adm = [c for c in cases.values() if c["realised"][k] is not None]
        rs = [c["realised"][k] / c["eps_slow"] for c in adm]
        ro = [c["realised"][k] / c["eps_obs"] for c in adm]
        summary[k] = dict(n=len(adm), spread_slow=spread(rs), spread_obs=spread(ro),
                          advantage=spread(rs) / spread(ro))
        print("%-8s %7d %14.1f %14.2f %9.1fx"
              % (f"{100*t:g}%", len(adm), spread(rs), spread(ro),
                 spread(rs) / spread(ro)))

    print("\nper-case realised outer error (per cent of range); '--' = layer never "
          "closes before the next dose")
    print("%-26s %9s %9s %9s %9s" % ("case", "eps_slow", "5%", "1%", "0.1%"))
    for name, c in cases.items():
        row = []
        for t in TOLS:
            v = c["realised"][str(t)]
            row.append("      --" if v is None else "%8.3f" % (100 * v))
        print("%-26s %9.4f %s" % (name, c["eps_slow"], " ".join(row)))

    json.dump(dict(tolerances=list(TOLS), cases=cases, summary=summary),
              open(os.path.join(here, "tolerance_sensitivity.json"), "w"), indent=1)
