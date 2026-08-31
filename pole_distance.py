"""
pole_distance.py — how close is the operating point to the singularity of tau_obs?

Definition 2 excludes g'(C) = 0 because tau_obs = L(C)/g'(C) is ill conditioned there.
Excluding a pathology is not the same as being far from it.  This script measures the
distance, in the two rate constants that carry the largest experimental uncertainty:

  k_on   nominal 0.1 nM^-1 s^-1 = 1e8 M^-1 s^-1, which is at or above the fastest
         association rates reported for opioid ligands; K_d = k_off/k_on = 0.5 nM
  k_beta * c_beta  nominal 5 s^-1, fast compared with measured beta-arrestin
         recruitment, which is usually reported on a scale of seconds to minutes

For each, the parameter is swept, g'(143 nM) and the SIGNED tau_obs are recomputed, and
any zero crossing of g' is located by bisection in the log of the parameter.  A sign
change in g' flips the sign of tau_obs, turning a lag into a lead; condition (A) is then
evaluated on |tau_obs|, which diverges at the crossing.

Writes pole_distance.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

C_REF = 143.0


def gprime(C, th=q.THETA, lg=q.LIG, h=1e-6):
    return (q.g_map(C * (1 + h), th=th, lg=lg)
            - q.g_map(C * (1 - h), th=th, lg=lg)) / (2 * C * h)


def tau_obs(C, th=q.THETA, lg=q.LIG):
    """SIGNED observable lag in minutes, in the sign convention of Definition 2:
    positive = the readout lags its quasi-steady value, negative = it leads.
    At the nominal parameters this returns +6.03 min for T, matching the table in
    Section 4.2 and lag_regression.py."""
    A, _ = q.A_b(C, th=th, lg=lg)
    L = q.dS_G(q.y_star(C, th=th, lg=lg)[0], lg=lg) * np.linalg.solve(
        A, q.dy_star(C, th=th, lg=lg))[0] / q.S_ref(C, lg=lg)
    return float(L / gprime(C, th, lg) / 60.0)


def variants(name, value):
    """Return (th, lg) with `name` set to `value`."""
    th, lg = dict(q.THETA), dict(q.LIG)
    (lg if name in lg else th)[name] = value
    return th, lg


def nominal(name):
    return q.LIG[name] if name in q.LIG else q.THETA[name]


def bisect_zero(name, lo, hi, tol=1e-5):
    f = lambda v: gprime(C_REF, *variants(name, v))
    a, b = lo, hi
    if np.sign(f(a)) == np.sign(f(b)):
        return None
    for _ in range(300):
        m = np.sqrt(a * b)
        if np.sign(f(m)) == np.sign(f(a)):
            a = m
        else:
            b = m
        if abs(np.log(b / a)) < tol:
            break
    return float(np.sqrt(a * b))


def sweep(name, values, label, unit=""):
    rows = []
    for v in values:
        th, lg = variants(name, v)
        rows.append(dict(value=float(v), K_d=float(lg["k_off"] / lg["k_on"]),
                         gprime=float(gprime(C_REF, th, lg)),
                         tau_obs_min=tau_obs(C_REF, th, lg),
                         tau_slow_min=float(q.tau_rec(C_REF, th=th, lg=lg))))
    print("\n%s: %s%s   (nominal %g)" % (label, name, unit, nominal(name)))
    print("%14s %10s %14s %14s %14s"
          % (name, "K_d (nM)", "g'(143 nM)", "tau_obs (min)", "tau_slow (min)"))
    for r in rows:
        print("%14.4g %10.3f %+14.4e %+14.1f %14.2f"
              % (r["value"], r["K_d"], r["gprime"], r["tau_obs_min"],
                 r["tau_slow_min"]))
    return rows


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}

    kon0 = q.LIG["k_on"]
    out["k_on"] = dict(nominal=float(kon0), unit="nM^-1 s^-1",
                       sweep=sweep("k_on", [kon0, 0.04, 0.03, 0.025, 0.01],
                                   "association rate", " (nM^-1 s^-1)"))
    z = bisect_zero("k_on", 0.005, kon0)
    out["k_on"]["zero_of_gprime"] = z
    if z:
        out["k_on"]["factor_above_zero"] = float(kon0 / z)
        print("\ng'(143 nM) vanishes at k_on = %.4g nM^-1 s^-1 (K_d = %.2f nM);"
              " the nominal value is a factor %.2f above it"
              % (z, q.LIG["k_off"] / z, kon0 / z))

    kb0 = q.THETA["k_beta"]
    out["k_beta"] = dict(nominal=float(kb0), unit="s^-1",
                         sweep=sweep("k_beta", [kb0, kb0 / 10, kb0 / 100, kb0 / 1000],
                                     "arrestin recruitment", " (s^-1)"))
    z2 = bisect_zero("k_beta", kb0 / 1e4, kb0)
    out["k_beta"]["zero_of_gprime"] = z2
    if z2:
        out["k_beta"]["factor_above_zero"] = float(kb0 / z2)
        print("g'(143 nM) vanishes at k_beta = %.4g s^-1, a factor %.1f below nominal"
              % (z2, kb0 / z2))
    else:
        print("g'(143 nM) does not change sign over the k_beta range swept; "
              "tau_obs stays finite and of one sign")

    json.dump(out, open(os.path.join(here, "pole_distance.json"), "w"), indent=1)
