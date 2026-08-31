"""
criterion_consistency.py — how consistently does each candidate criterion predict the
realised error?

A criterion is useful to the extent that the ratio (realised error)/(reported value)
is stable across cases, so that one threshold means one thing.  This script computes
that ratio for both candidates over every case in the study, under a SINGLE declared
convention: each timescale is the maximum over the concentrations the regimen actually
traverses, at the operating bias.  Mixing conventions between cases, or splicing in a
case evaluated a different way, is exactly what this script exists to prevent.

Cases: the down-regulation sweep (six-state family, 12 points) and the recycling-rate
sweep (five-state family, 5 points).  Leave-one-out sensitivity is reported, because a
max/min spread over few cases is easy to drive with a single outlier.

Writes criterion_consistency.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q
import negative_control as nc

TEXP = 240.0
C_TRAV = np.linspace(47.5, 190.7, 25)        # concentrations the q4h regimen visits


def tau_slow5(th):
    return max(q.tau_rec(c, th=th) for c in C_TRAV)


def tau_obs5(th, h=1e-6):
    def lag(C):
        A, _ = q.A_b(C, th=th)
        L = q.dS_G(q.y_star(C, th=th)[0]) * np.linalg.solve(
            A, q.dy_star(C, th=th))[0] / q.S_ref(C)
        gp = (q.g_map(C * (1 + h), th=th) - q.g_map(C * (1 - h), th=th)) / (2 * C * h)
        return abs(L / gp) / 60
    return max(lag(c) for c in C_TRAV)


def tau_slow6(kd, ku):
    return max(nc.tau_rec6(c, kd, ku) for c in C_TRAV)


def tau_obs6(kd, ku, h=1e-6):
    def lag(C):
        A, _ = nc.A_b6(C, kd, ku)
        ys = nc.y_star6(C, kd, ku)
        dys = (nc.y_star6(C * (1 + h), kd, ku) - nc.y_star6(C * (1 - h), kd, ku)) / (2 * C * h)
        L = q.dS_G(ys[0]) * np.linalg.solve(A, dys)[0] / q.S_ref(C)
        gp = (nc.g_map6(C * (1 + h), kd, ku) - nc.g_map6(C * (1 - h), kd, ku)) / (2 * C * h)
        return abs(L / gp) / 60
    return max(lag(c) for c in C_TRAV)


def spread(v):
    v = np.asarray(v)
    return float(v.max() / v.min())


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    cases = []

    dr = json.load(open(os.path.join(here, "downreg_sweep.json")))
    kd = 1 / (9 * 3600.0)
    skipped = []
    for k in sorted(dr, key=float):
        r = dr[k]
        if r.get("no_outer_region"):
            skipped.append(k)          # the layer never closes: no outer error exists
            continue
        ku = 1 / (float(k) * 3600.0)
        cases.append(dict(family="down-regulation", label=f"1/k_up={k} h",
                          tau_slow=tau_slow6(kd, ku), tau_obs=tau_obs6(kd, ku),
                          realised=r["obs"] / r["rng"]))

    kr = json.load(open(os.path.join(here, "kr_sweep.json")))
    for k in sorted(kr, key=float, reverse=True):
        r = kr[k]
        th = dict(q.THETA); th["k_r"] = float(k)
        cases.append(dict(family="recycling", label=f"k_r={k}",
                          tau_slow=tau_slow5(th), tau_obs=tau_obs5(th),
                          realised=r["outer"]))

    for c in cases:
        c["eps_slow"] = c["tau_slow"] / TEXP
        c["eps_obs"] = c["tau_obs"] / TEXP
        c["ratio_slow"] = c["realised"] / c["eps_slow"]
        c["ratio_obs"] = c["realised"] / c["eps_obs"]

    rs = [c["ratio_slow"] for c in cases]
    ro = [c["ratio_obs"] for c in cases]
    print(f"{len(cases)} cases, one convention throughout: timescales as the maximum "
          f"over the traversed C at the operating bias, and the outer region masked by "
          f"each case's own layer duration.")
    if skipped:
        print(f"excluded, layer never closes before the next dose: 1/k_up = "
              f"{', '.join(skipped)} h\n")
    print("%-22s %9s %9s %11s %10s %10s" %
          ("case", "eps_slow", "eps_obs", "realised", "r_slow", "r_obs"))
    for c in cases:
        print("%-22s %9.4f %9.4f %10.4f%% %10.3f %10.3f" %
              (c["label"], c["eps_slow"], c["eps_obs"], 100 * c["realised"],
               c["ratio_slow"], c["ratio_obs"]))
    print("\nspread of realised/reported:  eps_slow %.2f-fold   eps_obs %.2f-fold"
          % (spread(rs), spread(ro)))

    loo = []
    for i in range(len(cases)):
        r1 = [x for j, x in enumerate(rs) if j != i]
        r2 = [x for j, x in enumerate(ro) if j != i]
        loo.append((cases[i]["label"], spread(r1), spread(r2)))
    ss = [x[1] for x in loo]; so = [x[2] for x in loo]
    print("leave-one-out: eps_slow spread %.2f-%.2f, eps_obs spread %.2f-%.2f"
          % (min(ss), max(ss), min(so), max(so)))
    worst = max(loo, key=lambda x: abs(x[1] - spread(rs)))
    print("most influential case for eps_slow: %s (spread %.2f without it)"
          % (worst[0], worst[1]))

    # Condition (A) is only asserted for eps_obs <~ 0.1; report that subset too,
    # since quoting a spread over cases the criterion already rejects is not a
    # test of the criterion.
    dom = [c for c in cases if c["eps_obs"] <= 0.1]
    if dom:
        ds = spread([c["ratio_slow"] for c in dom])
        do = spread([c["ratio_obs"] for c in dom])
        print("within condition (A), eps_obs <= 0.1 (%d of %d cases): "
              "eps_slow %.1f-fold, eps_obs %.2f-fold" % (len(dom), len(cases), ds, do))
        globals()["_dom"] = dict(n=len(dom), spread_slow=ds, spread_obs=do)

    byfam = {}
    for f in sorted({c["family"] for c in cases}):
        sub = [c for c in cases if c["family"] == f]
        byfam[f] = dict(n=len(sub),
                        spread_slow=spread([c["ratio_slow"] for c in sub]),
                        spread_obs=spread([c["ratio_obs"] for c in sub]))
        print("  within %-18s (n=%d): eps_slow %.2f-fold, eps_obs %.2f-fold"
              % (f, byfam[f]["n"], byfam[f]["spread_slow"], byfam[f]["spread_obs"]))
    json.dump(dict(cases=cases, excluded=skipped, by_family=byfam,
                   spread_slow=spread(rs), spread_obs=spread(ro),
                   in_domain=globals().get("_dom"),
                   loo=[dict(dropped=a, spread_slow=b, spread_obs=c) for a, b, c in loo]),
              open(os.path.join(here, "criterion_consistency.json"), "w"), indent=1)
