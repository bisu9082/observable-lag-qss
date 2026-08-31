"""Sweep the recycling rate k_r: the criterion explodes, the realised error does not.
Results cached to kr_sweep.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, qss_core as q
from scipy.integrate import solve_ivp

H = 3600.0; TEXP = 240.0
Cf = q.bolus_profile(); DOSES = np.arange(18) * 4 * H


def L_of(C, th):
    A, _ = q.A_b(C, th=th)
    return q.dS_G(q.y_star(C, th=th)[0]) * np.linalg.solve(
        -A, q.dy_star(C, th=th))[0] / q.S_ref(C)


def gp(C, th, h=1e-6):
    return (q.g_map(C * (1 + h), th=th) - q.g_map(C * (1 - h), th=th)) / (2 * C * h)


def layer_duration(C, th, tol=0.01):
    tau = np.logspace(-3, np.log10(4000.0), 3000)
    Cm = Cf(24 * H - 1e-6)
    lp = q.layer_predicted(Cm, C, tau, th=th)
    k = lp.argmax()
    return float(tau[k + np.where(lp[k:] < tol * lp[k])[0][0]])


def one(kr):
    th = dict(q.THETA); th["k_r"] = kr
    # the stiffest cases need a coarser grid to integrate through 72 h at all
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
    tl = layer_duration(Cf(24 * H + 1e-6), th)
    inl = np.zeros_like(tt, bool)
    for d in DOSES:
        inl |= (tt >= d) & (tt < d + tl)
    ss = tt > 12 * H
    r = np.abs(T - g)
    rng = float(np.ptp(T[ss]))
    # Two evaluation ranges, reported side by side because the choice dominates the
    # verdict: the nominal ranges of C and bias over which the uniform bound of
    # eq. (mu) must hold, and the concentrations the regimen actually traverses.
    C_NOMINAL = np.logspace(-2, 3, 40)
    BIAS_NOMINAL = np.linspace(-2.5, 2.5, 11)
    C_TRAVERSED = np.linspace(float(C[ss].min()), float(C[ss].max()), 25)

    ts = float(max(q.tau_rec(c, th=th) for c in C_NOMINAL))
    to = float(abs(L_of(143.0, th) / gp(143.0, th)) / 60)
    ts_full = float(max(q.tau_rec(c, b, th=th)
                        for c in C_NOMINAL for b in BIAS_NOMINAL))
    ts_trav = float(max(q.tau_rec(c, th=th) for c in C_TRAVERSED))
    to_trav = float(max(abs(L_of(c, th) / gp(c, th)) / 60 for c in C_TRAVERSED))
    return dict(kr=kr, tau_slow=ts, tau_obs=to, tau_layer=tl / 60,
                eps_slow=ts / TEXP, eps_obs=to / TEXP,
                tau_slow_full=ts_full, tau_slow_trav=ts_trav, tau_obs_trav=to_trav,
                C_trav_lo=float(C[ss].min()), C_trav_hi=float(C[ss].max()),
                outer=float(r[ss & ~inl].max() / rng), rng=rng)


if __name__ == "__main__":
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kr_sweep.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    for a in sys.argv[1:]:
        if a in d:
            continue
        r = one(float(a)); d[a] = r
        print("k_r %8.1e  1/k_r %7.2f h | tau_slow: nominal %8.1f  traversed %6.2f"
              " | tau_obs traversed %6.2f | outer error %6.3f%%"
              % (r["kr"], 1 / r["kr"] / H, r["tau_slow_full"], r["tau_slow_trav"],
                 r["tau_obs_trav"], 100 * r["outer"]))
    json.dump(d, open(p, "w"), indent=1)
