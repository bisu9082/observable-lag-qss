"""Sweep the down-regulation recovery time and record eps_slow, eps_obs and the
measured outer-region error.  Results cached to downreg_sweep.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, qss_core as q, negative_control as nc
from scipy.integrate import solve_ivp

H = 3600.0; TEXP = 240.0; KD = 1 / (9 * H)
Cf = q.bolus_profile(); DOSES = np.arange(18) * 4 * H
te = np.linspace(0, 72 * H, 9601)
Ct = np.array([Cf(t) for t in te])
cdt = np.array([(Cf(t + 1e-3) - Cf(t - 1e-3)) / 2e-3 for t in te])
Cgrid = np.logspace(np.log10(Ct[Ct > 0].min() * 0.9), np.log10(Ct.max() * 1.1), 140)


def Lf(C, ku, h=1e-6):
    A, _ = nc.A_b6(C, KD, ku); ys = nc.y_star6(C, KD, ku)
    dys = (nc.y_star6(C * (1 + h), KD, ku) - nc.y_star6(C * (1 - h), KD, ku)) / (2 * C * h)
    return q.dS_G(ys[0]) * np.linalg.solve(A, dys)[0] / q.S_ref(C)


def gp6(C, ku, h=1e-6):
    return (nc.g_map6(C * (1 + h), KD, ku) - nc.g_map6(C * (1 - h), KD, ku)) / (2 * C * h)


def layer_duration6(ku, C_minus, C_plus, tol=0.01, horizon=4.0 * H):
    """Per-case layer duration, matching the convention used for the k_r sweep.

    Returns None when |dT| never falls to `tol` of its peak within the horizon: those
    cases have no outer region between doses and must not contribute an outer error.
    """
    from scipy.linalg import expm
    A, _ = nc.A_b6(C_plus, KD, ku)
    dy0 = nc.y_star6(C_minus, KD, ku) - nc.y_star6(C_plus, KD, ku)
    sfac = q.dS_G(nc.y_star6(C_plus, KD, ku)[0]) / q.S_ref(C_plus)
    tau = np.logspace(-3, np.log10(horizon), 3000)
    d = np.array([abs(-sfac * (expm(A * x) @ dy0)[0]) for x in tau])
    k = d.argmax()
    below = np.where(d[k:] < tol * d[k])[0]
    return float(tau[k + below[0]]) if len(below) else None


def one(th):
    ku = 1 / (th * H)
    # per-case layer duration, same convention as the recycling sweep
    tlay = layer_duration6(ku, Cf(24 * H - 1e-6), Cf(24 * H + 1e-6))
    if tlay is None or tlay >= 4 * H:
        return dict(th=th, tau_slow=float(nc.tau_rec6(143.0, KD, ku)),
                    tau_obs=float(abs(Lf(143.0, ku) / gp6(143.0, ku)) / 60),
                    tau_layer_min=None if tlay is None else tlay / 60,
                    obs=None, derived=None, rng=None, no_outer_region=True)
    inl = np.zeros_like(te, bool)
    for d in DOSES:
        inl |= (te >= d) & (te < d + tlay)
    m0 = (te > 12 * H) & ~inl
    s = solve_ivp(lambda t, y: (lambda Ab: Ab[0] @ y + Ab[1])(nc.A_b6(Cf(t), KD, ku)),
                  (0, 72 * H), nc.y_star6(Cf(0.0), KD, ku), method="Radau",
                  rtol=1e-9, atol=1e-12, t_eval=te)
    T = 1.0 - q.S_G(s.y[0]) / np.array([q.S_ref(c) for c in Ct])
    gv = np.interp(Ct, Cgrid, np.array([nc.g_map6(c, KD, ku) for c in Cgrid]))
    Lv = np.interp(Ct, Cgrid, np.array([Lf(c, ku) for c in Cgrid]))
    rng = float(np.ptp(T[te > 12 * H]))
    return dict(th=th,
                tau_slow=float(nc.tau_rec6(143.0, KD, ku)),
                tau_obs=float(abs(Lf(143.0, ku) / gp6(143.0, ku)) / 60),
                tau_layer_min=tlay / 60,
                obs=float(np.abs(T - gv)[m0].max()),
                derived=float(np.abs(Lv * cdt)[m0].max()),
                rng=rng, no_outer_region=False)


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downreg_sweep.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    for a in sys.argv[1:]:
        if a in data:
            continue
        r = one(float(a)); data[a] = r
        if r["no_outer_region"]:
            print("%8s  tau_slow %7.1f  eps_obs %6.3f  --  layer does not close before"
                  " the next dose; no outer region"
                  % (a, r["tau_slow"], r["tau_obs"] / TEXP))
        else:
            print("%8s  tau_slow %7.1f  eps_slow %6.3f  eps_obs %6.3f  tau_layer %6.2f"
                  " min  rel %.3f%%"
                  % (a, r["tau_slow"], r["tau_slow"] / TEXP, r["tau_obs"] / TEXP,
                     r["tau_layer_min"], 100 * r["obs"] / r["rng"]))
    json.dump(data, open(path, "w"), indent=1)
