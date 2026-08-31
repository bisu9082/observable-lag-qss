"""Sweep the dosing interval at fixed dose rate: layer occupancy of the timeline.
Results cached to interval_sweep.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, qss_core as q

H = 3600.0
TOTAL = 24 * H                      # window analysed (steady state only)
WARM = 24 * H                       # discarded start-up


def profile(interval_h, C0_ref=143.0, ref_h=4.0, t_half_h=2.0, span_h=48.0):
    """Same dose rate: amount per dose scales with the interval."""
    C0 = C0_ref * interval_h / ref_h
    n = int(np.ceil(span_h / interval_h)) + 1
    return q.bolus_profile(C0=C0, t_half_h=t_half_h, interval_h=interval_h, n=n), C0, n


def one(interval_h, tol=0.10):
    Cf, C0, n = profile(interval_h)
    total = float(np.clip(24 * interval_h * H, 2 * H, TOTAL))
    dt = min(interval_h * H / 600.0, 2.0)
    te = np.arange(WARM, WARM + total, dt)
    te = np.concatenate([np.linspace(0, WARM, 4000, endpoint=False), te])
    tt, C, T, _ = q.integrate(Cf, [0, WARM + total], te)
    g = np.array([q.g_map(c) for c in C])
    m = tt >= WARM
    r = np.abs(T - g)[m]
    rng = float(np.ptp(T[m]))
    return dict(interval_h=interval_h, C0=C0, n=n,
                rel_max=float(r.max() / rng), rng=rng,
                rel_mean=float(r.mean() / rng),
                frac_over=float(np.mean(r > tol * rng)),
                tau_exp_min=interval_h * 60)


if __name__ == "__main__":
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interval_sweep.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    for a in sys.argv[1:]:
        if a in d:
            continue
        r = one(float(a)); d[a] = r
        print("interval %7.3f h (%6.1f min)  mean %5.1f%%  max %5.1f%%  time>10%%: %5.1f%%"
              % (r["interval_h"], r["tau_exp_min"], 100 * r["rel_mean"],
                 100 * r["rel_max"], 100 * r["frac_over"]))
    json.dump(d, open(p, "w"), indent=1)
