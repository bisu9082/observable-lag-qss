"""
error_budget.py — the mean reduction error as a sum of two derived terms.

Replaces the earlier "half the layer duty cycle" relation, whose constant was fitted
and whose tau_layer was detecting the sign change of dT rather than a decay.

Over one dosing cycle the mean reduction error splits into a layer part and an outer
part, each computable in closed form from Propositions 2 and 3:

    <|T - g|>  =  I_layer / tau_exp  +  < |L(C) Cdot| >

    I_layer = int_0^inf |dT(tau)| dtau ,   dT(tau) = -[S_G'/S_ref] [e^{A(C+)tau} dy(0)]_1
    L(C)    = [S_G'/S_ref] [ (-A)^{-1} dy*/dC ]_1

Both integrals are absolutely convergent, so no tolerance and no fitted constant
enters.  Between doses the exposure obeys Cdot = -k_el C exactly, which avoids
differentiating across the bolus discontinuities.

Cached to error_budget.json.
"""
import os
import sys
import json
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0
T_HALF_H = 2.0
KEL = np.log(2) / (T_HALF_H * H)
DOSE_REF, INTERVAL_REF = 143.0, 4.0          # q4h reference regimen


def L_of(C, th=q.THETA):
    """First-order outer coefficient of Proposition 2."""
    A, _ = q.A_b(C, th=th)
    return (q.dS_G(q.y_star(C, th=th)[0])
            * np.linalg.solve(A, q.dy_star(C, th=th))[0] / q.S_ref(C))


def layer_integral(C_minus, C_plus, th=q.THETA, horizon=6000.0, n=12000):
    """I_layer = int |dT(tau)| dtau, from Proposition 3."""
    A, _ = q.A_b(C_plus, th=th)
    dy0 = q.y_star(C_minus, th=th) - q.y_star(C_plus, th=th)
    s = q.dS_G(q.y_star(C_plus, th=th)[0]) / q.S_ref(C_plus)
    tau = np.linspace(0.0, horizon, n)
    dT = np.array([-s * (expm(A * x) @ dy0)[0] for x in tau])
    return float(np.trapezoid(np.abs(dT), tau)), float(np.abs(dT).max())


def analyse(interval_h, dose_ref=DOSE_REF, interval_ref=INTERVAL_REF,
            rtol=1e-10, atol=1e-12):
    """Measured mean error over a steady-state cycle, against the derived budget.

    The dose is scaled with the interval so that the dose *rate* is held fixed.

    `rtol`/`atol` are exposed because Radau at rtol = 1e-10 fails on the bolus
    discontinuities once the peak-to-trough swing exceeds about fiftyfold: a ten-hour
    interval (32-fold) still integrates, twelve and sixteen hours (64- and 256-fold)
    do not.  See long_interval_check().
    """
    C0 = dose_ref * interval_h / interval_ref
    # t0 must land ON a dose instant: the layer term is built from the jump at t0, and
    # if no dose occurs there it silently evaluates to zero and the budget is nonsense.
    t0 = float(np.ceil(24 * H / (interval_h * H)) * interval_h * H)
    total = float(np.clip(6 * interval_h * H, 4 * H, 24 * H))
    n_dose = int(np.ceil((t0 + total) / (interval_h * H))) + 3
    Cf = q.bolus_profile(C0=C0, t_half_h=T_HALF_H, interval_h=interval_h, n=n_dose)

    npts = int(np.clip(4000 * total / (interval_h * H), 6000, 60000))
    te = np.unique(np.concatenate([np.linspace(0, t0, 3000, endpoint=False),
                                   np.linspace(t0, t0 + total, npts)]))
    tt, C, T, _ = q.integrate(Cf, [0, te[-1]], te, rtol=rtol, atol=atol)
    g = np.array([q.g_map(c) for c in C])
    m = tt >= t0
    measured = float(np.abs(T - g)[m].mean())

    Cm, Cp = Cf(t0 - 1e-6), Cf(t0 + 1e-6)
    I, peak = layer_integral(Cm, Cp, horizon=min(6000.0, interval_h * H))
    layer = I / (interval_h * H)
    outer = float(np.mean([abs(L_of(c) * KEL * c) for c in C[m][::11]]))

    return dict(interval_h=interval_h, tau_exp_min=interval_h * 60,
                measured=measured, layer=layer, outer=outer,
                budget=layer + outer, ratio=(layer + outer) / measured,
                layer_share=layer / (layer + outer),
                I_layer=I, layer_peak=peak,
                eff_width_min=I / peak / 60,
                range_T=float(np.ptp(T[m])), range_g=float(np.ptp(g[m])))


def signed_check(interval_h=INTERVAL_REF, dose_ref=DOSE_REF):
    """How much of the gap between measurement and eq. (budget) is triangle slack?

    The budget adds |layer| and |outer|; the measurement is the mean of |layer+outer|.
    Reporting both separates bookkeeping slack from genuine disagreement.
    """
    from scipy.linalg import expm
    C0 = dose_ref * interval_h / INTERVAL_REF
    t0 = float(np.ceil(24 * H / (interval_h * H)) * interval_h * H)
    n_dose = int(np.ceil((t0 + interval_h * H) / (interval_h * H))) + 3
    Cf = q.bolus_profile(C0=C0, t_half_h=T_HALF_H, interval_h=interval_h, n=n_dose)
    te = np.linspace(t0, t0 + interval_h * H, 40000)
    Cm, Cp = Cf(t0 - 1e-6), Cf(t0 + 1e-6)
    A, _ = q.A_b(Cp)
    dy0 = q.y_star(Cm) - q.y_star(Cp)
    sfac = q.dS_G(q.y_star(Cp)[0]) / q.S_ref(Cp)
    lay = np.array([-sfac * (expm(A * x) @ dy0)[0] for x in te - t0])
    C = np.array([Cf(t) for t in te])
    out = np.array([-L_of(c) * (-KEL * c) for c in C])
    a = float(np.abs(lay).mean() + np.abs(out).mean())
    b = float(np.abs(lay + out).mean())
    return dict(sum_of_abs=a, abs_of_sum=b, triangle_slack=a / b - 1.0)


def long_interval_check(intervals=(10, 12, 16)):
    """Why the sweep stops at eight hours, and what happens past it.

    An earlier draft attributed the ceiling to S_ref(C) vanishing as C -> 0.  That is
    wrong: at a sixteen-hour interval the trough is 2.24 nM and S_ref = 0.558, still
    within seven per cent of its plateau, because the exposure stays far above K_d.
    The real limits are two: Radau at rtol = 1e-10 fails on the bolus discontinuity once
    the peak-to-trough swing exceeds about fiftyfold (32-fold at ten hours succeeds,
    64-fold at twelve does not), and the first-order outer expansion -L(C) Cdot
    degrades over such a swing, so the budget stops being one-sided.  Both are recorded here rather than hidden behind a truncated sweep.
    """
    rows = []
    for h in intervals:
        rec = dict(interval_h=h)
        for rtol, atol in ((1e-10, 1e-12), (1e-9, 1e-11), (1e-8, 1e-10)):
            try:
                r = analyse(h, rtol=rtol, atol=atol)
            except RuntimeError as e:
                rec.setdefault("failures", []).append(dict(rtol=rtol, message=str(e)))
                continue
            rec.update(rtol=rtol, ratio=r["ratio"], layer_share=r["layer_share"],
                       measured=r["measured"], budget=r["budget"])
            break
        C0 = DOSE_REF * h / INTERVAL_REF
        Cf = q.bolus_profile(C0=C0, t_half_h=T_HALF_H, interval_h=h, n=12)
        t0 = float(np.ceil(24 * H / (h * H)) * h * H)
        rec["trough_C"] = float(Cf(t0 - 1e-6))
        rec["S_ref_trough"] = float(q.S_ref(Cf(t0 - 1e-6)))
        rows.append(rec)
    return rows


def dose_scaling(interval_h=INTERVAL_REF, factors=(0.0625, 1.0, 4.0)):
    """The layer share should not depend on the dose; check it over a wide range."""
    return {f"x{f:g}": analyse(interval_h, dose_ref=DOSE_REF * f)["layer_share"]
            for f in factors}


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "error_budget.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    print("tau_exp   measured    layer       outer       budget      budget/meas  layer%")
    for a in sys.argv[1:]:
        if a.startswith("--"):
            continue
        if a not in data:
            data[a] = analyse(float(a))
        json.dump(data, open(path, "w"), indent=1)
        r = data[a]
        print("%7.0f  %.3e   %.3e   %.3e   %.3e   %8.3f    %5.1f%%"
              % (r["tau_exp_min"], r["measured"], r["layer"], r["outer"],
                 r["budget"], r["ratio"], 100 * r["layer_share"]))
    sc = signed_check()
    print("\ntriangle slack at q4h: sum|.| = %.4e vs |sum| = %.4e -> %.2f%%"
          % (sc["sum_of_abs"], sc["abs_of_sum"], 100 * sc["triangle_slack"]))
    ds = dose_scaling()
    print("layer share vs dose:", {k: round(100 * v, 2) for k, v in ds.items()})
    data["_signed_check"] = sc
    data["_dose_scaling"] = ds
    if "--long" in sys.argv:
        li = long_interval_check()
        data["_long_interval"] = li
        print("\nbeyond the eight-hour ceiling:")
        for r in li:
            print("  %2d h: trough %6.2f nM (S_ref %.3f); %s"
                  % (r["interval_h"], r["trough_C"], r["S_ref_trough"],
                     ("rtol %.0e needed, budget/measured %.3f, layer %.1f%%"
                      % (r["rtol"], r["ratio"], 100 * r["layer_share"]))
                     if "ratio" in r else "no tolerance succeeded"))
    json.dump(data, open(path, "w"), indent=1)
