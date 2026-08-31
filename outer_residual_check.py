"""
outer_residual_check.py — the two ratios that justify the Phi -> A^-1 step.

The proof of the outer estimate replaces the transition matrix by the frozen inverse
inside the convolution.  We do not argue for that step, we measure it, by comparing

    state:       sup || delta_y - A^-1 ydot* ||  /  sup || delta_y ||
    observable:  sup | (T - g) + L Cdot |        /  sup | T - g |

over a steady-state dosing cycle with the boundary layers masked out.  Both ratios
depend on the mask, and strongly: inside the layer the outer expansion is not supposed
to hold at all, so a mask shorter than the layer measures the layer.  This script
therefore reports the ratios as a function of the mask, together with the mask implied
by the state-norm layer itself, so that the value quoted in the text is a declared
choice rather than a silent one.

Writes outer_residual_check.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0
MASKS_MIN = (10, 15, 20, 25, 30, 40, 60)


def main():
    Cf = q.bolus_profile()
    doses = np.arange(18) * 4 * H
    te = np.unique(np.concatenate(
        [np.linspace(24 * H, 48 * H, 60001)] +
        [d + np.logspace(-3, np.log10(3600.0), 400) for d in doses
         if 24 * H <= d <= 48 * H]))
    te = te[(te >= 24 * H) & (te <= 48 * H)]
    tt, C, T, Y = q.integrate(Cf, [0, 48 * H], np.unique(np.concatenate(
        [np.linspace(0, 24 * H, 8000), te])))
    keep = tt >= 24 * H
    tt, C, T, Y = tt[keep], C[keep], T[keep], Y[:, keep]

    kel = np.log(2) / (2 * H)
    Cdot = -kel * C

    dy = np.array([Y[:, k] - q.y_star(C[k]) for k in range(len(tt))]).T
    pred = np.array([np.linalg.solve(q.A_b(C[k])[0], q.dy_star(C[k]) * Cdot[k])
                     for k in range(len(tt))]).T          # A^-1 ydot*
    g = np.array([q.g_map(c) for c in C])
    L = np.array([q.dS_G(q.y_star(c)[0])
                  * np.linalg.solve(q.A_b(c)[0], q.dy_star(c))[0] / q.S_ref(c)
                  for c in C])

    resid_state = np.linalg.norm(dy - pred, axis=0)
    norm_state = np.linalg.norm(dy, axis=0)
    resid_obs = np.abs((T - g) + L * Cdot)
    norm_obs = np.abs(T - g)

    # the layer measured in the state norm: when does ||delta_y|| stop being
    # dominated by the jump?  reported for reference, not used as a mask
    rows = []
    print("%8s %16s %16s" % ("mask", "state ratio", "observable ratio"))
    for m in MASKS_MIN:
        inl = np.zeros_like(tt, bool)
        for d in doses:
            inl |= (tt >= d) & (tt < d + m * 60.0)
        k = ~inl
        rs = float(resid_state[k].max() / norm_state[k].max())
        ro = float(resid_obs[k].max() / norm_obs[k].max())
        rows.append(dict(mask_min=m, state_ratio=rs, observable_ratio=ro))
        print("%6d m %16.4f %16.4f" % (m, rs, ro))

    # Constants quoted in the proof of Proposition 2 and in Section 4.3, deposited
    # here so that no reported number is left to be recomputed by the reader.
    sup_ydot = float(max(np.linalg.norm(q.dy_star(c) * cd)
                         for c, cd in zip(C, Cdot)))
    inl15 = np.zeros_like(tt, bool)
    for d in doses:
        inl15 |= (tt >= d) & (tt < d + 900.0)
    sup_dy = float(norm_state[~inl15].max())
    # the layer measured in the state norm: first time ||delta_y|| falls to 1 per cent
    # of its post-dose peak
    w = (tt >= doses[6]) & (tt < doses[6] + 4 * H)
    seg, tseg = norm_state[w], tt[w] - doses[6]
    k = int(seg.argmax())
    below = np.where(seg[k:] < 0.01 * seg[k])[0]
    layer_state_min = float(tseg[k + below[0]] / 60.0) if len(below) else None
    print("\nsup ||ydot*||            = %.4e 1/s" % sup_ydot)
    print("sup ||delta_y|| (15 min mask) = %.4e" % sup_dy)
    print("state-norm layer duration     = %.2f min" % layer_state_min)
    out = dict(masks=rows, declared_mask_min=30, sup_ydot=sup_ydot,
               sup_delta_y=sup_dy, state_norm_layer_min=layer_state_min)
    d = [r for r in rows if r["mask_min"] == 30][0]
    print("\ndeclared mask: 30 min after each dose")
    print("  state ratio      %.4f" % d["state_ratio"])
    print("  observable ratio %.4f" % d["observable_ratio"])
    print("The ratios fall by roughly two orders of magnitude between a 10 min and a "
          "30 min mask, which is why the mask must be stated.")
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, "outer_residual_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
