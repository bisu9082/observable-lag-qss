"""
identifiability.py — what does the reduction actually save?

An earlier draft claimed the reduction removes four parameters the enclosing data
cannot identify.  That claim is wrong on this model, and this script is what shows it:
the reduced map g(C) = 1 - S_G([-A(C)^-1 b]_1)/S_ref(C) retains every internal rate
constant, so nothing is removed by the reduction that was not already there.

What the script does compute is the honest version of the question: given the q4h
design and a realistic noise level, how many parameter combinations are constrained by
the data, with the full model and with the reduced one?  The Fisher information matrix
of the six internal rates is formed for each, and its eigenvalue spectrum reported.

Writes identifiability.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0
RATES = ["k_p", "k_dp", "k_beta", "k_mbeta", "k_e", "k_r"]
SIGMA_REL = 0.15                       # 15 per cent multiplicative assay noise


def sample_times(n=60):
    """Observation times over one steady-state day, avoiding the dose instants."""
    return np.linspace(24 * H + 120.0, 48 * H, n)


def predict_full(theta, te, Cf):
    th = dict(q.THETA); th.update(theta)
    _, _, T, _ = q.integrate(Cf, [0, te[-1]], np.unique(np.concatenate(
        [np.linspace(0, 24 * H, 3000), te])), th=th)
    return T[-len(te):]


def predict_reduced(theta, te, Cf):
    th = dict(q.THETA); th.update(theta)
    return np.array([q.g_map(Cf(t), th=th) for t in te])


def fim(predict, te, Cf, rel=1e-4):
    base = np.array([q.THETA[r] for r in RATES])
    y0 = predict({}, te, Cf)
    J = np.zeros((len(te), len(RATES)))
    for j, r in enumerate(RATES):
        hp = base[j] * rel
        yp = predict({r: base[j] + hp}, te, Cf)
        ym = predict({r: base[j] - hp}, te, Cf)
        J[:, j] = (yp - ym) / (2 * hp) * base[j]          # log-scaled sensitivity
    w = 1.0 / (SIGMA_REL * np.abs(y0))                     # multiplicative noise
    Jw = J * w[:, None]
    F = Jw.T @ Jw
    ev = np.sort(np.linalg.eigvalsh(F))[::-1]
    ev = np.clip(ev, 0.0, None)
    # A "constrained direction" needs a defensible threshold, not a numerical one:
    # eigenvalue lambda gives a log-scale standard error 1/sqrt(lambda), so a direction
    # is only constrained if that error is below, say, unity.  Report the count at
    # several thresholds so the reader can see how threshold-dependent it is.
    ranks = {f"{t:g}": int((ev / ev[0] > t).sum()) for t in
             (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)}
    return ev, ranks, J


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    Cf = q.bolus_profile()
    te = sample_times()
    out = {}
    for name, pred in (("full five-state", predict_full),
                       ("reduced algebraic", predict_reduced)):
        ev, ranks, J = fim(pred, te, Cf)
        se = 1.0 / np.sqrt(np.clip(ev, 1e-300, None))
        out[name] = dict(eigenvalues=ev.tolist(), rank_by_threshold=ranks,
                         log_scale_stderr=se.tolist())
        print("%-20s FIM eigenvalues (normalised): %s"
              % (name, "  ".join("%.1e" % x for x in ev / ev[0])))
        print("%-20s log-scale std errors:        %s"
              % ("", "  ".join("%.1e" % x for x in se)))
        print("%-20s directions above threshold:  %s" % ("", ranks))
    # relative sensitivity of the reduced map to each rate, over the traversed range
    base = np.array([q.THETA[r] for r in RATES])
    S = {}
    for j, r in enumerate(RATES):
        hp = base[j] * 1e-4
        d = [(q.g_map(c, th={**q.THETA, r: base[j] + hp})
              - q.g_map(c, th={**q.THETA, r: base[j] - hp})) / (2 * hp) * base[j]
             for c in np.linspace(47.5, 190.7, 9)]
        S[r] = float(np.mean(d))
    out["reduced_map_sensitivity"] = S
    print("\nsensitivity of g(C) to each rate (log-scaled, mean over the q4h window):")
    for r, v in S.items():
        print("   %-8s %+.3e" % (r, v))
    print("=> every rate survives into the algebraic map; the reduction removes states,"
          " not parameters")
    json.dump(out, open(os.path.join(here, "identifiability.json"), "w"), indent=1)
