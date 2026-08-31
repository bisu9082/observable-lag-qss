"""
dichotomy_check.py — verify the exponential dichotomy for the actual time-varying system.

Proposition 2 needs a bound on the transition matrix Phi(t,s) of

    ydot = A(C(t)) y + b(C(t)),

not on the frozen-coefficient exponential e^{A tau}.  Replacing one by the other is the
substantive step in a slowly-varying-systems argument, and the usual sufficient
condition for it (||Adot|| small relative to mu^2/K) is NOT satisfied here: for this
regimen ||Adot|| K / mu^2 is of order 10^3.  So the frozen-coefficient route is not
available, and we do not take it.

Instead the dichotomy is imposed as a hypothesis on Phi and verified numerically:
integrate the matrix variational equation dPhi/dt = A(C(t)) Phi with Phi(s,s) = I over
the exposure profile, and measure

    K = sup_{t >= s} ||Phi(t,s)|| e^{mu (t - s)} .

Writes dichotomy_check.json.
"""
import os
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qss_core as q

H = 3600.0


def transition_growth(Cf, s0, horizon, mu, n=800):
    """sup over t of ||Phi(t,s0)|| e^{mu (t-s0)}.

    Integrating Phi and multiplying by e^{mu t} afterwards is numerically wrong: ||Phi||
    decays by e^{-36} over a two-hour window, so it falls below the integrator's atol
    and the product is then round-off amplified by e^{+36}.  The shifted equation
    dPsi/dt = (A + mu I) Psi has Psi(t,s) = Phi(t,s) e^{mu (t-s)} by construction and
    carries no cancellation, so it is what we integrate.
    """
    I = np.eye(4)

    def rhs(t, Y):
        A, _ = q.A_b(Cf(t))
        return ((A + mu * I) @ Y.reshape(4, 4)).ravel()
    te = np.linspace(s0, s0 + horizon, n)
    sol = solve_ivp(rhs, (s0, s0 + horizon), I.ravel(), method="Radau",
                    rtol=1e-10, atol=1e-13, t_eval=te)
    if not sol.success:
        raise RuntimeError(sol.message)
    g = [np.linalg.norm(sol.y[:, k].reshape(4, 4), 2) for k in range(len(te))]
    k = int(np.argmax(g))
    return float(g[k]), float((te[k] - s0) / 60.0)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    Cf = q.bolus_profile()

    # mu over the concentrations the regimen traverses, at the reference bias
    C_trav = np.linspace(47.5, 190.7, 40)
    mu = min(min(-e for e in np.linalg.eigvals(q.A_b(c)[0]).real if e < 0)
             for c in C_trav)

    # start points spread across a steady-state cycle, each followed for 2 h
    starts = 24 * H + np.linspace(0.0, 4 * H, 41)[:-1]      # 40 start points
    grown = [transition_growth(Cf, s0, 2 * H, mu) for s0 in starts]
    K = max(g for g, _ in grown)
    at = grown[int(np.argmax([g for g, _ in grown]))][1]

    # how badly does the frozen-coefficient shortcut fail its usual sufficient condition?
    dA, _ = q.dA_db()
    kel = np.log(2) / (2 * H)
    Adot = max(np.linalg.norm(dA * kel * Cf(t), 2)
               for t in np.linspace(24 * H, 28 * H, 2000))
    print("mu (traversed range, reference bias) = %.4e 1/s   ->  1/mu = %.2f min"
          % (mu, 1 / mu / 60))
    print("K  (true transition matrix)          = %.3f   ->  K/mu = %.1f min"
          "   (attained at tau = %.0f min, 40 start points)" % (K, K / mu / 60, at))
    print("||Adot|| K / mu^2                    = %.3e   (frozen-coefficient condition"
          " would need this << 1)" % (Adot * K / mu ** 2))
    # how close is the frozen-coefficient exponential in practice?
    Kfroz = max(max(np.linalg.norm(__import__("scipy.linalg", fromlist=["expm"]).expm(
        q.A_b(c)[0] * t), 2) * np.exp(mu * t)
        for t in np.logspace(-2, np.log10(7200), 400)) for c in C_trav[::8])
    print("K  (frozen-coefficient exponential)  = %.3f   -> agrees to %.1f%%"
          % (Kfroz, 100 * abs(Kfroz - K) / K))
    json.dump(dict(mu=float(mu), K=float(K), K_attained_min=float(at),
                   K_over_mu_min=float(K / mu / 60), K_frozen=float(Kfroz),
                   Adot_norm=float(Adot),
                   frozen_condition=float(Adot * K / mu ** 2)),
              open(os.path.join(here, "dichotomy_check.json"), "w"), indent=1)
