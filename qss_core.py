"""
qss_core.py — five-state muOR desensitization module: affine form, QSS manifold,
derived outer-region error, derived boundary layer.  No hard-coded curves.
Every figure in the manuscript is produced by integrating this system.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

# fixed cell-type parameters (HEK293 baseline)
THETA = dict(k_p=0.015, k_dp=0.010, k_beta=1.00, k_mbeta=0.05,
             k_e=0.003, k_r=0.001, c_beta=5.0)
LIG = dict(k_on=0.1, k_off=0.05, E_max=0.9, K_half=0.5)

sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))


def A_b(C, tau_bias=0.0, th=THETA, lg=LIG):
    """Affine form  y' = A(C) y + b(C),  y = (f_L, f_LP, f_LPb, f_i)."""
    kpe = th["k_p"] * sigmoid(tau_bias)
    a = lg["k_on"] * C
    A = np.array([
        [-(a + lg["k_off"] + kpe), th["k_dp"] - a, -a, -a],
        [kpe, -(th["k_dp"] + th["k_beta"] * th["c_beta"]), th["k_mbeta"], 0.0],
        [0.0, th["k_beta"] * th["c_beta"], -(th["k_mbeta"] + th["k_e"]), 0.0],
        [0.0, 0.0, th["k_e"], -th["k_r"]],
    ])
    b = np.array([a, 0.0, 0.0, 0.0])
    return A, b


def dA_db(th=THETA, lg=LIG):
    dA = np.zeros((4, 4)); dA[0, :] = -lg["k_on"]
    return dA, np.array([lg["k_on"], 0.0, 0.0, 0.0])


def y_star(C, tau_bias=0.0, **kw):
    A, b = A_b(C, tau_bias, **kw); return np.linalg.solve(-A, b)


def dy_star(C, tau_bias=0.0, **kw):
    A, b = A_b(C, tau_bias, **kw); dA, db = dA_db()
    ys = np.linalg.solve(-A, b)
    return np.linalg.solve(-A, dA @ ys + db)


def tau_rec(C, tau_bias=0.0, **kw):
    """Slowest relaxation time (min). A is exact, not a linearisation."""
    ev = np.linalg.eigvals(A_b(C, tau_bias, **kw)[0]).real
    return max(-1.0 / e for e in ev if e < 0) / 60.0


def S_ref(C, lg=LIG):
    fn = C / (C + lg["k_off"] / lg["k_on"])
    return lg["E_max"] * fn / (fn + lg["K_half"])


def S_G(fL, lg=LIG):
    return lg["E_max"] * fL / (fL + lg["K_half"])


def dS_G(fL, lg=LIG):
    return lg["E_max"] * lg["K_half"] / (fL + lg["K_half"]) ** 2


def g_map(C, tau_bias=0.0, **kw):
    """Algebraic exposure-response map (QSS reduction)."""
    return 1.0 - S_G(y_star(C, tau_bias, **kw)[0]) / S_ref(C)


def integrate(Cfun, t_span, t_eval, tau_bias=0.0, y0=None,
              rtol=1e-10, atol=1e-12, **kw):
    if y0 is None:
        y0 = y_star(Cfun(t_span[0]), tau_bias, **kw)
    f = lambda t, y: A_b(Cfun(t), tau_bias, **kw)[0] @ y + A_b(Cfun(t), tau_bias, **kw)[1]
    s = solve_ivp(f, t_span, y0, method="Radau", rtol=rtol, atol=atol, t_eval=t_eval)
    if not s.success:
        raise RuntimeError(s.message)
    C = np.array([Cfun(t) for t in s.t])
    T = 1.0 - S_G(s.y[0]) / np.array([S_ref(c) for c in C])
    return s.t, C, T, s.y


def outer_error_predicted(C, Cdot, tau_bias=0.0, **kw):
    """DERIVED first-order error:  dy = -A^-1 (dy*/dC) Cdot ;  dT = -S_G'(y1*) dy1 / S_ref."""
    A, _ = A_b(C, tau_bias, **kw)
    dy = np.linalg.solve(-A, dy_star(C, tau_bias, **kw) * Cdot)
    return abs(dS_G(y_star(C, tau_bias, **kw)[0]) * dy[0] / S_ref(C))


def layer_predicted(C_minus, C_plus, t_grid, tau_bias=0.0, **kw):
    """DERIVED boundary layer: dy(t) = exp(A(C+) t) dy(0), dy(0) = y*(C-) - y*(C+)."""
    Ap, _ = A_b(C_plus, tau_bias, **kw)
    dy0 = y_star(C_minus, tau_bias, **kw) - y_star(C_plus, tau_bias, **kw)
    fLs = y_star(C_plus, tau_bias, **kw)[0]
    return np.array([abs(dS_G(fLs) * (expm(Ap * t) @ dy0)[0] / S_ref(C_plus)) for t in t_grid])


def bolus_profile(C0=143.0, t_half_h=2.0, interval_h=4.0, n=18):
    kel = np.log(2) / (t_half_h * 3600.0); td = np.arange(n) * interval_h * 3600.0
    def C(t):
        m = td <= t
        return float(np.sum(C0 * np.exp(-kel * (t - td[m])))) if m.any() else 0.0
    return C
