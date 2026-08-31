"""
negative_control.py — a receptor module for which the QSS reduction correctly FAILS.

Biological motivation (omitted from the five-state scheme): agonist-driven receptor
down-regulation.  A fraction of internalised receptor is sorted away from the fast
recycling route into a slowly-recovering pool (lysosomal sorting / transcriptional
replacement), with a characteristic time of hours.  Conservation is retained:
    f_free = 1 - (f_L + f_LP + f_LPb + f_i + f_D)
Transitions added:   f_i --k_down--> f_D --k_up--> f_free
Setting k_down = k_up = 0 recovers the baseline five-state module exactly.
"""
import numpy as np
from scipy.integrate import solve_ivp
import qss_core as q


def A_b6(C, k_down, k_up, tau_bias=0.0, th=q.THETA, lg=q.LIG):
    kpe = th["k_p"] * q.sigmoid(tau_bias); a = lg["k_on"] * C
    A = np.zeros((5, 5)); b = np.zeros(5)
    # f_L : gains from free pool (which now also excludes f_D)
    A[0, :] = [-(a + lg["k_off"] + kpe), th["k_dp"] - a, -a, -a, -a]; b[0] = a
    A[1, :4] = [kpe, -(th["k_dp"] + th["k_beta"] * th["c_beta"]), th["k_mbeta"], 0.0]
    A[2, :4] = [0.0, th["k_beta"] * th["c_beta"], -(th["k_mbeta"] + th["k_e"]), 0.0]
    A[3, :4] = [0.0, 0.0, th["k_e"], -(th["k_r"] + k_down)]
    A[4, 3] = k_down; A[4, 4] = -k_up
    return A, b


def tau_rec6(C, k_down, k_up, tau_bias=0.0):
    ev = np.linalg.eigvals(A_b6(C, k_down, k_up, tau_bias)[0]).real
    return max(-1.0 / e for e in ev if e < 0) / 60.0


def y_star6(C, k_down, k_up, tau_bias=0.0):
    A, b = A_b6(C, k_down, k_up, tau_bias); return np.linalg.solve(-A, b)


def g_map6(C, k_down, k_up, tau_bias=0.0):
    return 1.0 - q.S_G(y_star6(C, k_down, k_up, tau_bias)[0]) / q.S_ref(C)


def integrate6(Cfun, t_span, t_eval, k_down, k_up, tau_bias=0.0):
    y0 = y_star6(Cfun(t_span[0]), k_down, k_up, tau_bias)
    f = lambda t, y: A_b6(Cfun(t), k_down, k_up, tau_bias)[0] @ y + A_b6(Cfun(t), k_down, k_up, tau_bias)[1]
    s = solve_ivp(f, t_span, y0, method="Radau", rtol=1e-10, atol=1e-12, t_eval=t_eval)
    C = np.array([Cfun(t) for t in s.t])
    T = 1.0 - q.S_G(s.y[0]) / np.array([q.S_ref(c) for c in C])
    return s.t, C, T, s.y
