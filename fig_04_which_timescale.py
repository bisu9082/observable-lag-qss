"""
Figure 4 — Which timescale should be compared with the exposure?
A  the observable lag tau_obs against the slowest eigen-time, across concentration,
   with an independent regression check that tau_obs is the lag actually realised
B  realised error against the two candidate criteria, swept over a slow internal mode
C  why both over-reject: the slow variable freezes instead of tracking its QSS value

Data: lag_regression.py, criterion_consistency.py and freeze_check.py.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qss_core as q

RED, ORA, TEA, BLU = "#C94F4A", "#E8943A", "#4AACB0", "#5B8DB8"
INK, GREY = "#2B2B2B", "#8A8A8A"
LAB, AX, TK, TXT = 30, 21, 17, 16
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.4})

HERE = os.path.dirname(os.path.abspath(__file__))
H, TEXP = 3600.0, 240.0

fig = plt.figure(figsize=(22, 7.4), dpi=200)
gs = fig.add_gridspec(1, 3, wspace=0.32, left=0.055, right=0.985,
                      top=0.83, bottom=0.145)
axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))


def panel_label(ax, s):
    ax.text(-0.165, 1.16, s, transform=ax.transAxes, fontsize=LAB,
            fontweight="bold", va="top", ha="left", color=INK)


def style(ax):
    ax.tick_params(labelsize=TK, length=6, width=1.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# =============================================================== PANEL A ======
def L_of(C):
    A, _ = q.A_b(C)
    return q.dS_G(q.y_star(C)[0]) * np.linalg.solve(A, q.dy_star(C))[0] / q.S_ref(C)


def gprime(C, h=1e-6):
    return (q.g_map(C * (1 + h)) - q.g_map(C * (1 - h))) / (2 * C * h)


Cs = np.logspace(-2, 3, 240)
t_slow = np.array([q.tau_rec(c) for c in Cs])
t_obs = np.array([abs(L_of(c) / gprime(c)) / 60 for c in Cs])

axA.semilogx(Cs, t_slow, color=BLU, lw=3.4, zorder=5,
             label=r"slowest eigen-time  $\tau_{\rm slow}=1/|{\rm Re}\,\lambda_{\max}|$")
axA.semilogx(Cs, t_obs, color=RED, lw=3.8, zorder=6,
             label=r"observable lag of $T$:  $\tau_{\rm obs}=L(C)/g'(C)$")
axA.plot(72.3, 6.13, "*", ms=26, mfc=ORA, mec="white", mew=2.0, zorder=9,
         ls="none",
         label="independent check: regress $T-g$ on $\\dot{g}$")

axA.fill_between(Cs, t_slow, t_obs, color=RED, alpha=0.10, zorder=1)
axA.annotate(f"the lag is about {np.median(t_obs/t_slow):.1f}" r"$\times$ the"
             "\n" "eigen-time over most of the range",
             xy=(20, 4.6), xytext=(22, 11.5), fontsize=TXT - 2, color=RED,
             ha="center", va="center", linespacing=1.35,
             arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6,
                             connectionstyle="arc3,rad=0.25", mutation_scale=18))

axA.set_xlim(1e-2, 1e3); axA.set_ylim(0, 27)
axA.set_yticks([0, 4, 8, 12, 16])
axA.spines["left"].set_bounds(0, 16)
axA.set_xlabel(r"concentration  $C$  (nM)", fontsize=AX)
axA.set_ylabel("timescale  (min)", fontsize=AX)
leg = axA.legend(fontsize=TXT - 2, loc="upper left", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=1.8, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)
style(axA); panel_label(axA, "A")

# =============================================================== PANEL B ======
cc = json.load(open(os.path.join(HERE, "criterion_consistency.json")))
cases = cc["cases"]
fam = np.array([c["family"] for c in cases])
e_slow = np.array([c["eps_slow"] for c in cases])
e_obs = np.array([c["eps_obs"] for c in cases])
rel = np.array([c["realised"] for c in cases])
dr = fam == "down-regulation"

lo, hi = 1.5e-3, 8e0
axB.plot([lo, hi], [lo, hi], ls="--", lw=1.8, color=INK, zorder=3,
         label="perfect predictor")
axB.loglog(e_slow[dr], rel[dr], "o", ms=11, mfc="white", mec=BLU, mew=2.6, zorder=5,
           label=r"$\varepsilon_{\rm slow}=\tau_{\rm slow}/\tau_{\rm exp}$")
axB.loglog(e_obs[dr], rel[dr], "s", ms=11, mfc="white", mec=RED, mew=2.6, zorder=6,
           label=r"$\varepsilon_{\rm obs}=\tau_{\rm obs}/\tau_{\rm exp}$")
axB.plot(e_slow[~dr], rel[~dr], "o", ms=12, mfc=BLU, mec="white", mew=2.0,
         zorder=7, ls="none")
axB.plot(e_obs[~dr], rel[~dr], "s", ms=12, mfc=RED, mec="white", mew=2.0,
         zorder=8, ls="none", label="five-state family (filled)")
axB.axvspan(lo, 0.1, color=TEA, alpha=0.10, zorder=0, lw=0)
axB.text(0.095, 7.5e-3, "condition (A) domain", fontsize=TXT - 4, color="#2E8085",
         ha="right", va="bottom")

axB.annotate("slower internal mode", xy=(e_obs[dr][-1], rel[dr][-1]),
             xytext=(e_obs[dr][2], rel[dr][-1] * 1.6), fontsize=TXT - 2, color=GREY,
             ha="left", va="center",
             arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6,
                             connectionstyle="arc3,rad=-0.2", mutation_scale=18))

axB.set_xlim(lo, hi); axB.set_ylim(6e-3, 3e1)
axB.set_yticks([1e-2, 1e-1])
axB.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axB.spines["left"].set_bounds(1e-2, 1e-1)
axB.set_xlabel("value reported by the criterion", fontsize=AX)
axB.set_ylabel("realised relative error", fontsize=AX)
leg = axB.legend(fontsize=TXT - 3, loc="upper left",
                 bbox_to_anchor=(0.015, 0.79), frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.5,
                 handlelength=1.6, labelspacing=0.4)
leg.get_frame().set_linewidth(1.0)
axB.text(1.7e-3, 12.0,
         f"{len(cases)} cases, one convention throughout.\n"
         "Spread of realised error to reported value:\n"
         f"{cc['spread_slow']:.0f}" r"$\times$ for $\varepsilon_{\rm slow}$, "
         f"{cc['spread_obs']:.1f}" r"$\times$ for $\varepsilon_{\rm obs}$",
         fontsize=TXT - 3, color=INK, ha="left", va="center", linespacing=1.35)
style(axB); panel_label(axB, "B")

# =============================================================== PANEL C ======
z = np.load(os.path.join(HERE, "freeze.npz"))
t, fD, fDs = z["t"] / H, z["fD"], z["fDs"]
w = (t >= 24) & (t <= 28)
base = fDs[w].mean()
axC.plot(t[w], (fDs[w] - base) * 1e4, color=RED, lw=3.4, zorder=6,
         label=r"what QSS requires:  $y_D^*(C(t))$")
axC.plot(t[w], (fD[w] - base) * 1e4, color=INK, lw=3.4, zorder=7,
         label=r"what the ODE does:  $f_D(t)$")

trk = 100 * np.ptp(fD[w]) / np.ptp(fDs[w])
axC.annotate("", xy=(24.06, (fDs[w].max() - base) * 1e4),
             xytext=(24.06, (fDs[w].min() - base) * 1e4),
             arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=2.0,
                             mutation_scale=16))
axC.text(26.0, 2.35, f"the slow pool completes only {trk:.0f}% of the excursion\n"
         "quasi-steady state would require: it is frozen, not fast",
         fontsize=TXT - 1, color=INK, ha="center", va="center", linespacing=1.35)

axC.set_xlim(24, 28); axC.set_ylim(-1.75, 3.1)
axC.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
axC.spines["left"].set_bounds(-1.5, 1.0)
axC.set_xticks([24, 25, 26, 27, 28])
axC.set_xlabel("time (h)", fontsize=AX)
axC.set_ylabel(r"down-regulated pool, deviation ($\times10^{-4}$)", fontsize=AX)
leg = axC.legend(fontsize=TXT - 2, loc="lower left", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=1.8, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)
style(axC); panel_label(axC, "C")

fig.savefig(os.path.join(HERE, "fig_04_which_timescale.png"), dpi=200,
            facecolor="white", bbox_inches="tight", pad_inches=0.28)
print("saved fig_04_which_timescale.png")
print(f"  tau_obs/tau_slow median {np.median(t_obs/t_slow):.2f}"
      f"  (range {np.min(t_obs/t_slow):.2f}-{np.max(t_obs/t_slow):.2f})")
print(f"  predictive-ratio spread over {len(cases)} cases: "
      f"eps_slow {cc['spread_slow']:.1f}x  eps_obs {cc['spread_obs']:.2f}x")
if cc.get("in_domain"):
    d = cc["in_domain"]
    print(f"  within condition (A) ({d['n']} cases): "
          f"eps_slow {d['spread_slow']:.1f}x  eps_obs {d['spread_obs']:.2f}x")
print(f"  slow pool tracking over 24-28 h: {trk:.1f}%")
