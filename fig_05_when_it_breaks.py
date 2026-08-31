"""
Figure 5 — the error budget, and what a criterion is evaluated on.
A  measured mean error against the two derived terms of the budget, swept in tau_exp
B  the layer contribution alone is not enough: both terms are the same size
C  slowing recycling 100-fold barely moves the realised error, while what a criterion
   reports depends almost entirely on the range over which it is evaluated

Data from error_budget.py and sweep_kr.py.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, ORA, TEA, BLU = "#C94F4A", "#E8943A", "#4AACB0", "#5B8DB8"
INK, GREY = "#2B2B2B", "#8A8A8A"
LAB, AX, TK, TXT = 30, 21, 17, 16
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.4})

HERE = os.path.dirname(os.path.abspath(__file__))
TEXP = 240.0
VALID = 60.0          # below this the layers overlap and eq. (budget) over-predicts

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


eb = json.load(open(os.path.join(HERE, "error_budget.json")))
keys = sorted((k for k in eb if not k.startswith("_")),
              key=lambda k: eb[k]["tau_exp_min"])
te = np.array([eb[k]["tau_exp_min"] for k in keys])
meas = np.array([eb[k]["measured"] for k in keys])
lay = np.array([eb[k]["layer"] for k in keys])
out = np.array([eb[k]["outer"] for k in keys])
ratio = np.array([eb[k]["ratio"] for k in keys])
ok = te >= VALID

# =============================================================== PANEL A ======
axA.axvspan(3, VALID, color=GREY, alpha=0.16, zorder=0, lw=0)
axA.loglog(te, lay + out, "-", color=RED, lw=3.4, zorder=5,
           label=r"derived budget  $I_{\rm layer}/\tau_{\rm exp}+\langle|L\dot C|\rangle$")
axA.loglog(te[ok], meas[ok], "o", ms=12, mfc="white", mec=INK, mew=2.6, zorder=7,
           label="measured (full ODE)")
axA.loglog(te[~ok], meas[~ok], "o", ms=10, mfc="white", mec=GREY, mew=2.0,
           alpha=0.75, zorder=6, label="measured, layers overlapping")
axA.plot(TEXP, np.interp(TEXP, te, meas), "*", ms=26, mfc=ORA, mec="white",
         mew=2.0, ls="none", zorder=9, label="q4h regimen")

axA.set_xlim(3, 900); axA.set_ylim(3e-6, 6e-4)
axA.set_yticks([1e-5, 1e-4])
axA.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axA.spines["left"].set_bounds(1e-5, 1e-4)
axA.set_xlabel(r"dosing interval  $\tau_{\rm exp}$  (min)", fontsize=AX)
axA.set_ylabel(r"mean error  $\langle|T-g|\rangle$", fontsize=AX)
leg = axA.legend(fontsize=TXT - 3, loc="upper left", bbox_to_anchor=(0.015, 0.80),
                 frameon=True, framealpha=1.0, edgecolor=GREY, borderpad=0.5,
                 handlelength=1.7, labelspacing=0.4)
leg.get_frame().set_linewidth(1.0)
axA.text(3.4, 3.6e-4, "no constant is fitted: both terms come from\n"
         "Propositions 2 and 3", fontsize=TXT - 2, color=INK, ha="left",
         va="center", linespacing=1.35)
style(axA); panel_label(axA, "A")

# =============================================================== PANEL B ======
w = 0.36
x = np.arange(len(te[ok]))
axB.bar(x - w / 2, lay[ok] * 1e5, width=w, color=RED, edgecolor="white", lw=1.5,
        zorder=5, label=r"layer term  $I_{\rm layer}/\tau_{\rm exp}$")
axB.bar(x + w / 2, out[ok] * 1e5, width=w, color=BLU, edgecolor="white", lw=1.5,
        zorder=5, label=r"outer term  $\langle|L\dot C|\rangle$")
axB.plot(x, meas[ok] * 1e5, "o-", color=INK, lw=2.4, ms=10, zorder=7,
         label="measured mean error")

for xi, r in zip(x, ratio[ok]):
    axB.text(xi, 4.55, f"{r:.2f}", fontsize=TXT - 3, color=GREY, ha="center",
             va="bottom")
axB.text(-0.75, 5.35, "budget / measured", fontsize=TXT - 4, color=GREY,
         ha="left", va="bottom")

axB.set_xticks(x); axB.set_xticklabels([f"{int(v)}" for v in te[ok]], fontsize=TK)
axB.set_xlim(-0.8, len(x) - 0.2); axB.set_ylim(0, 9.5)
axB.set_yticks([0, 1, 2, 3, 4])
axB.spines["left"].set_bounds(0, 4)
axB.set_xlabel(r"dosing interval  $\tau_{\rm exp}$  (min)", fontsize=AX)
axB.set_ylabel(r"contribution to $\langle|T-g|\rangle$  ($\times10^{-5}$)", fontsize=AX)
leg = axB.legend(fontsize=TXT - 3, loc="upper left", bbox_to_anchor=(0.015, 0.99),
                 frameon=True, framealpha=1.0, edgecolor=GREY, borderpad=0.5,
                 handlelength=1.6, labelspacing=0.4)
leg.get_frame().set_linewidth(1.0)
axB.text(len(x) - 0.35, 6.4,
         f"the layer supplies {100*np.mean(lay[ok]/(lay[ok]+out[ok])):.0f}% of the "
         "budget at\nevery interval: a module constant", fontsize=TXT - 2, color=INK,
         ha="right", va="center", linespacing=1.35)
style(axB); panel_label(axB, "B")

# =============================================================== PANEL C ======
dk = json.load(open(os.path.join(HERE, "kr_sweep.json")))
ks = sorted(dk, key=lambda x: -float(x))
inv_kr = np.array([1 / float(k) / 3600 for k in ks])
e_full = np.array([dk[k]["tau_slow_full"] / TEXP for k in ks])
e_trav = np.array([dk[k]["tau_slow_trav"] / TEXP for k in ks])
e_obs = np.array([dk[k]["tau_obs_trav"] / TEXP for k in ks])
real = np.array([dk[k]["outer"] for k in ks])

axC.loglog(inv_kr, e_full, "^-", color=BLU, lw=2.8, ms=11, mfc="white", mew=2.4,
           zorder=5, label=r"$\varepsilon_{\rm slow}$, nominal $C$ and bias range")
axC.loglog(inv_kr, e_trav, "s-", color=TEA, lw=2.8, ms=10, mfc="white", mew=2.4,
           zorder=6, label=r"$\varepsilon_{\rm slow}$, range traversed")
axC.loglog(inv_kr, e_obs, "D-", color=RED, lw=2.8, ms=10, mfc="white", mew=2.4,
           zorder=7, label=r"$\varepsilon_{\rm obs}$, range traversed")
axC.loglog(inv_kr, real, "o-", color=INK, lw=3.4, ms=12, zorder=8,
           label="realised outer-region error")

axC.text(inv_kr[-1] * 0.72, np.sqrt(e_full[0] * e_full[-1]),
         f"{e_full.max()/e_full.min():.0f}" r"$\times$", fontsize=TXT, color=BLU,
         ha="right", va="center", fontweight="bold")
axC.text(inv_kr[-1] * 0.72, real[-1] * 0.55,
         f"{real.max()/real.min():.2f}" r"$\times$", fontsize=TXT, color=INK,
         ha="right", va="center", fontweight="bold")

axC.set_xlim(0.2, 45); axC.set_ylim(8e-3, 4e2)
axC.set_yticks([1e-2, 1e-1, 1e0])
axC.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axC.spines["left"].set_bounds(1e-2, 1e0)
axC.set_xlabel(r"recycling time  $1/k_r$  (h)", fontsize=AX)
axC.set_ylabel("value reported  /  error realised", fontsize=AX)
leg = axC.legend(fontsize=TXT - 4, loc="upper left", bbox_to_anchor=(0.015, 0.76),
                 frameon=True, framealpha=1.0, edgecolor=GREY, borderpad=0.5,
                 handlelength=1.9, labelspacing=0.4)
leg.get_frame().set_linewidth(1.0)
axC.text(0.22, 190, f"slowing recycling 100-fold moves the realised\n"
         f"error by {real.max()/real.min():.2f}$\\times$; what a criterion reports depends\n"
         "on the range over which it is evaluated",
         fontsize=TXT - 3, color=INK, ha="left", va="center", linespacing=1.35)
style(axC); panel_label(axC, "C")

fig.savefig(os.path.join(HERE, "fig_05_when_it_breaks.png"), dpi=200,
            facecolor="white", bbox_inches="tight", pad_inches=0.28)
print("saved fig_05_when_it_breaks.png")
print("  budget/measured over the valid range:", np.round(ratio[ok], 3))
print(f"  layer share {100*np.mean(lay[ok]/(lay[ok]+out[ok])):.1f}%")
print(f"  eps_slow(nominal) spans {e_full.max()/e_full.min():.1f}x, "
      f"realised {real.max()/real.min():.2f}x")
