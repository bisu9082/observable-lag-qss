"""
Figure 2 — Does the algebraic map track the full system under repeated bolus dosing?
A  the q4h exposure C(t) over 72 h (piecewise-continuous, jumps at each dose)
B  one steady-state interval: full ODE observable T(t) against the reduction g(C(t))
C  the error |T - g| over the whole window, separated into outer region and layers

All curves come from integrating qss_core; nothing is drawn by hand.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qss_core as q

RED, ORA, TEA, BLU = "#C94F4A", "#E8943A", "#4AACB0", "#5B8DB8"
INK, GREY = "#2B2B2B", "#8A8A8A"
LAB, AX, TK, TXT = 30, 21, 17, 16
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.4})

H = 3600.0
TLAY = 380.0                       # layer duration to 1% of peak, s (= 6.3 min)
DOSES = np.arange(18) * 4 * H
Cfun = q.bolus_profile()

# ---- integrate once, with a grid refined just after every dose ---------------
seg = [np.linspace(0, 72 * H, 40001)]
for d in DOSES:
    seg.append(d + np.logspace(-3, np.log10(600.0), 900))
t_eval = np.unique(np.concatenate(seg))
t_eval = t_eval[t_eval <= 72 * H]
tt, C, T, Y = q.integrate(Cfun, [0, 72 * H], t_eval)
g = np.array([q.g_map(c) for c in C])
res = np.abs(T - g)
th = tt / H

inlayer = np.zeros_like(tt, dtype=bool)
for d in DOSES:
    inlayer |= (tt >= d) & (tt < d + TLAY)
ss = tt > 12 * H                                     # steady-state window
rng = T[ss].max() - T[ss].min()
out_max = res[ss & ~inlayer].max()
lay_max = res[ss].max()

fig = plt.figure(figsize=(22, 7.4), dpi=200)
gs = fig.add_gridspec(1, 3, wspace=0.30, left=0.055, right=0.985,
                      top=0.83, bottom=0.145)
axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))


def panel_label(ax, s):
    ax.text(-0.155, 1.16, s, transform=ax.transAxes, fontsize=LAB,
            fontweight="bold", va="top", ha="left", color=INK)


def style(ax):
    ax.tick_params(labelsize=TK, length=6, width=1.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# =============================================================== PANEL A ======
axA.axvspan(24, 28, color=BLU, alpha=0.16, zorder=0)
axA.plot(th, C, color=ORA, lw=2.4, zorder=5)
axA.plot(DOSES / H, np.full(18, 212.0), marker="v", ls="none", ms=9,
         mfc=INK, mec="none", zorder=6)
axA.text(1.2, 224, "bolus doses (q4h)", fontsize=TXT - 2, color=INK,
         ha="left", va="bottom")
axA.text(26.2, 20, "interval\nshown in B", fontsize=TXT - 1, color="#3E6E96",
         ha="center", va="bottom", linespacing=1.3)

Cm, Cp = Cfun(24 * H - 1e-6), Cfun(24 * H + 1e-6)
axA.annotate(rf"every dose is a jump  $C^-\!=\!{Cm:.0f}\to C^+\!=\!{Cp:.0f}$ nM;"
             "\nthe state cannot follow it instantaneously",
             xy=(24, Cp), xytext=(43, 352), fontsize=TXT - 2, color=INK,
             ha="center", va="center", linespacing=1.35,
             arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6,
                             connectionstyle="arc3,rad=0.28", mutation_scale=20),
             bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GREY, lw=1.0))

axA.set_xlim(0, 72); axA.set_ylim(0, 420)
axA.set_yticks([0, 50, 100, 150, 200])
axA.spines["left"].set_bounds(0, 200)
axA.set_xticks(np.arange(0, 73, 12))
axA.set_xlabel("time (h)", fontsize=AX)
axA.set_ylabel(r"exposure  $C(t)$  (nM)", fontsize=AX)
style(axA); panel_label(axA, "A")

# =============================================================== PANEL B ======
w = (th >= 24) & (th <= 28)
axB.axvspan(24, 24 + TLAY / H, color=RED, alpha=0.16, zorder=0)
axB.plot(th[w], T[w], color=INK, lw=3.4, zorder=6, label=r"full ODE:  $T(t)$")
axB.plot(th[w], g[w], color=RED, lw=3.0, ls=(0, (5, 3)), zorder=7,
         label=r"reduction:  $g\,(C(t))$")

axB.set_xlim(24, 28)
ylo, yhi = T[w].min(), T[w].max()
pad = 0.22 * (yhi - ylo)
axB.set_ylim(ylo - pad, yhi + 2.6 * pad)
axB.axhline(yhi + 0.35 * pad, lw=0)                  # keeps headroom explicit
axB.annotate(rf"boundary layer,  $\tau_{{\rm layer}}\!\approx\!{TLAY/60:.1f}$ min:"
             "\n" rf"this dip alone is {100*lay_max/rng:.0f}% of the variation in $T$",
             xy=(24 + 0.5 * TLAY / H, ylo + 0.30 * (yhi - ylo)),
             xytext=(24.72, ylo + 0.17 * (yhi - ylo)), fontsize=TXT - 2,
             color=RED, ha="left", va="center", linespacing=1.35,
             arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6,
                             connectionstyle="arc3,rad=-0.25", mutation_scale=20))
axB.text(26.0, ylo + 0.62 * (yhi - ylo),
         "outside the layer the two curves differ\n"
         f"by at most {100*out_max/rng:.1f}% of the observable range",
         fontsize=TXT - 1, color=INK, ha="center", va="center", linespacing=1.35)

axB.set_xticks([24, 25, 26, 27, 28])
axB.set_xlabel("time (h)", fontsize=AX)
axB.set_ylabel(r"observable  $T$", fontsize=AX)
axB.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
leg = axB.legend(fontsize=TXT - 1, loc="upper left", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.6,
                 handlelength=2.1, labelspacing=0.5)
leg.get_frame().set_linewidth(1.0)
style(axB); panel_label(axB, "B")

# =============================================================== PANEL C ======
axC.axvspan(0, 12, color=GREY, alpha=0.16, zorder=0, lw=0)
for d in DOSES:
    axC.axvspan(d / H, (d + TLAY) / H, color=RED, alpha=0.20, zorder=1, lw=0)
axC.semilogy(th, res, color=INK, lw=1.5, zorder=5)

axC.axhline(lay_max, color=RED, lw=2.0, ls="--", zorder=6,
            label=f"peak inside layers  ({100*lay_max/rng:.0f}% of range)")
axC.axhline(out_max, color=TEA, lw=2.0, ls="--", zorder=6,
            label=f"peak in outer region  ({100*out_max/rng:.1f}% of range)")
axC.text(2.0, 2.2e-2, "grey band = start-up, excluded from the statistics",
         fontsize=TXT - 2, color="#6E6E6E", ha="left", va="center",
         style="italic")
axC.text(2.0, 5.0e-3, f"the two regimes differ by {lay_max/out_max:.0f}" r"$\times$",
         fontsize=TXT, color=INK, ha="left", va="center", fontweight="bold")

axC.set_xlim(0, 72); axC.set_ylim(1e-8, 2e1)
axC.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
axC.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axC.spines["left"].set_bounds(1e-7, 1e-3)
leg = axC.legend(fontsize=TXT - 2, loc="upper left", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=2.1, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)
axC.set_xticks(np.arange(0, 73, 12))
axC.set_xlabel("time (h)", fontsize=AX)
axC.set_ylabel(r"reduction error  $|T-g|$", fontsize=AX)
style(axC); panel_label(axC, "C")

fig.savefig("fig_02_tracking.png", dpi=200, facecolor="white",
            bbox_inches="tight", pad_inches=0.28)
print("saved fig_02_tracking.png")
print(f"  T range (steady state) {rng:.4e}")
print(f"  outer max |T-g| {out_max:.4e}  -> {100*out_max/rng:.2f}% of range")
print(f"  layer max |T-g| {lay_max:.4e}  -> {100*lay_max/rng:.1f}% of range")
print(f"  ratio {lay_max/out_max:.1f}x ;  C jump {Cm:.2f} -> {Cp:.2f} nM")
