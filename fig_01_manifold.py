"""
Figure 1 — Fast-slow geometry of the receptor module.
A  (f_L, f_i) phase portrait: critical manifold M = {y*(C)} + fast fibres at frozen C
B  modal relaxation times vs concentration, against the exposure timescale
C  the algebraic reduction g(C) and the concentration window realised by q4h dosing

Every curve is produced by integrating / diagonalising qss_core.  Nothing is sketched.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from scipy.integrate import solve_ivp
import qss_core as q

# ----- style -----------------------------------------------------------------
RED, ORA, TEA, BLU = "#C94F4A", "#E8943A", "#4AACB0", "#5B8DB8"
INK, GREY = "#2B2B2B", "#8A8A8A"
LAB, AX, TK, TXT = 30, 21, 17, 16
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.4,
                     "xtick.direction": "out", "ytick.direction": "out"})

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
Cs = np.logspace(-2.3, 3, 400)
M = np.array([q.y_star(c) for c in Cs])            # critical manifold

# fast fibres: freeze C at the bolus peak, start from admissible off-manifold states
CF = 143.0
A, b = q.A_b(CF)
for k, y0 in enumerate([np.array([0.004, 0.0, 0.0, 0.05]),
                        np.array([0.004, 0.0, 0.0, 0.55]),
                        np.array([0.300, 0.0, 0.0, 0.05])]):
    s = solve_ivp(lambda t, y: A @ y + b, [0, 9000], y0, method="Radau",
                  rtol=1e-11, atol=1e-14, dense_output=True)
    Y = s.sol(np.linspace(0, 9000, 6000))
    axA.plot(Y[0], Y[3], color=BLU, lw=2.2, alpha=0.92, zorder=4,
             label=(r"fast fibres ($C$ frozen at 143 nM)" if k == 0 else None))
    axA.plot(Y[0, 0], Y[3, 0], "o", ms=8.5, mfc="white", mec=BLU, mew=2.2,
             zorder=7, ls="none",
             label=("off-manifold initial states" if k == 0 else None))
    d = np.cumsum(np.hypot(np.diff(np.log10(Y[0])), np.diff(Y[3] * 3)))
    for frac in (0.22, 0.86):
        j = int(np.searchsorted(d, frac * d[-1]))
        axA.add_patch(FancyArrowPatch((Y[0, j], Y[3, j]),
                                      (Y[0, j + 3], Y[3, j + 3]),
                                      arrowstyle="-|>", mutation_scale=24,
                                      lw=0, color=BLU, zorder=8))

axA.plot(M[:, 0], M[:, 3], color=RED, lw=5.0, zorder=6, solid_capstyle="round",
         label=r"critical manifold  $\mathcal{M}=\{y^*(C)\}$")
p = q.y_star(CF)
axA.plot(p[0], p[3], "o", ms=14, mfc=BLU, mec="white", mew=2.2, zorder=9,
         ls="none", label=r"$y^*(143\;$nM$)$")

# reduced (Fenichel) slow flow on M: tangent direction is dy*/dC, computed
for c in (0.05, 0.25, 1.2):
    p0, p1 = q.y_star(c), q.y_star(c * 1.22)
    axA.add_patch(FancyArrowPatch((p0[0], p0[3]), (p1[0], p1[3]),
                                  arrowstyle="-|>", mutation_scale=30, lw=0,
                                  color=INK, zorder=11))
axA.plot([], [], color=INK, lw=2.2, marker=">", ms=8,
         label=r"reduced slow flow  $\dot{y}=\frac{dy^*}{dC}\dot{C}$")

# concentration ticks, labelled on the empty left side
for c, dy in [(0.03, -0.030), (0.3, 0.0), (3.0, -0.008)]:
    pt = q.y_star(c)
    axA.plot(pt[0], pt[3], "o", ms=7, mfc="white", mec=RED, mew=2.2, zorder=10)
    axA.text(pt[0] * 0.68, pt[3] + dy, rf"$C={c:g}$", fontsize=TXT - 1,
             color=RED, ha="right", va="center", zorder=10)

axA.set_xscale("log")
axA.set_xlim(2.2e-3, 2.6)
axA.set_ylim(-0.03, 1.26)
axA.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axA.spines["left"].set_bounds(0.0, 0.8)
axA.set_xlabel(r"ligand-bound active receptor  $f_L$", fontsize=AX)
axA.set_ylabel(r"internalised receptor  $f_i$", fontsize=AX)
h, l = axA.get_legend_handles_labels()
o = [2, 4, 0, 1, 3]
leg = axA.legend([h[i] for i in o], [l[i] for i in o], fontsize=TXT - 1,
                 loc="upper left", frameon=True, framealpha=1.0,
                 edgecolor=GREY, borderpad=0.65, handlelength=1.9,
                 labelspacing=0.5, handletextpad=0.7)
leg.get_frame().set_linewidth(1.0)
style(axA); panel_label(axA, "A")

# =============================================================== PANEL B ======
Cg = np.logspace(-2, 3, 300)
TAU = np.zeros((len(Cg), 4))
for i, c in enumerate(Cg):
    ev = np.linalg.eigvals(q.A_b(c)[0]).real
    TAU[i] = np.sort(-1.0 / ev)[::-1] / 60.0        # minutes, slowest first

TEXP = 240.0                                        # q4h dosing interval, min
mu_inv = 16.15                                      # 1/mu, worst case over C, tau_bias

# the shaded band IS the spectral gap: every internal mode lies below it,
# the exposure lies above it
axB.axhspan(mu_inv, TEXP, color=ORA, alpha=0.16, zorder=0)
axB.axhline(TEXP, color=INK, lw=2.2, ls="--", zorder=4)
axB.axhline(mu_inv, color=RED, lw=1.8, ls=":", zorder=4)

cols = [BLU, TEA, RED, ORA]                         # fastest ... slowest
names = [r"$\tau_4$ (fastest)", r"$\tau_3$", r"$\tau_1$ (slowest)", r"$\tau_2$"]
styles = ["-", "-", "-", (0, (5, 4))]
lws = [3.2, 3.2, 4.0, 2.4]
for k, col, nm, st, lw in zip([3, 2, 0, 1], cols, names, styles, lws):
    axB.plot(Cg, TAU[:, k], color=col, lw=lw, ls=st, label=nm,
             zorder=5 + (3 - k))
# where are tau_1, tau_2 a complex pair?  computed, not asserted
_cxg = np.logspace(-2.5, 3, 4000)
_cx = np.array([np.any(np.abs(np.linalg.eigvals(q.A_b(c)[0]).imag) > 1e-12)
                for c in _cxg])
CX_LO, CX_HI = _cxg[_cx][0], _cxg[_cx][-1]
axB.axvspan(CX_LO, CX_HI, color=TEA, alpha=0.10, zorder=0, lw=0)
axB.text(0.72, 0.55, r"$\tau_1,\tau_2$ a complex pair",
         fontsize=TXT - 3, color="#2E8085", ha="center", va="center", style="italic")

axB.text(1.15e-2, TEXP * 1.55, r"$\tau_{\rm exp}=240$ min  (q4h dosing)",
         fontsize=TXT - 1, color=INK, va="bottom")
axB.text(9.2e2, 7.2, rf"$1/\mu = {mu_inv:.1f}$ min  (worst case over $C$, bias)",
         fontsize=TXT - 2, color=RED, ha="right", va="center")
axB.text(0.55, 85, "spectral gap\n" r"$\varepsilon = 1/(\mu\,\tau_{\rm exp}) = 0.067$",
         fontsize=TXT - 1, color="#B06A18", ha="center", va="center",
         linespacing=1.35, fontweight="bold")

axB.set_xscale("log"); axB.set_yscale("log")
axB.set_xlim(1e-2, 1e3); axB.set_ylim(1e-4, 3e3)
axB.set_xlabel(r"concentration  $C$  (nM)", fontsize=AX)
axB.set_ylabel(r"relaxation time  $-1/{\rm Re}\,\lambda_k$  (min)", fontsize=AX)
h, l = axB.get_legend_handles_labels()
o = [2, 3, 1, 0]                                    # tau_1, tau_2, tau_3, tau_4
h, l = [h[i] for i in o], [l[i] for i in o]
leg = axB.legend(h, l, fontsize=TXT - 1, loc="lower left",
                 frameon=True, ncol=2, framealpha=0.96, edgecolor=GREY,
                 columnspacing=1.1, handlelength=1.5, labelspacing=0.35)
leg.get_frame().set_linewidth(1.0)
style(axB); panel_label(axB, "B")

# =============================================================== PANEL C ======
Cc = np.logspace(-2.3, 3, 500)
gg = np.array([q.g_map(c) for c in Cc])

Cfun = q.bolus_profile()
tt = np.linspace(12 * 3600, 72 * 3600, 60000)
Ct = np.array([Cfun(t) for t in tt])
lo, hi = Ct.min(), Ct.max()
axC.axvspan(lo, hi, color=ORA, alpha=0.22, zorder=1)
axC.axvline(lo, color=ORA, lw=1.5, zorder=2)
axC.axvline(hi, color=ORA, lw=1.5, zorder=2)

Kd = q.LIG["k_off"] / q.LIG["k_on"]
axC.axvline(Kd, color=TEA, lw=2.0, ls="--", zorder=3)
axC.text(Kd * 0.78, 0.055, rf"$K_d = k_{{\rm off}}/k_{{\rm on}} = {Kd:g}$ nM",
         fontsize=TXT - 1, color="#2E8085", ha="right", va="bottom",
         rotation=90, zorder=8)

axC.plot(Cc, gg, color=RED, lw=4.5, zorder=6, solid_capstyle="round")
for c in (lo, hi):
    axC.plot(c, q.g_map(c), "o", ms=11, mfc=ORA, mec="white", mew=2.0, zorder=9)

axC.text(np.sqrt(lo * hi), 0.055, f"q4h window\n{lo:.0f}–{hi:.0f} nM",
         fontsize=TXT - 1, color="#B06A18", ha="center", va="bottom",
         linespacing=1.3, zorder=8)

span = q.g_map(hi) - q.g_map(lo)
axC.annotate("on the plateau $g$ moves by\n"
             rf"only ${span*1e4:.1f}\times10^{{-4}}$: the regimen"
             "\ncannot identify the module",
             xy=(hi, q.g_map(hi)), xytext=(1.15, 0.44), fontsize=TXT - 2,
             color=INK, ha="left", va="top", linespacing=1.35,
             arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6,
                             connectionstyle="arc3,rad=-0.25", mutation_scale=20),
             bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GREY, lw=1.0))

axC.annotate("steep near $K_d$: this is where\nthe reduction carries information",
             xy=(0.13, 0.60), xytext=(0.0075, 1.00), fontsize=TXT - 1,
             color=INK, ha="left", va="center", linespacing=1.35,
             arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6,
                             connectionstyle="arc3,rad=0.25", mutation_scale=20))

axC.set_xscale("log")
axC.set_xlim(5e-3, 1e3); axC.set_ylim(0.0, 1.15)
axC.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axC.spines["left"].set_bounds(0.0, 0.8)
axC.set_xlabel(r"concentration  $C$  (nM)", fontsize=AX)
axC.set_ylabel(r"reduced response  $g(C)=1-S_G(y_1^*)/S_{\rm ref}$", fontsize=AX)
style(axC); panel_label(axC, "C")

fig.savefig("fig_01_manifold.png", dpi=200, facecolor="white",
            bbox_inches="tight", pad_inches=0.28)
print("saved fig_01_manifold.png")
print(f"  complex pair for C in [{CX_LO:.3f}, {CX_HI:.2f}] nM")
print(f"  q4h window {lo:.2f}-{hi:.1f} nM,  g span {span:.3e}")
print(f"  manifold f_L {M[:,0].min():.4f}-{M[:,0].max():.4f}, "
      f"f_i {M[:,3].min():.4f}-{M[:,3].max():.4f}")
