"""
Figure 3 — The two error terms are derived, not fitted.
A  outer region: closed-form first-order error against the integrated ODE, swept in eps
B  boundary layer after a bolus: closed-form exp(A(C+)tau) dy(0) against the ODE
C  why the naive layer estimate fails: signed modal contributions cancel at tau = 0

All quantities come from qss_core; no constant is regressed.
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

H = 3600.0
MU = 1.032e-3                       # global spectral abscissa, 1/s (worst case over C)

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
# slowly forced log-sinusoidal exposure, third cycle, period swept
C0s, amp = 30.0, np.log(8.0)
Ps = np.array([0.25, 0.5, 1, 2, 4, 8, 24, 48]) * H
eps, pred, obs = [], [], []
for P in Ps:
    Cs = lambda t, P=P: C0s * np.exp(amp * np.sin(2 * np.pi * t / P))
    Cd = lambda t, P=P: Cs(t) * amp * (2 * np.pi / P) * np.cos(2 * np.pi * t / P)
    ts = np.linspace(0, P, 3000)
    pred.append(max(q.outer_error_predicted(Cs(x), Cd(x)) for x in ts))
    _, CC, TT, _ = q.integrate(Cs, (0, 3 * P), np.linspace(2 * P, 3 * P, 3000))
    obs.append(float(np.max(np.abs(TT - np.array([q.g_map(c) for c in CC])))))
    eps.append((1.0 / MU) / P)
eps, pred, obs = map(np.array, (eps, pred, obs))

axA.loglog(eps, pred, "-", color=RED, lw=3.4, zorder=5,
           label=r"derived:  $\max_t |L(C)\,\dot{C}|$")
axA.loglog(eps, obs, "o", color=INK, ms=11, mfc="white", mew=2.6, zorder=6,
           label=r"observed:  $\max_t |T-g|$  (full ODE)")

axA.set_xlim(3e-3, 3e0); axA.set_ylim(4e-5, 4e0)
axA.set_yticks([1e-4, 1e-3, 1e-2])
axA.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axA.spines["left"].set_bounds(1e-4, 1e-2)
axA.set_xlabel(r"$\varepsilon = (1/\mu)\,/\,\tau_{\rm exp}$", fontsize=AX)
axA.set_ylabel(r"outer-region error", fontsize=AX)
leg = axA.legend(fontsize=TXT - 2, loc="lower right", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=1.9, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)

# inset: the peak ratio is blind to the leading correction; show both statistics

_oc = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "outer_convergence.json")))
_e = np.array([r["eps"] for r in _oc["rows"]])
_pk = np.abs(np.array([r["peak_ratio"] for r in _oc["rows"]]) - 1.0)
_rr = np.array([r["rel_residual"] for r in _oc["rows"]])
axIn = axA.inset_axes([0.04, 0.56, 0.44, 0.38])
axIn.loglog(_e, _rr, "o-", color=INK, lw=2.0, ms=6, mfc="white", mew=1.8,
            label="residual")
axIn.loglog(_e, _pk, "s-", color=TEA, lw=2.0, ms=6, mfc="white", mew=1.8,
            label="peak ratio")
axIn.set_xlim(4e-3, 2e0); axIn.set_ylim(2e-4, 3e0)
axIn.set_xticks([1e-2, 1e0]); axIn.set_yticks([1e-3, 1e-1])
axIn.tick_params(labelsize=TXT - 6, length=4, width=1.0)
axIn.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axIn.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axIn.set_xlabel(r"$\varepsilon$", fontsize=TXT - 5, labelpad=1)
axIn.set_title(r"$\varepsilon^{%.2f}$ vs $\varepsilon^{%.2f}$"
               % (_oc["order_residual"], _oc["order_peak"]),
               fontsize=TXT - 5, color=INK, pad=3)
for sp in ("top", "right"):
    axIn.spines[sp].set_visible(False)
axIn.legend(fontsize=TXT - 7, frameon=False, loc="lower right", labelspacing=0.25,
            handlelength=1.4)
style(axA); panel_label(axA, "A")

# =============================================================== PANEL B ======
Cfun = q.bolus_profile()
td = 24 * H
Cm, Cp = Cfun(td - 1e-6), Cfun(td + 1e-6)

tau = np.logspace(-3, np.log10(1200.0), 3000)          # seconds since the dose
lay_d = q.layer_predicted(Cm, Cp, tau)

t_eval = np.unique(np.concatenate([np.linspace(0, td, 5000), td + tau]))
tt, CC, TT, _ = q.integrate(Cfun, [0, td + 1300], t_eval)
gg = np.array([q.g_map(c) for c in CC])
m = tt >= td
lay_o, tau_o = np.abs(TT[m] - gg[m]), tt[m] - td

dy0 = q.y_star(Cm) - q.y_star(Cp)
naive = abs(q.dS_G(q.y_star(Cp)[0]) * dy0[0] / q.S_ref(Cp))
kpk = lay_d.argmax()
# where does dT actually change sign?  computed, not asserted.
_sig = np.array([-(q.dS_G(q.y_star(Cp)[0]) / q.S_ref(Cp))
                 * (__import__("scipy.linalg", fromlist=["expm"]).expm(
                     q.A_b(Cp)[0] * x) @ dy0)[0] for x in tau])
_z = np.where(np.sign(_sig[:-1]) != np.sign(_sig[1:]))[0]
tzero = tau[_z[-1]]
mu_loc = min(-e for e in np.linalg.eigvals(q.A_b(Cp)[0]).real if e < 0)

axB.loglog(tau_o / 60, lay_o, "-", color=INK, lw=3.2, zorder=6,
           label=r"observed:  $|T-g|$  (full ODE)")
axB.loglog(tau / 60, lay_d, "--", color=RED, lw=3.0, zorder=7,
           label=r"derived:  $\exp(A(C^+)\tau)\,\delta y(0)$")
axB.axhline(naive, color=GREY, lw=2.0, ls=":", zorder=5,
            label=r"naive: $\delta y_1(0)$ component alone")
axB.plot(tau[kpk] / 60, lay_d[kpk], "o", ms=13, mfc=RED, mec="white", mew=2.2,
         zorder=9)

axB.annotate("", xy=(3.0e-3, lay_d[kpk]), xytext=(3.0e-3, naive),
             arrowprops=dict(arrowstyle="<|-|>", color=ORA, lw=2.2,
                             mutation_scale=18))
axB.text(4.2e-3, np.sqrt(naive * lay_d[kpk]),
         f"{lay_d[kpk]/naive:.1f}" r"$\times$", fontsize=TXT,
         color="#B06A18", ha="left", va="center", fontweight="bold")

axB.axvline(tzero / 60, color=TEA, lw=2.0, ls="--", zorder=4,
            label=rf"$\delta T$ changes sign at ${tzero/60:.1f}$ min")

axB.set_xlim(2e-3, 25); axB.set_ylim(1e-6, 3e-1)
axB.set_yticks([1e-5, 1e-4, 1e-3])
axB.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axB.spines["left"].set_bounds(1e-6, 2e-3)
axB.set_xlabel(r"time since the dose,  $\tau$  (min)", fontsize=AX)
axB.set_ylabel(r"layer contribution to $T$", fontsize=AX)
leg = axB.legend(fontsize=TXT - 2, loc="upper left", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=2.1, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)
style(axB); panel_label(axB, "B")

# =============================================================== PANEL C ======
A, _ = q.A_b(Cp)
w, V = np.linalg.eig(A)
c = np.linalg.inv(V) @ dy0
sfac = q.dS_G(q.y_star(Cp)[0]) / q.S_ref(Cp)
contrib = (-sfac * (V[0, :] * c)).real
taus = -1.0 / w.real / 60.0
order = np.argsort(-taus)
contrib, taus = contrib[order], taus[order]
net = contrib.sum()

xs = np.arange(4) * 1.45
XNET = 6.40
axC.bar(xs, contrib * 1e3, width=0.78, color=BLU, edgecolor="white", lw=1.6,
        zorder=5, label="individual mode")
axC.bar([XNET], [net * 1e3], width=0.78, color=RED, edgecolor="white", lw=1.6,
        zorder=5, label=r"net  $\delta T(0)$")
axC.axhline(0, color=INK, lw=1.6, zorder=6)

for x, v in zip(xs, contrib):
    if abs(v) * 1e3 < 0.05:
        axC.text(x, 0.22, r"$\approx 0$", fontsize=TXT - 2, color=GREY,
                 ha="center", va="bottom")
        continue
    axC.text(x, v * 1e3 + (0.20 if v > 0 else -0.20), f"{v*1e3:+.2f}",
             fontsize=TXT - 2, color=INK, ha="center",
             va="bottom" if v > 0 else "top")
axC.text(XNET, net * 1e3 + 0.20, f"{net*1e3:+.2f}", fontsize=TXT - 2, color=RED,
         ha="center", va="bottom", fontweight="bold")

axC.text(-0.85, 5.9, r"the modes almost cancel at $\tau=0$", fontsize=TXT,
         color=INK, ha="left", va="center", fontweight="bold")
axC.text(-0.85, 4.6, f"the largest single mode is {np.abs(contrib).max()/abs(net):.0f}"
         r"$\times$ the net, so an" "\n"
         r"estimate built from $\delta T(0)$ alone misses the layer",
         fontsize=TXT - 2, color=INK, ha="left", va="center", linespacing=1.35)


def fmt_tau(tmin):
    return f"{tmin:.1f} min" if tmin >= 1 else f"{tmin*60:.2f} s"


axC.set_xticks(list(xs) + [XNET])
axC.set_xticklabels([fmt_tau(t) for t in taus] + ["net"], fontsize=TK - 4)
axC.set_xlabel(r"relaxation time of the mode,  $\tau_k$", fontsize=AX)
axC.set_xlim(-0.95, 7.15); axC.set_ylim(-4.6, 7.0)
axC.set_yticks([-3, -2, -1, 0, 1, 2])
axC.spines["left"].set_bounds(-3, 2)
axC.set_ylabel(r"contribution to $\delta T(0)$  ($\times 10^{-3}$)", fontsize=AX)
leg = axC.legend(fontsize=TXT - 1, loc="lower right", frameon=True,
                 framealpha=1.0, edgecolor=GREY, borderpad=0.55,
                 handlelength=1.5, labelspacing=0.45)
leg.get_frame().set_linewidth(1.0)
style(axC); panel_label(axC, "C")

fig.savefig("fig_03_error_derivation.png", dpi=200, facecolor="white",
            bbox_inches="tight", pad_inches=0.28)
print("saved fig_03_error_derivation.png")
print("  outer  obs/derived ratios:", np.round(obs / pred, 3))
print(f"  layer  observed peak {lay_o.max():.4e} | derived peak {lay_d[kpk]:.4e}"
      f" | ratio {lay_o.max()/lay_d[kpk]:.3f}")
print(f"  naive  {naive:.4e} -> amplification {lay_d[kpk]/naive:.1f}x")
print(f"  sign change of dT at {tzero:.1f} s = {tzero/60:.2f} min")
print(f"  modal contributions (x1e3): {np.round(contrib*1e3, 3)}  net {net*1e3:.4f}")
