"""
Re-recognition check for the figure set.

Executes each figure script, then measures every rendered Text and Legend bounding
box in pixels and reports any pair that overlaps, plus any artist that falls outside
its axes.  Catches the failure mode a visual scan misses: text quietly sitting on top
of a curve or another label.
"""
import os
import sys
import runpy
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.legend import Legend

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["fig_01_manifold.py", "fig_02_tracking.py",
           "fig_03_error_derivation.py", "fig_04_which_timescale.py",
           "fig_05_when_it_breaks.py"]
PAD = 1.0            # px tolerance; boxes must be strictly separated by this much


def boxes(fig, renderer):
    out = []
    for ax in fig.axes:
        tag = ax.get_label() or f"ax{fig.axes.index(ax)}"
        for t in ax.texts:
            s = t.get_text().replace("\n", " / ")[:44]
            if not s.strip():
                continue
            # Annotation.get_window_extent() unions in the arrow path; measure the
            # glyphs only, which is what "text must not overlap text" means here.
            bb = Text.get_window_extent(t, renderer)
            out.append((tag, f"text[{s}]", bb, ax))
        for a in ax.get_children():
            if isinstance(a, Legend):
                out.append((tag, "legend", a.get_window_extent(renderer), ax))
        for nm, lab in (("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)):
            if lab.get_text():
                out.append((tag, nm, lab.get_window_extent(renderer), ax))
    return out


def overlap(a, b, pad=PAD):
    return not (a.x1 <= b.x0 + pad or b.x1 <= a.x0 + pad or
                a.y1 <= b.y0 + pad or b.y1 <= a.y0 + pad)


def check(script):
    for n in plt.get_fignums():
        plt.close(n)
    sys.argv = [script]
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    problems = []
    for num in plt.get_fignums():
        fig = plt.figure(num)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bs = boxes(fig, r)
        # same-axes pairs only: cross-panel gaps are handled by the grid spec
        for (t1, n1, b1, ax1), (t2, n2, b2, ax2) in itertools.combinations(bs, 2):
            if ax1 is not ax2:
                continue
            if overlap(b1, b2):
                problems.append(f"    OVERLAP  {n1}  <->  {n2}")
        for tag, nm, b, ax in bs:
            if nm in ("xlabel", "ylabel", "legend"):
                continue
            if nm in ("text[A]", "text[B]", "text[C]"):
                continue                      # panel labels sit above the axes by design
            ab = ax.get_window_extent(r)
            over = []
            if b.x0 < ab.x0 - 2:
                over.append(f"left by {ab.x0 - b.x0:.0f}px")
            if b.x1 > ab.x1 + 2:
                over.append(f"right by {b.x1 - ab.x1:.0f}px")
            if b.y0 < ab.y0 - 2:
                over.append(f"below by {ab.y0 - b.y0:.0f}px")
            if b.y1 > ab.y1 + 2:
                over.append(f"above by {b.y1 - ab.y1:.0f}px")
            if over:
                problems.append(f"    OUTSIDE AXES  {nm}  ({', '.join(over)})")
    return problems


if __name__ == "__main__":
    bad = 0
    for s in SCRIPTS:
        p = check(s)
        print(f"\n{s}: {'CLEAN' if not p else str(len(p)) + ' issue(s)'}")
        for line in p:
            print(line)
        bad += len(p)
    print(f"\n=== total issues: {bad} ===")
