# observable-lag-qss

Code and cached results for **"Which timescale governs quasi-steady-state reduction?"**,
a study of when an algebraic reduction of a receptor module is accurate, demonstrated on
a five-state model of μ-opioid receptor desensitization.

There are no experimental data in this repository. Every number in the manuscript —
including every figure — is produced by integrating the system defined by the parameter
table in the paper. If you clone this repository and run the scripts, you should get the
manuscript back.

```bash
pip install -r requirements.txt
python fig_01_manifold.py          # and fig_02 ... fig_05
python check_figures.py            # verifies no figure has overlapping text
```

Each analysis script caches its results to a `.json` file of the same name, which is
committed here so that the reported values can be inspected without re-running anything.
Deleting a `.json` and re-running its script regenerates it.

## The model

| file | what it is |
|---|---|
| `qss_core.py` | the five-state module in affine form `ẏ = A(C)y + b(C)`, the quasi-steady manifold `y*(C) = −A⁻¹b`, the reduced map `g(C)`, the bolus exposure profile, and the integrator. No curve in this project is hard-coded; everything derives from `A_b`. |
| `negative_control.py` | the six-state variant carrying a slowly recovering down-regulated pool, used to stress the criterion. |

## Which script produces which claim

| manuscript | script | cached output |
|---|---|---|
| §4.1 outer estimate, convergence order in ε | `outer_convergence.py` | `outer_convergence.json` |
| §4.1 dichotomy constants K, μ, the frozen-coefficient failure | `dichotomy_check.py`, `dichotomy_constants.py` | `dichotomy_check.json`, `dichotomy_constants.json` |
| §4.1 the mask behind the two ratios in the proof of Prop. 2 | `outer_residual_check.py` | `outer_residual_check.json` |
| §4.2 the observable lag for four readouts, and the regression that measures it without the closed form | `lag_regression.py` | `lag_regression.json` |
| §4.2 τ_obs = −G′(0)/G(0), the moment identity | `moment_identity.py` | `moment_identity.json` |
| §4.2 distance from the operating point to the zero of g′ | `pole_distance.py` | `pole_distance.json` |
| §4.3 modal decomposition; withdrawal of the non-normality attribution | `cancellation_check.py` | `cancellation_check.json` |
| §4.3 the three terms dropped by Prop. 3, measured against the trajectory | `layer_proof_check.py` | `layer_proof_check.json` |
| §4.3 the a priori layer bound that was withdrawn | `layer_bound_check.py` | `layer_bound_check.json` |
| §5.1 two-term error budget over the dosing interval; long-interval limits | `error_budget.py`, `sweep_interval.py` | `error_budget.json`, `interval_sweep.json` |
| §5.2 ten-case consistency comparison | `criterion_consistency.py` | `criterion_consistency.json` |
| §5.2 sensitivity of that comparison to the layer-closure tolerance | `tolerance_sensitivity.py` | `tolerance_sensitivity.json` |
| §5.2 down-regulation and recycling sweeps | `sweep_downreg.py`, `sweep_kr.py` | `downreg_sweep.json`, `kr_sweep.json` |
| §5.3 balanced realisation, Hankel singular values, H∞ cost of the static reduction | `gramian_baseline.py` | `gramian_baseline.json` |
| §5.3 freezing of the slow pool, across the sweep | `freeze_check.py` | `freeze_check.json`, `freeze.npz` |
| §6.3 Fisher information and identifiability | `identifiability.py` | `identifiability.json` |

## Notes on reproduction

**Runtimes**, on one core of a laptop. Most scripts finish in seconds;
`identifiability.py` takes about a minute and `layer_bound_check.py` about two, both
dominated by repeated matrix exponentials. `error_budget.py`, `sweep_kr.py`,
`sweep_downreg.py` and `tolerance_sensitivity.py` integrate stiff systems over 72 h of
simulated time and take tens of minutes. They take their sweep points as command-line
arguments and append to their cache, so a partial run is not wasted:

```bash
python error_budget.py 1 2 3 4 6 8 --long
python sweep_downreg.py 0.5 1 2 3 5 9 15 28 50 100 200 300
python sweep_kr.py 1e-3 3e-4 1e-4 3e-5 1e-5
```

**Reproduction check.** Deleting every cached `.json` and re-running from a clean copy
reproduces the committed caches to within `1e-9` relative on all 211 floating-point
values covered by the six fastest scripts (`moment_identity`, `cancellation_check`,
`pole_distance`, `layer_bound_check`, `gramian_baseline`, `identifiability`).

**Two conventions that matter.** The boundary layer is declared closed when |δT| first
falls below 1 per cent of its peak, and a case whose layer does not close before the
next dose is excluded from the consistency comparison rather than scored on a trajectory
that never returns to the manifold. Both choices are arguable, so
`tolerance_sensitivity.py` re-runs the entire comparison at 5 per cent and at 0.1 per
cent and reports what changes.

**Integration tolerance.** Radau at `rtol=1e-10` fails on the bolus discontinuity once
the peak-to-trough exposure swing exceeds roughly fiftyfold. `error_budget.analyse`
exposes `rtol`/`atol` for that reason; `long_interval_check` documents where the ceiling
falls and what happens past it.

## Figures

`fig_01` … `fig_05` regenerate the five figures at 200 dpi. `check_figures.py`
re-renders each one and reports any text that overlaps other text or runs outside its
axes; it should report zero issues.

## Citation

If you use this code, please cite the paper. Until it appears, cite this repository.

## License

MIT.
