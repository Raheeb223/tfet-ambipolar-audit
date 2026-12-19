# tfet-ambipolar-audit

Simulation and analysis code for the paper

> R. Sadman, M. N. Rayhan and G. Saha, *Ambipolar suppression in silicon tunnel FETs is trap-limited only
> under strong field enhancement: self-consistent simulation and a trap-density crossover test*, submitted to *Micro and Nanostructures* (under review).

The code quantifies how much of the ambipolar-current suppression of four drain-side
techniques (hetero-gate dielectric, low drain doping, gate–drain underlap and drain-side
work-function engineering) survives interface traps in a double-gate silicon tunnel FET. All
device simulations use the open-source solver [DEVSIM](https://devsim.org).

## What the code does

- **Calibration.** Local and nonlocal Kane band-to-band tunneling (BTBT) models are fitted to
  measured Si junction tunneling currents (Fair & Wivell 1976; Stork & Isaac 1983, as
  compiled by Zhao 2007), with parameter covariance and leave-one-source-out checks
  (`src/calibration/btbt_calibration.py`). A separate on-state calibration tests how far the
  conclusions depend on the calibration data (`src/validation/onstate_calibration.py`).
- **Frozen-model validation.** With the parameters fixed, the models are compared with
  measured SOI TFETs (Wan et al. 2011), on-state transfer curves (Biswas et al. 2012),
  temperature-dependent off-state currents (Der Agopian et al. 2012; Luong 2017), an
  underlap/overlap comparison (Krishnaraja et al. 2019) and an irradiation experiment with
  charge-pumping trap densities (Ding et al. 2014). The code prevents validation data from
  entering any fit.
- **Trap-limited metrics.** Because uncharged traps make the ambipolar current linear in the
  interface-trap density, I(D_it) = I0 + a·D_it, each technique is described by its
  trap-free suppression S_0, the trap-limited suppression ceiling S_inf = log10(a_ref/a_tech),
  the crossover density D_x = I0/a and the half-retention density D_1/2
  (`src/audit/metrics.py`).
- **Uncertainty and robustness.** Monte Carlo propagation of the calibration covariance,
  a structural model-form ensemble (tunneling path, trap model, field enhancement, capture
  cross-sections, trap spectra), geometry variants, charged traps and a self-consistent
  drift–diffusion solution that bounds the fixed-quasi-Fermi post-processing.
- **Holdout test.** Predictions for a D_it-split experiment were frozen on 23 Oct 2026 in
  `data/holdout/` with a SHA-256 hash; `docs/holdout_protocol.md` specifies the measurement.
  The frozen plain-device predictions come from the fixed-quasi-Fermi post-processing and did
  not survive the later self-consistent check (the plain device barely responds to the traps in
  any branch). The test must therefore use a technique device, and the self-consistent
  technique-device slopes (`src/analysis/dd_split_numbers.py`) were computed after the freeze,
  so they are not pre-registered. The frozen files are kept unchanged.

## Installation

Tested with Python 3.11 on Windows 11.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

DEVSIM needs BLAS/LAPACK. The pip `mkl` package provides it, and `src/devsim_env.py` points
`DEVSIM_MATH_LIBS` at it automatically. Always import DEVSIM as
`from src.devsim_env import devsim`; that module also enables DEVSIM's 128-bit extended
precision, without which low currents have a ~1e-7 A/cm² noise floor.

## Reproducing the paper

The commands below regenerate every figure, table and in-text number of the paper, in order.
Run times are for a desktop CPU.

```powershell
.venv\Scripts\python -m pytest                    # all tests (~3-4 min; needs the calibration step below first)
.venv\Scripts\python -m pytest -m "not devsim"    # fast unit tests only
.venv\Scripts\python -m src.devices.diode_1d      # 1D diode sweep -> results/diode_1d/
.venv\Scripts\python -m src.dataio.digitized      # validate data/digitized/metadata.yaml
# full pipeline, in order (source PDFs are read from LIT_PDF_DIR, default ~/Downloads)
.venv\Scripts\python -m src.dataio.extract_literature    # digitize Zhao 2.3, Wan 6-8, Biswas 3, Der Agopian 7
.venv\Scripts\python -m src.dataio.literature_values     # validate text-quoted values (data/literature_values.yaml)
.venv\Scripts\python -m src.calibration.btbt_calibration # fit local/nonlocal Kane -> results/calibration
.venv\Scripts\python -m src.audit.run_audit                # solve + cache electrostatics (~35 min)
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_calibrated.yaml --only-evaluate
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_sigma2nm.yaml   # straggle solves
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_sigma4nm.yaml
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_cal_sigma2nm.yaml --only-evaluate
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_cal_sigma4nm.yaml --only-evaluate
.venv\Scripts\python -m src.validation.wan2011           # frozen-model validation (~40 min)
.venv\Scripts\python -m src.validation.biswas2012        # on-state frozen-model check (~1.5 h)
.venv\Scripts\python -m src.validation.biswas2012 --coverage   # tunneling fields of that check
.venv\Scripts\python -m src.validation.ding2014 --run --analyse   # post-hoc trap-response check (~1 h)
.venv\Scripts\python -m src.uq.btbt_uq                   # Monte Carlo over (A, B)
.venv\Scripts\python -m src.audit.charged_traps          # self-consistent trap charge
.venv\Scripts\python -m src.analysis.coverage            # calibrated field range check
.venv\Scripts\python -m src.analysis.fine_sweep          # 20 mV re-solve for fig_components (~15 min)
.venv\Scripts\python -m src.analysis.figures             # audit figures, tables, numbers
.venv\Scripts\python -m src.analysis.validation_figs     # calibration/validation figures, numbers
.venv\Scripts\python -m src.analysis.checks_numbers      # robustness-check numbers
.venv\Scripts\python -m src.analysis.extval_figs         # independent checks: fig_extval, Table data
# robustness and scope
.venv\Scripts\python -m src.audit.run_audit --audit configs/geom_tsi5.yaml   # device matrix (also tsi20,
                                                     # tox3, lg30, nd5e19, vd05), ~10 min each
.venv\Scripts\python -m src.audit.model_form --parts slopes btbt ensemble floors spatial validation  # model-form ensemble
.venv\Scripts\python -m src.audit.qf_validity           # quasi-Fermi-level validity map
.venv\Scripts\python -m src.audit.run_audit --audit configs/geom_sg.yaml   # thin-BOX single-gate SOI (25 nm BOX, grounded substrate)
.venv\Scripts\python -m src.audit.dd_check              # self-consistent 2D drift-diffusion vs fixed-QF (~2 h)
.venv\Scripts\python -m src.audit.dd_check --mu high --tag muhigh --dits 0 1e12   # bulk-mobility bound
.venv\Scripts\python -m src.audit.dd_check --mu doping --tag mudoping --dits 0 1e11 1e12   # Masetti mobility
.venv\Scripts\python -m src.audit.dd_ding --mu doping --tag mudoping   # self-consistent check of the irradiation result (D_it = 0)
.venv\Scripts\python -m src.audit.dd_ding --mu doping --variants nominal --traps-only --descending --tag mudoping_traps
.venv\Scripts\python -m src.audit.dd_ding --mu doping --variants m_0.5 --traps-only --descending --tag mudoping_mhalf
.venv\Scripts\python -m src.analysis.dd_ding_numbers    # numbers_dd_ding.tex (overprediction factors with transport)
.venv\Scripts\python -m src.validation.ding2014 --add-variants   # trap variants added after the solve
.venv\Scripts\python -m src.analysis.dd_numbers         # Table dd, numbers_dd.tex
.venv\Scripts\python -m src.analysis.robustness_figs    # fig_robust, claim/device/trap-model tables
.venv\Scripts\python -m src.audit.dd_check --mu doping --dits 3.162e11 3.162e12 --tag split_nom_mudoping
.venv\Scripts\python -m src.audit.dd_check --mu doping --m-tunnel 2 --dits 3.162e11 3.162e12 --tag split_m2_mudoping
.venv\Scripts\python -m src.analysis.dd_split_numbers   # numbers_dd_split.tex (self-consistent D_it-split slopes)
.venv\Scripts\python -m src.audit.dd_srh_benchmark   # known-answer SRH diode benchmark of the DD coupling, numbers_srhbench.tex (~11 min)
.venv\Scripts\python -m src.validation.onstate_calibration   # separate on-state calibration, numbers_onstate.tex (needs the biswas2012 and wan2011 caches)
.venv\Scripts\python -m src.validation.holdout score   # score holdout measurements against the frozen predictions (docs/holdout_protocol.md)
.venv\Scripts\python -m src.audit.ea_mass_scan        # activation energy vs Hurkx mass (diagnostic, numbers_eamass.tex)
.venv\Scripts\python -m src.audit.path_convergence_gs # gradient-at-start path convergence (numbers_pathgs.tex)
.venv\Scripts\python -m src.audit.dd_profiles --devices heterogate low_drain_doping gd_underlap dual_wf_gate   # interface profiles, FQ vs DD, 1e12
.venv\Scripts\python -m src.audit.dd_profiles --devices heterogate low_drain_doping gd_underlap dual_wf_gate --mu low --dit 1e11
.venv\Scripts\python -m src.analysis.dd_profile_figs  # fig_qf, numbers_dd_profiles.tex
.venv\Scripts\python -m src.audit.dd_check --refine 2 --devices heterogate dual_wf_gate gd_underlap low_drain_doping --dits 0 1e12 1e11 --tag r2   # DD mesh check
.venv\Scripts\python -m src.analysis.dd_mesh_numbers  # numbers_dd_mesh.tex
.venv\Scripts\python -m src.audit.dd_batch --workers 7  # DD ranking-stability and geometry batch (~1 day)
.venv\Scripts\python -m src.analysis.dd_batch_numbers  # numbers_dd_batch.tex (trap variants, geometry matrix, self-consistent)
.venv\Scripts\python -m src.audit.dd_reltol_check   # control of the relaxed Newton criterion (SOI, 20 nm LDD), numbers_reltol.tex (~5 min)
.venv\Scripts\python -m src.audit.ding_family --fq     # irradiation check, all strong variants (post-processed)
.venv\Scripts\python -m src.audit.dd_ding --mu doping --tag mudoping_family_<v> --variants <v> --traps-only --descending   # each strong variant
.venv\Scripts\python -m src.audit.ding_family --dd     # ding2014_family_dd.csv (self-consistent, all strong variants)
.venv\Scripts\python -m src.audit.dd_wan --L 10 --variants <v> --with-zero   # HfO2 TFETs self-consistent (also --L 25; --D 1e12; --mu high --variants nominal m_0.1 for the bulk-mobility bound)
.venv\Scripts\python -m src.analysis.dd_wan_numbers   # wan2011_dd.csv (and --D 1e12 -> wan2011_dd_D1e+12.csv; --mu high -> wan2011_dd_muhigh.csv)
.venv\Scripts\python -m src.audit.dd_rank_gauss       # DD rank runs for the two off-midgap Gaussians (~2.5 h)
.venv\Scripts\python -m src.analysis.gapfill_numbers  # numbers_gapfill.tex (irradiation, HfO2 and Gaussian checks with transport)
# last: independent re-derivation of every derived number (exit code 1 if any check fails)
.venv\Scripts\python -m src.analysis.math_checks
# consistency of the manuscript (macros, abstract length, page count, wording rules)
.venv\Scripts\python -m src.analysis.consistency_check
```

One command regenerates every table, figure and number from the cached results and checks
that each number equals the stored snapshot (`tests/expected_numbers.json`):

```
.venv\Scripts\python -m src.reproduce          # add --full to also run the unit tests
```

`src.validation.wan2011` and `src.validation.biswas2012` cache their solutions in
`results/validation/cache/`; `model_form --parts validation` and
`src.validation.onstate_calibration` reuse them without re-solving.

No result in the paper is typed by hand: the scripts write `paper/generated/numbers*.tex`,
which define a LaTeX macro for every quoted number, together with the tables and the figures
in `paper/figs/`. The manuscript source itself is not part of this repository.

## Repository layout

```
configs/            YAML device configs; every assumption is recorded here, nothing is hard-coded
data/digitized/     digitized literature curves (CSV) + metadata.yaml (provenance, units, role)
data/literature_values.yaml  measured values quoted in source texts (location + verbatim quote)
data/raw/           source PDFs (git-ignored; never commit paywalled papers)
src/constants.py    physical constants; project units: cm, V/cm, eV, cm^-3 s^-1, A/cm^2
src/config.py       YAML loader that reads 1e19-style numbers as floats
src/devsim_env.py   DEVSIM import with MKL + extended precision
src/materials/      Si Eg(T), ni(T); SiGe bandgap relations
src/physics/        kane_btbt.py (local Kane), nonlocal_btbt.py (path-based Kane),
                    nonlocal_field_paths.py (gradient-at-start and angle-complete 2D paths),
                    hurkx_tat.py (Hurkx field-enhanced SRH, quadrature Gamma),
                    schenk_tat.py (Schenk multiphonon enhancement, Boltzmann form, tabulated)
src/devices/        diode_1d.py (1D p+/n+ diode), tfet_2d.py (2D DG-TFET, generation post-processing),
                    tfet_dd.py (self-consistent drift-diffusion with nonlocal BTBT + TAT generation)
src/dataio/         digitized-data loader; enforces "never calibrate on validation data"
src/dataio/         plot_digitizer.py (vector/raster), extract_literature.py (all curves)
src/calibration/    btbt_calibration.py (junction J(F) fit of local and nonlocal Kane)
src/validation/     wan2011.py (frozen-model validation on measured SOI TFETs), biswas2012.py (on-state),
                    holdout.py (holdout test of the trap model against frozen predictions),
                    onstate_calibration.py (separate on-state calibration, cross-calibration test),
                    ding2014.py (post-hoc check on a measured radiation-induced trap increase)
src/audit/          run_audit.py (solve + cache + scenarios), metrics.py, charged_traps.py,
                    model_form.py (structural ensemble), qf_validity.py (transport validity),
                    dd_check.py (self-consistent DD vs fixed quasi-Fermi post-processing)
src/uq/             btbt_uq.py (Monte Carlo over the calibration covariance)
src/analysis/       figures.py, validation_figs.py, checks_numbers.py, coverage.py, extval_figs.py,
                    math_checks.py (closed-form, independent re-derivation of the derived numbers),
                    fine_sweep.py (20 mV bias re-solve and BTBT source/drain split)
paper/              local only (git-ignored): generated figs/ and generated/ numbers
tests/              unit + DEVSIM verification tests
results/            generated outputs (git-ignored; regenerate from scripts)
```

## Verification

`python -m pytest` runs the unit and solver-verification tests (about 3-4 min on a laptop;
on a fresh clone run `python -m src.calibration.btbt_calibration` first). GitHub Actions runs
the 122 tests that do not call the DEVSIM 2D/1D solver (`-m "not devsim"`) on every push; the
18 solver tests are run locally, because the 2D solves do not converge on the GitHub Windows
runner (cause not yet identified);
`python -m src.analysis.math_checks` independently re-derives every derived number in the
paper and exits with code 1 if any check fails.

| Check | Status |
|---|---|
| DEVSIM upstream 1D diode example runs | done |
| Kane G: hand values, ln-slope = P + B/F, B(m*, Eg) from WKB, T scaling | tests pass |
| Hurkx Γ: → 0 at low field, low-field asymptote a·Γ(5/3)·K^(-2/3), closed form vs integral, SRH limit | tests pass |
| 1D diode: 0 V current < 1e-20 A/cm² | pass |
| 1D diode: peak field at equilibrium vs depletion approximation (< 1 %) | pass |
| 1D diode: contact current = q∫G_BTBT + q∫(−U_SRH) + short-base diffusion (< 3 %) | pass |
| 1D diode: DEVSIM Kane expression = numpy Kane | pass |
| 1D diode: mesh convergence, 2× refinement (< 1 %) | pass |
| Hurkx Γ by Gauss–Legendre quadrature vs adaptive integral (rel. err. < 1.2e-6, 1e2–1e7 V/cm) | tests pass |
| Nonlocal BTBT: uniform-field analytic limit, no path below Eg, symmetry, equilibrium, vectorized = loop | tests pass |
| 2D TFET: equilibrium generation < 1e-25, contact potentials, field vs DEVSIM edge field (< 5 %) | pass |
| 2D TFET: Gauss's-law balance (< 1e-3), mesh refine 1→2 (< 10 %; 1→3 < 6 % per component) | pass |
| Audit metrics: S, R, crossover, S(D_it) limits, D_1/2 vs closed form | tests pass |
| Interface current linear in D_it (checked at 5e12 in every analysis run) | pass |
| Digitizer recovers a synthetic curve (< 0.05 decade); repeat spread reported | tests pass |
| Calibration: synthetic (A, B) recovered; local J = direct integral; nonlocal < local | tests pass |
| Calibration on Zhao Fig. 2.3 data: rms 0.23 decade; leave-one-source-out <= 0.53 decade | done |
| Validation data never reach a fit (code-enforced role check) | test passes |
| Parameter-free BTBT terms reproduce generation() to 1e-10 (used by UQ) | test passes |
| Charged-trap fixed point: D_it = 0 unchanged, converges, correct sign | test passes |
| Frozen-model validation, Wan 2011 (nonlocal vs local, all offsets) | done |
| Interface TAT = Hurkx closed form for a single level (pairing n1<->Gamma_p, p1<->Gamma_n), sigma scaling, spectra, damage | tests pass |
| Field-direction paths: axis = 1D, 0/90 deg invariance, 45 deg = single family, bins converge; angle-complete >= gradient | tests pass |
| Calibration refit at other P recovers synthetic (A, B) | test passes |
| Quasi-Fermi drop = Ohm's law on a uniform sheet | test passes |
| Holdout scoring: Arrhenius fit, frozen-hash guard, verdicts on synthetic devices with known answers | tests pass |
| Ding 2014 check: pure shift gives no trap change, known trap increase recovered, exclusion rule, response-slope limits | tests pass |
| Closed forms: D_1/2 and S(D) from (S0, S_inf, D_x) vs bisection, monotonicity, incomplete-gamma junction J vs quadrature, B <-> m_r, Arrhenius, outward rounding of quoted bounds | tests pass |
| Independent re-derivation of the derived numbers (design rules, calibration, conversions of measured data, ensemble recount; `math_checks`) | 27/27 pass |

## Modeling assumptions and known limitations

These are discussed in full in the paper (Sec. 6.6); the main ones are:

- **Near-off-state trap current.** At V_GS = −0.2 V the self-consistent drift–diffusion
  solution (`src/audit/dd_check.py`) gives a much smaller trap current than the
  fixed-quasi-Fermi post-processing, because generated carriers are not removed fast
  enough. The post-processed near-off-state losses are therefore upper bounds. Mobility is
  bounded by constant low and bulk values and by the doping-dependent Masetti model; field
  and surface mobility degradation are not included.
- **Trap field enhancement.** The near-off-state trap limit depends on the field
  enhancement of interface trap-assisted tunneling, which no published data set constrains
  on the same devices. The retrospective irradiation check (Ding et al. 2014) disfavors
  strong enhancement (m* ≤ 0.5), but on a different junction and device, and the measured
  excess current of HfO2 TFETs (Wan et al. 2011) favors it, so the two indirect tests
  disagree. A D_it-split experiment on a technique device (`docs/holdout_protocol.md`) could
  settle the question.
- **Traps are uncharged** in the main audit, which makes the current exactly linear in D_it.
  `src/audit/charged_traps.py` solves the self-consistent case (|ΔS| ≤ 0.16 decade up to
  1e12 cm⁻² eV⁻¹, 0.37 decade at 5e12).
- **Calibration range.** The BTBT parameters are calibrated at 0.93–2.23 MV/cm (300 K). The
  reference and work-function devices tunnel partly at higher fields; the coverage is
  reported in `results/audit_cal/calibration_coverage.csv`.
- **On-state branch.** The nonlocal model calibrated on junction data underestimates the
  measured on-state current of Biswas et al. (2012) by about two decades. Oblique tunneling
  paths explain most of the gap (`src/validation/biswas_diagnostics.py`), but the same paths
  overpredict the ambipolar validation devices, so the production path model is kept. The
  separate on-state calibration quantifies the effect on the audit metrics.
- **Temperature.** The model trap current has an activation energy ≤ 0.16 eV, against
  0.43–0.45 eV measured; results at 398 K are model results only.
- **Physics not included in the 2D model:** Fermi–Dirac statistics, bandgap narrowing,
  Auger generation, band tails and gate leakage.
- **Hurkx trap-assisted tunneling** uses the common simplified energy range
  ΔE = min(E_band − E_t, kT ln(N/n)); the effect of this and of the other trap-model choices
  is bounded by the model-form ensemble. The Schenk multiphonon variant assumes a tunneling
  mass of 0.25 m0 (S = 3.5, ħω = 68 meV from Mendez et al., arXiv:2410.17408).
- The SiGe bandgap relations in `src/materials/sige.py` are not verified against the
  original papers and are not used in any result of the paper.

## Data

`data/digitized/` holds curves digitized from published figures, each with provenance
metadata in `data/digitized/metadata.yaml` (source, figure, units, digitizer error and role:
calibration or validation). `data/literature_values.yaml` holds values quoted from source
texts, each with its location and a verbatim quote. The source PDFs are not redistributed;
please cite the original publications when using these data.

## Citation

If you use this code or the digitized data, please cite the paper above and this software
(see `CITATION.cff`).

## License

Code: MIT (`LICENSE`). Digitized data (`data/digitized/`, `data/literature_values.yaml`):
CC BY 4.0 (`data/LICENSE`).
