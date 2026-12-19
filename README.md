# tfet-ambipolar-audit

Simulation code for the paper

> R. Sadman, M. N. Rayhan and G. Saha, *Ambipolar suppression in silicon tunnel FETs is trap-limited only
> under strong field enhancement: self-consistent simulation and a trap-density crossover test*, submitted to *Micro and Nanostructures* (under review).

The code computes how much of the ambipolar-current suppression of four drain-side
techniques (hetero-gate dielectric, low drain doping, gate–drain underlap and drain-side
work-function engineering) survives interface traps in a double-gate silicon tunnel FET. All
device simulations use the open-source solver [DEVSIM](https://devsim.org).

The complete pipeline used for the paper, including the unit tests and the scripts that
write every quoted number, is archived in release
[v1.2.1](https://github.com/Raheeb223/tfet-ambipolar-audit/tree/v1.2.1).

## Models

- **Band-to-band tunneling.** Local and nonlocal (path-integrated) Kane models, calibrated on
  measured Si junction tunneling currents.
- **Interface and bulk traps.** Hurkx field-enhanced trap-assisted tunneling and Schenk
  multiphonon enhancement, with uniform, U-shaped and Gaussian trap spectra.
- **Transport.** Generation post-processing at fixed quasi-Fermi levels, and a self-consistent
  2D drift–diffusion solution with nonlocal BTBT and trap generation.
- **Metrics.** Trap-free suppression S_0, trap-limited ceiling S_inf, crossover density D_x
  and half-retention density D_1/2.

## Installation

Tested with Python 3.11 on Windows 11.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

DEVSIM needs BLAS/LAPACK. The pip `mkl` package provides it, and `src/devsim_env.py` points
`DEVSIM_MATH_LIBS` at it. Import DEVSIM as `from src.devsim_env import devsim`; that module
also enables DEVSIM's 128-bit extended precision.

## Running the simulations

```powershell
# calibration of the tunneling models
.venv\Scripts\python -m src.calibration.btbt_calibration

# device simulations of the four techniques
.venv\Scripts\python -m src.audit.run_audit
.venv\Scripts\python -m src.audit.run_audit --audit configs/audit_calibrated.yaml --only-evaluate

# validation against measured devices
.venv\Scripts\python -m src.validation.wan2011
.venv\Scripts\python -m src.validation.biswas2012
.venv\Scripts\python -m src.validation.ding2014 --run --analyse

# uncertainty and model-form robustness
.venv\Scripts\python -m src.uq.btbt_uq
.venv\Scripts\python -m src.audit.model_form --parts slopes btbt ensemble floors spatial validation
.venv\Scripts\python -m src.audit.charged_traps

# self-consistent drift-diffusion
.venv\Scripts\python -m src.audit.dd_check
.venv\Scripts\python -m src.audit.dd_batch --workers 7
.venv\Scripts\python -m src.audit.dd_wan --L 10 --variants nominal --with-zero
.venv\Scripts\python -m src.audit.dd_srh_benchmark   # known-answer SRH diode benchmark of the coupling
.venv\Scripts\python -m src.audit.dd_reltol_check    # control of the relaxed Newton criterion (SOI geometry, 20 nm LDD)

# figures
.venv\Scripts\python -m src.analysis.figures
.venv\Scripts\python -m src.analysis.validation_figs
.venv\Scripts\python -m src.analysis.robustness_figs
```

Device geometries, doping and model settings are set in `configs/*.yaml`. Outputs are written
to `results/`.

## Repository layout

```
configs/         device and model configurations (YAML)
data/digitized/  measured curves digitized from published figures, with provenance metadata
data/holdout/    frozen predictions for the proposed trap-density split experiment
src/physics/     Kane BTBT (local, nonlocal), field paths, Hurkx and Schenk trap models
src/devices/     1D diode, 2D double-gate TFET, self-consistent drift-diffusion TFET
src/materials/   silicon and SiGe material parameters
src/calibration/ BTBT calibration
src/validation/  comparisons with measured devices
src/audit/       device simulations, metrics, model-form ensemble, drift-diffusion runs
src/uq/          Monte Carlo over the calibration covariance
src/analysis/    figures
```

## Limitations

- The 532-model ensemble uses fixed-quasi-Fermi post-processing; the self-consistent
  drift–diffusion results are the better estimate near the off state.
- The near-off-state trap limit depends on the field enhancement of interface
  trap-assisted tunneling, which the available measurements do not settle. A trap-density
  split on a technique device could.
- Fermi–Dirac statistics, bandgap narrowing, Auger generation, band tails and gate leakage
  are not included in the 2D model.

## Data

`data/digitized/` holds curves digitized from published figures, each with its source,
figure, units and role (calibration or validation) in `metadata.yaml`.
`data/literature_values.yaml` holds values quoted from source texts. The source PDFs are not
redistributed; please cite the original publications when using these data.

## Citation

Please cite the paper above and this software (see `CITATION.cff`).

## License

Code: MIT (`LICENSE`). Digitized data: CC BY 4.0 (`data/LICENSE`).
