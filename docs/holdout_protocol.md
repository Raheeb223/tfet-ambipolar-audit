# Holdout measurement protocol: does interface-trap tunneling limit ambipolar suppression?

Near the off state (V_GS = -0.2 V), interface traps limit the suppression of ambipolar current
**only if** they are strongly field-enhanced, as in the standard Hurkx model (tunneling mass
m* <= 0.5). With weak enhancement (m* >= 2) or plain SRH they do not. The fixed-quasi-Fermi
post-processing overstates the trap current near the off state; the self-consistent
drift-diffusion solution is the better estimate (see the paper). Indirect published evidence
disfavors strong enhancement but does not exclude it, and the two indirect tests disagree: no
study reports the trap density and the off-state current behaviour on the same devices. This
protocol defines a measurement that could settle the question.

The model predictions were frozen before any such data existed:
`data/holdout/frozen_components.csv` (current components versus temperature for every trap
model variant), its SHA-256 in `frozen_components.csv.sha256`, and the readable table
`frozen_ea_table.csv`. The git history dates them. The scoring script
(`src/validation/holdout.py`) refuses to run if they change, and fits nothing to the new data.

## Status of the frozen predictions (December 2026)

The frozen predictions come from the fixed-quasi-Fermi post-processing. After the freeze, both
split densities (1e12/sqrt(10) and 1e12*sqrt(10) cm^-2 eV^-1) were solved self-consistently for
all five devices (`python -m src.analysis.dd_split_numbers`, output in
`results/transport_dd/dd_split_slopes.csv`). This changes how the test must be run:

- **The frozen plain-device predictions are void.** Solved self-consistently, the plain device
  barely responds to the traps in any branch (slope 0.00 for nominal traps and for m* = 2,
  against the frozen 0.71 and 0.05), so a plain device alone cannot separate the branches.
- **The test must use a technique device.** On heterogate (HG) and underlap (UL) devices the
  self-consistent slope is 0.36-0.39 for nominal traps and 0.01-0.05 for m* = 2. On LDD-type
  devices the slope does not discriminate (the order is reversed).
- **The lost suppression also separates the branches:** at the lower split density
  (3.2e11 cm^-2 eV^-1) the traps remove 0.7-2.0 decades with nominal traps and at most 0.4
  decade with m* = 2.
- These self-consistent values were computed **after** the freeze, so a test of them is a check
  of the model, not of a pre-registered prediction.

The archived frozen files are left unchanged, and `holdout.py score` still compares with them.
Use its verdict for a technique device only together with the self-consistent slopes above,
and do not use it for a plain device.

## What the frozen (post-processed) predictions say

Superseded for the plain device by the self-consistent check above; kept as archived.

For a plain Si p-i-n TFET (simulated `reference` device) at the off-state point, every trap
variant predicts E_a of about 0.07 eV, so **activation energy alone cannot separate them**.
What separates them is how the off-state current responds to the trap density:

| trap model (variant)              | d ln I / d ln D_it around D_it = 1e12 | trap limit near the off state |
|-----------------------------------|---------------------------------------|-------------------------------|
| Hurkx, m* = 0.25 (`nominal`)      | 0.71                                  | holds                         |
| Hurkx, m* = 0.5 (`m_0.5`)         | 0.48                                  | holds at >= 1.1e12            |
| Hurkx, m* = 2 (`m_2.0`)           | 0.05                                  | fails                         |
| plain SRH (`no_field_enh`)        | 0.00                                  | fails                         |

(Full table for all 18 variants, three gate voltages and D_it = 1e10-1e13 in
`frozen_ea_table.csv`; slopes there are across a tenfold split centred on D_it.)

A measured activation energy well above ~0.13 eV on a plain device is predicted by none of the
variants at D_it <= 1e12. Such a value would favor neither branch; it would point to a thermally
activated path the model class lacks (for example traps away from the drain-side gate edge) or
to a difference between the measured and the simulated devices. The published 0.43-0.45 eV
(Der Agopian 2012, Luong 2017, different devices from their trap measurements) are of this
kind.

## Devices

- Si (or SOI) TFETs of **one design**, from at least **two D_it splits** that differ by about a
  factor of ten; **three splits** (e.g. with forming-gas anneal, without it, and a deliberately
  degraded interface) are preferred, because they also test the linearity of the current in
  D_it on which S_inf and D_x rest. Typical anneal: 400-450 C, H2/N2, 30 min. All other
  process steps identical.
- A split must change D_it only. Check the flat-band voltage (C-V on capacitors from the same
  wafers) and the subthreshold slope of companion MOSFETs. Irradiation is a poor split: it
  also creates oxide charge and traps at other interfaces, which then need their own
  characterization.
- At least 3 devices per split, so that device-to-device spread can be seen.
- A device with a suppression technique is required, preferably heterogate or underlap (see
  "Status of the frozen predictions" above). A plain device from the same splits is useful as
  the reference for S_inf (see "Metrics" below), but its slope does not separate the branches.
- Note any suppression technique (heterogate, low drain doping, underlap, dual work function);
  set `sim_devices` in `configs/holdout.yaml` to the matching simulated device(s), or to
  `[reference]` for a plain device.

## Measurements

1. **Interface-trap density, per split** (on the TFETs themselves if possible, otherwise on
   MOS capacitors or MOSFETs with the same gate stack from the same wafers):
   - preferred: charge pumping on the TFET (gated-diode configuration), base-level sweep,
     several frequencies (e.g. 100 kHz - 1 MHz) to subtract geometric components;
     D_it = I_cp / (q f A dE), stating the energy window dE used;
   - otherwise: conductance method or high-low frequency C-V on capacitors.
   - Report the value used (`Dit_cm2eV`) and a low/high bracket (`Dit_lo_cm2eV`,
     `Dit_hi_cm2eV`) reflecting the method's uncertainty.
   - Conventional charge pumping averages over the whole channel interface, while the
     ambipolar current is generated at the drain-side gate edge. If possible, add a
     measurement weighted to that edge, e.g. the gated-diode generation current of the drain
     junction with the source floating.
2. **Transfer curves versus temperature, every device**:
   - V_DS = 0.5 V (record the value), V_GS swept through the off-state minimum and at least
     0.5 V into the ambipolar branch, steps <= 25 mV;
   - chuck temperatures 300, 325, 350, 375, 400 K (at least 4 inside 295-405 K, the window
     the model was evaluated in), stabilised >= 10 min each;
   - check that the gate current stays at least ten times below the drain current at the
     off-state point; otherwise the point measures gate leakage, not the channel.
   - Repeat the 300 K curve at the end to rule out drift or annealing during the run.
3. **Output curves** (I_D versus V_DS) at one ambipolar gate bias, at 300 K, to check the
   drain-bias dependence.

## Data format

`data/holdout/measured.csv` (template: `measured_template.csv`), one row per point:

| column        | unit  | meaning                                       |
|---------------|-------|-----------------------------------------------|
| device_id     | -     | unique per device                             |
| T_K           | K     | chuck temperature                             |
| V_GS_V        | V     | gate-source voltage                           |
| V_DS_V        | V     | drain-source voltage                          |
| I_D_A_per_um  | A/um  | drain current normalised to the device width  |

`data/holdout/devices.yaml` (template: `devices_template.yaml`): per device the measured D_it,
its bracket, the method and the split name.

## Scoring

    python -m src.validation.holdout score --meas data/holdout/measured.csv --devices data/holdout/devices.yaml

For every device the script fits E_a at the off-state point (the V_GS of minimum current at the
temperature nearest 300 K) and at every other gate voltage (`results/holdout/ea_measured.csv`).
For every split it fits the log-log slope of the 300 K off-state current against D_it. It
lists which trap variants are consistent with both (`results/holdout/verdict.csv`; tolerances in
`configs/holdout.yaml`) and states whether the surviving variants put the techniques
trap-limited at the measured D_it: **holds**, **fails**, **not settled**, or **model class
rejected**.

## Metrics

The model current is linear in D_it, I = I_0 + a D_it. A linear fit of the 300 K off-state
current against the measured D_it of the splits, for each design, therefore gives the paper's
metrics directly, without separating BTBT and TAT components: D_x = I_0^k / a^k and
S_inf = log10(a^ref / a^k). With three splits the fit also tests the linearity. If a^k is not
resolved from zero, only a lower bound on D_x follows (the weak-enhancement outcome). Report
both with confidence intervals that propagate the D_it bracket and the device-to-device
spread. This fit is not part of the scoring script.

Raw data may be kept private; the scoring output can be published without it.
