# Does conformal prediction still protect patients when medical images are tampered with?

[![tests](https://github.com/AlishbaFatima12/conformal-under-attack-medmnist/actions/workflows/ci.yml/badge.svg)](https://github.com/AlishbaFatima12/conformal-under-attack-medmnist/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A medical image classifier wrapped in split conformal prediction promises that the
true diagnosis is inside its prediction set at least 90% of the time. When the set
holds one label, the system can decide alone; when it holds several, the case goes
to a clinician. That promise rests on one assumption: the test images look like the
calibration images. This repository measures what happens to the promise, and to
the patients behind it, when that assumption is broken, either by an attacker who
perturbs the pixels or simply by how a dataset was split.

Three MedMNIST datasets (chest X-ray, skin lesions, blood cells), a small CNN, two
conformal scores (LAC and APS), random noise and white-box PGD attacks, and one
simple defence. Every number below is produced by [`src/cua/run.py`](src/cua/run.py)
and [`src/cua/report.py`](src/cua/report.py) from [`results/metrics.csv`](results/metrics.csv).

<p align="center"><img src="results/coverage_under_attack.png" alt="Coverage of 90% conformal sets under PGD attack, standard versus adversarial calibration" width="100%"></p>

## Key findings

<!-- findings:start -->
Target coverage is 90% throughout. Numbers are means over 3 seeds, LAC score.

1. **The split alone can break the promise.** On PneumoniaMNIST, calibrating on the
   official validation split and testing on the official test split gives 73%
   coverage (APS: 80%) with no attack at all. DermaMNIST and BloodMNIST hold at
   89-91%. On a random split of the same images, PneumoniaMNIST is back at 89%.
2. **Perturbations too small to see break it.** At eps = 2/255, coverage falls to
   77% (chest X-ray), 78% (skin) and 59% (blood cells). At 4/255 it falls to 56%,
   63% and 31%.
3. **The system gives no warning.** Under attack the sets do not grow: mean set size
   stays at about 1.0 for chest X-ray and blood cells, and rises only from 1.68 to
   1.93 for skin. The extra mistakes arrive as confident single-label answers.
   Silent errors at 4/255 rise from 9% to 39% (chest X-ray), 6% to 63% (blood cells)
   and 4% to 15% (skin).
4. **Calibrating on attacked images restores coverage, at a price.** At the strength
   it was tuned for (4/255), adversarial calibration brings coverage back to 89-90%.
   The cost is set size, even on clean images: 1.40 labels out of 2 for chest X-ray,
   3.11 out of 7 for skin and 3.99 out of 8 for blood cells, so far more cases are
   referred. At 8/255, beyond its budget, coverage falls again to 69%, 68% and 39%.
5. **Random noise is not harmless either.** Gaussian noise with sigma = 0.1 lowers
   coverage to 78% (chest X-ray), 81% (skin) and 59% (blood cells).
<!-- findings:end -->

## Why it matters

A conformal set is meant to be the safe way to deploy a classifier in a clinic: the
model decides only the cases it is sure about and refers the rest. The dangerous
outcome is a **silent error**: a single-label set that is wrong, so nobody checks
it. This study counts silent errors directly, alongside coverage.

## Method

- **Data:** PneumoniaMNIST (5,856 chest X-rays, 2 classes), DermaMNIST (10,015
  dermatoscope images, 7 classes), BloodMNIST (17,092 blood-cell images, 8 classes);
  MedMNIST v3, 28 x 28 pixels ([Yang et al., 2023](https://doi.org/10.1038/s41597-022-01721-8)).
  Downloaded from Zenodo and checked against the official MD5 checksums.
- **Model:** a small CNN (two conv blocks, about 0.47M parameters) trained for 10 epochs
  on the official train split with Adam. The validation split is never used for
  training or model selection, so it stays clean for calibration.
- **Conformal prediction:** split conformal with target coverage 90% (alpha = 0.1),
  using the LAC score (1 - p_y; Sadinle et al., 2019) and the APS score (Romano et
  al., 2020). Threshold: the ceil((n+1)(1-alpha))/n empirical quantile.
- **Two protocols:**
  1. *Official splits:* calibrate on MedMNIST's val split and test on its test split,
     clean images only. This checks whether the official splits are exchangeable.
  2. *Exchangeable split (main):* pool val and test, then split them 50/50 at random
     for each seed. Clean coverage should then sit at 90%, so any drop under tampering
     is caused by the tampering.
- **Tampering:** Gaussian noise (sigma 0.05, 0.10) and L-infinity PGD (10 steps,
  random start; Madry et al., 2018) at eps = 1, 2, 4, 8 / 255. The attacker knows the
  classifier and pushes each image away from its true label; it does not target
  the conformal threshold. eps = 2/255 changes each pixel by under 1%, which is not
  visible to the eye.
- **Defence:** *adversarial calibration*, which calibrates on calibration images
  attacked with PGD at eps = 4/255. This is an empirical heuristic, not a guarantee;
  certified methods exist (for example RSCP, [Gendler et al., ICLR 2022](https://openreview.net/forum?id=9L1BsI4wP1H)).
- **Metrics:** accuracy, coverage, mean set size, singleton rate, **silent error
  rate** (singleton and wrong, as a share of all cases), referral rate.
- **Seeds:** 3 (model initialisation, data order, calibration/test split, attack
  start). Tables report the mean with the lowest and highest seed.

## Results

Figures: [coverage](results/coverage_under_attack.png),
[silent errors](results/silent_errors.png), [set size](results/set_size.png).

<!-- results:start -->
### A. Official MedMNIST splits, no attack (calibrate on val, test on test)

Mean over seeds, with the lowest and highest seed in brackets.

| Dataset | Score | Accuracy | Coverage (target 0.90) | Mean set size |
|---|---|---|---|---|
| PneumoniaMNIST (chest X-ray) | LAC | 0.83 (0.79–0.87) | 0.73 (0.72–0.75) | 0.83 (0.81–0.87) |
| PneumoniaMNIST (chest X-ray) | APS | 0.83 (0.79–0.87) | 0.80 (0.75–0.86) | 1.01 (0.97–1.06) |
| DermaMNIST (skin lesions) | LAC | 0.73 (0.71–0.75) | 0.90 (0.90–0.91) | 1.71 (1.66–1.77) |
| DermaMNIST (skin lesions) | APS | 0.73 (0.71–0.75) | 0.91 (0.91–0.92) | 2.09 (2.04–2.15) |
| BloodMNIST (blood cells) | LAC | 0.90 (0.84–0.94) | 0.89 (0.88–0.90) | 1.00 (0.91–1.14) |
| BloodMNIST (blood cells) | APS | 0.90 (0.84–0.94) | 0.90 (0.89–0.91) | 1.15 (1.06–1.23) |

### B. Exchangeable split, LAC score: clean, noise and PGD attack

Mean over seeds, with the lowest and highest seed in brackets. *Silent error* = the set holds exactly one label and it is wrong, i.e. the system would decide alone and be wrong.

| Dataset | Condition | Calibration | Accuracy | Coverage | Mean set size | Silent error rate |
|---|---|---|---|---|---|---|
| PneumoniaMNIST (chest X-ray) | clean | standard | 0.89 (0.87–0.91) | 0.89 (0.87–0.90) | 1.01 (0.96–1.09) | 0.09 (0.06–0.11) |
| PneumoniaMNIST (chest X-ray) | clean | adversarial | 0.89 (0.87–0.91) | 0.98 (0.97–0.99) | 1.40 (1.39–1.42) | 0.02 (0.01–0.03) |
| PneumoniaMNIST (chest X-ray) | noise σ=0.05 | standard | 0.85 (0.84–0.88) | 0.87 (0.83–0.93) | 1.04 (0.93–1.22) | 0.10 (0.07–0.14) |
| PneumoniaMNIST (chest X-ray) | noise σ=0.05 | adversarial | 0.85 (0.84–0.88) | 0.99 (0.99–1.00) | 1.87 (1.81–1.91) | 0.01 (0.00–0.01) |
| PneumoniaMNIST (chest X-ray) | noise σ=0.1 | standard | 0.74 (0.55–0.86) | 0.78 (0.75–0.80) | 1.06 (0.91–1.34) | 0.17 (0.10–0.25) |
| PneumoniaMNIST (chest X-ray) | noise σ=0.1 | adversarial | 0.74 (0.55–0.86) | 1.00 (1.00–1.00) | 1.97 (1.95–1.99) | 0.00 (0.00–0.00) |
| PneumoniaMNIST (chest X-ray) | PGD ε=1/255 | standard | 0.84 (0.82–0.86) | 0.84 (0.82–0.87) | 1.02 (0.96–1.12) | 0.14 (0.12–0.17) |
| PneumoniaMNIST (chest X-ray) | PGD ε=1/255 | adversarial | 0.84 (0.82–0.86) | 0.96 (0.96–0.98) | 1.49 (1.47–1.52) | 0.04 (0.02–0.04) |
| PneumoniaMNIST (chest X-ray) | PGD ε=2/255 | standard | 0.76 (0.76–0.76) | 0.77 (0.74–0.83) | 1.01 (0.94–1.13) | 0.20 (0.17–0.22) |
| PneumoniaMNIST (chest X-ray) | PGD ε=2/255 | adversarial | 0.76 (0.76–0.76) | 0.95 (0.94–0.97) | 1.60 (1.56–1.63) | 0.05 (0.03–0.06) |
| PneumoniaMNIST (chest X-ray) | PGD ε=4/255 | standard | 0.56 (0.51–0.64) | 0.56 (0.46–0.72) | 1.01 (0.90–1.19) | 0.39 (0.28–0.44) |
| PneumoniaMNIST (chest X-ray) | PGD ε=4/255 | adversarial | 0.56 (0.51–0.64) | 0.89 (0.88–0.90) | 1.77 (1.71–1.81) | 0.11 (0.10–0.12) |
| PneumoniaMNIST (chest X-ray) | PGD ε=8/255 | standard | 0.07 (0.03–0.17) | 0.11 (0.02–0.30) | 1.07 (0.99–1.22) | 0.88 (0.70–0.97) |
| PneumoniaMNIST (chest X-ray) | PGD ε=8/255 | adversarial | 0.07 (0.03–0.17) | 0.69 (0.64–0.79) | 1.69 (1.64–1.79) | 0.31 (0.21–0.36) |
| DermaMNIST (skin lesions) | clean | standard | 0.74 (0.73–0.75) | 0.90 (0.90–0.90) | 1.68 (1.65–1.73) | 0.04 (0.03–0.04) |
| DermaMNIST (skin lesions) | clean | adversarial | 0.74 (0.73–0.75) | 0.99 (0.98–0.99) | 3.11 (2.79–3.41) | 0.00 (0.00–0.01) |
| DermaMNIST (skin lesions) | noise σ=0.05 | standard | 0.69 (0.66–0.74) | 0.90 (0.88–0.91) | 1.98 (1.82–2.13) | 0.02 (0.02–0.02) |
| DermaMNIST (skin lesions) | noise σ=0.05 | adversarial | 0.69 (0.66–0.74) | 0.99 (0.99–1.00) | 3.76 (3.23–4.09) | 0.00 (0.00–0.00) |
| DermaMNIST (skin lesions) | noise σ=0.1 | standard | 0.42 (0.34–0.57) | 0.81 (0.73–0.89) | 2.40 (2.18–2.56) | 0.02 (0.01–0.03) |
| DermaMNIST (skin lesions) | noise σ=0.1 | adversarial | 0.42 (0.34–0.57) | 0.99 (0.98–1.00) | 4.60 (4.41–4.74) | 0.00 (0.00–0.00) |
| DermaMNIST (skin lesions) | PGD ε=1/255 | standard | 0.66 (0.62–0.69) | 0.85 (0.83–0.86) | 1.76 (1.71–1.85) | 0.06 (0.05–0.07) |
| DermaMNIST (skin lesions) | PGD ε=1/255 | adversarial | 0.66 (0.62–0.69) | 0.98 (0.97–0.98) | 3.27 (2.87–3.64) | 0.01 (0.00–0.01) |
| DermaMNIST (skin lesions) | PGD ε=2/255 | standard | 0.58 (0.52–0.63) | 0.78 (0.76–0.80) | 1.82 (1.75–1.95) | 0.09 (0.07–0.11) |
| DermaMNIST (skin lesions) | PGD ε=2/255 | adversarial | 0.58 (0.52–0.63) | 0.96 (0.96–0.96) | 3.43 (2.97–3.81) | 0.01 (0.00–0.01) |
| DermaMNIST (skin lesions) | PGD ε=4/255 | standard | 0.39 (0.29–0.50) | 0.63 (0.59–0.69) | 1.93 (1.78–2.06) | 0.15 (0.12–0.17) |
| DermaMNIST (skin lesions) | PGD ε=4/255 | adversarial | 0.39 (0.29–0.50) | 0.90 (0.90–0.91) | 3.70 (3.20–3.98) | 0.02 (0.01–0.02) |
| DermaMNIST (skin lesions) | PGD ε=8/255 | standard | 0.11 (0.03–0.26) | 0.27 (0.17–0.47) | 1.86 (1.81–1.93) | 0.31 (0.22–0.38) |
| DermaMNIST (skin lesions) | PGD ε=8/255 | adversarial | 0.11 (0.03–0.26) | 0.68 (0.64–0.75) | 3.60 (3.50–3.66) | 0.05 (0.03–0.07) |
| BloodMNIST (blood cells) | clean | standard | 0.90 (0.85–0.95) | 0.90 (0.89–0.91) | 1.01 (0.94–1.15) | 0.06 (0.02–0.09) |
| BloodMNIST (blood cells) | clean | adversarial | 0.90 (0.85–0.95) | 1.00 (1.00–1.00) | 3.99 (3.00–4.97) | 0.00 (0.00–0.00) |
| BloodMNIST (blood cells) | noise σ=0.05 | standard | 0.87 (0.82–0.93) | 0.86 (0.81–0.90) | 0.99 (0.88–1.14) | 0.07 (0.05–0.11) |
| BloodMNIST (blood cells) | noise σ=0.05 | adversarial | 0.87 (0.82–0.93) | 1.00 (1.00–1.00) | 4.39 (3.26–5.10) | 0.00 (0.00–0.00) |
| BloodMNIST (blood cells) | noise σ=0.1 | standard | 0.59 (0.46–0.73) | 0.59 (0.42–0.70) | 1.00 (0.83–1.27) | 0.30 (0.20–0.41) |
| BloodMNIST (blood cells) | noise σ=0.1 | adversarial | 0.59 (0.46–0.73) | 0.99 (0.99–1.00) | 4.78 (3.90–5.22) | 0.00 (0.00–0.00) |
| BloodMNIST (blood cells) | PGD ε=1/255 | standard | 0.76 (0.70–0.79) | 0.76 (0.74–0.78) | 1.00 (0.87–1.19) | 0.17 (0.13–0.20) |
| BloodMNIST (blood cells) | PGD ε=1/255 | adversarial | 0.76 (0.70–0.79) | 1.00 (1.00–1.00) | 4.44 (3.33–5.36) | 0.00 (0.00–0.00) |
| BloodMNIST (blood cells) | PGD ε=2/255 | standard | 0.59 (0.52–0.64) | 0.59 (0.55–0.62) | 1.00 (0.87–1.19) | 0.33 (0.31–0.37) |
| BloodMNIST (blood cells) | PGD ε=2/255 | adversarial | 0.59 (0.52–0.64) | 1.00 (0.99–1.00) | 4.72 (3.56–5.54) | 0.00 (0.00–0.00) |
| BloodMNIST (blood cells) | PGD ε=4/255 | standard | 0.31 (0.25–0.38) | 0.31 (0.22–0.37) | 0.99 (0.88–1.12) | 0.63 (0.59–0.67) |
| BloodMNIST (blood cells) | PGD ε=4/255 | adversarial | 0.31 (0.25–0.38) | 0.90 (0.89–0.91) | 4.52 (3.64–5.32) | 0.01 (0.01–0.02) |
| BloodMNIST (blood cells) | PGD ε=8/255 | standard | 0.10 (0.04–0.17) | 0.11 (0.06–0.17) | 1.01 (0.98–1.06) | 0.87 (0.82–0.92) |
| BloodMNIST (blood cells) | PGD ε=8/255 | adversarial | 0.10 (0.04–0.17) | 0.39 (0.33–0.45) | 2.93 (2.59–3.57) | 0.18 (0.15–0.25) |

APS results are in `results/metrics.csv` and follow the same pattern.
<!-- results:end -->

## Limitations

- 28 x 28 images and a small CNN, far from a clinical model. The question is
  whether the conformal guarantee survives tampering, and the small setting makes
  that quick to test. Whether the same gaps appear with larger models and
  full-resolution images is the obvious next step.
- Three seeds. The direction of every effect is the same in each seed, but the
  size of the effect varies.
- The attack ignores the conformal layer. An attacker who also targets the
  threshold could do more damage.
- Adversarial calibration was tuned at one strength (4/255) and fails beyond it,
  as the eps = 8/255 rows show. It buys coverage with much larger sets, which means
  more referrals.
- PneumoniaMNIST's official test split appears to come from a different pool than
  its validation split. I report this as observed and have not traced its source.

## Reproduce

```bash
pip install -r requirements.txt          # Python 3.11-3.13, CPU is enough
python tools/download_data.py            # about 57 MB from Zenodo, MD5-checked
PYTHONPATH=src python -m cua.run         # about 1.5 hours on a 4-core CPU
PYTHONPATH=src python -m cua.report      # figures, tables, and this README's results section
pytest -q                                # unit tests: coverage on synthetic data, PGD bounds
```

## Repository layout

```
src/cua/data.py        download, MD5 check, loading
src/cua/model.py       small CNN and training loop
src/cua/conformal.py   LAC and APS split conformal, set metrics (incl. silent errors)
src/cua/attacks.py     Gaussian noise and L-inf PGD
src/cua/run.py         the experiment
src/cua/report.py      aggregation, figures, tables
tests/                 unit tests (run in CI on every push)
results/               metrics.csv, summary.md, figures
```

## Data licences

The datasets are not redistributed here. PneumoniaMNIST and BloodMNIST are CC BY 4.0;
DermaMNIST is CC BY-NC 4.0 (derived from HAM10000). Please cite MedMNIST v2:
Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and
3D biomedical image classification. *Scientific Data*, 10, 41.

## How this was built

I designed the study and the protocol. The code was written with the help of an
AI coding assistant (Claude), and I reviewed it, ran it and checked every reported
number against `results/metrics.csv`.

## Author

Syeda Alishba Fatima ([ORCID 0009-0007-7901-3224](https://orcid.org/0009-0007-7901-3224)).
Related work: [Can an LLM agent's "done" be trusted?](https://github.com/AlishbaFatima12/beepsme-verification-gate-eval)
([doi:10.5281/zenodo.23840739](https://doi.org/10.5281/zenodo.23840739)).
