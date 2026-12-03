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
