# Machine Learning Analysis of Chaotic Time Series: Logistic Map and the Lorenz System

**CARE Conference 2026 · Paper ID: CARE-26-060**

Harshith Grandhi\*, Kesamsetty Lasya Lahari, Rayi Usha, Santhanalakshmi, Biswajit Das, Snigdhatanu Acharya, Ayan Kumar Banerjee

Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India
\*Corresponding author: harshith7103@gmail.com

---

## Overview

Chaotic systems are deterministic, yet a tiny error in the starting state grows exponentially at a rate set by the Lyapunov exponent λ. This means every forecast eventually fails. This project asks **which kind of machine learning model stays reliable the longest, and why**.

We benchmark five models on two classic chaotic systems, using identical data splits, step-by-step (autoregressive) forecasting and the same scoring:

| Model | Type | Idea |
|---|---|---|
| Random Forest | Data-driven | Averages many regression trees over the last 5 states |
| LSTM | Data-driven | Recurrent neural network over the last 5 states |
| Standard PINN | Physics-informed | Governing equation added to the **loss** |
| Residual PINN | Physics-informed | Known physics built into the **architecture**, plus a learned correction |
| Koopman EDMD | Operator-based | Polynomial features + one linear operator |

## Systems

| | Logistic map | Lorenz system |
|---|---|---|
| Equation | x<sub>n+1</sub> = r·x<sub>n</sub>(1 − x<sub>n</sub>), r = 3.9 | dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz (σ = 10, ρ = 28, β = 8/3) |
| Samples | 5,000 (from x<sub>0</sub> = 0.4) | 7,000 (RK4, dt = 0.01, from (1, 1, 1), after a 1,000-step warm-up) |
| Train / test | 4,000 / 1,000 (time order) | 4,000 / 3,000 (time order) |
| Lyapunov exponent λ | 0.503 per step | 0.009 per step |
| Robustness test | 9 non-overlapping windows from an unseen trajectory | 9 non-overlapping windows from an unseen trajectory |

## How a forecast is scored

- **Usable horizon h\***: number of steps until the forecast RMSE first exceeds 10% of the series' standard deviation (0.030 for the logistic map, 0.850 for Lorenz).
- Each result is reported for the main test run and as mean ± std over the 9 unseen test windows.
- Each model's error-growth rate is compared with λ to see whether chaos or the model itself limits the forecast.

## Key results

| Model | Logistic h\* (main) | Logistic h\* (9 windows) | Lorenz h\* (main) | Lorenz h\* (9 windows) |
|---|---|---|---|---|
| Random Forest | 12 | 13 ± 4 | 147 | 143 ± 107 |
| LSTM | 3 | 3 ± 2 | 54 | 33 ± 10 |
| Standard PINN | 7 | 10 ± 2 | 212 | 98 ± 58 |
| Residual PINN | **31** | **31 ± 7** | 215 | 250 ± 57 |
| Koopman EDMD | 7 | 9 ± 3 | **482** | **707 ± 211** |

1. **Logistic map:** Residual PINN gives the longest reliable forecast (31 steps), about three times the next-best model.
2. **Lorenz system:** Koopman EDMD gives the longest reliable forecast (707 ± 211 steps) and the lowest error at every horizon. It is the only model whose error grows at the chaos rate λ.
3. Embedding physics in the **architecture** outperforms adding it to the **loss** on both systems.
4. LSTM performs worst on both systems; 4,000 training points are insufficient for it.
5. A single test run can mislead: it overestimated the Standard PINN horizon twofold.

## Repository contents

```
chaotic_timeseries_benchmark.ipynb   Full pipeline: data, five models, evaluation, figures (with saved outputs)
requirements.txt                     Python packages needed
poster/                              CARE 2026 conference poster (PDF)
```

## How to run

**On Kaggle (recommended, as used for the paper)**
1. Create a new Kaggle notebook and choose *File → Import Notebook*, then select `chaotic_timeseries_benchmark.ipynb`.
2. Turn on the GPU: *Settings → Accelerator → GPU T4*.
3. *Run All*. Figures are saved to `./outputs` (logistic map) and `./outputs_lorenz` (Lorenz).

**Locally**
```bash
pip install -r requirements.txt
jupyter notebook chaotic_timeseries_benchmark.ipynb
```
The notebook runs on CPU too, but the LSTM and PINN training is much slower without a GPU.

## Citation

If you use this work, please cite:

> H. Grandhi, K. L. Lahari, R. Usha, Santhanalakshmi, B. Das, S. Acharya, A. K. Banerjee, "Machine Learning Analysis of Chaotic Time Series: Logistic Map and the Lorenz System," CARE Conference 2026, Paper ID CARE-26-060.
