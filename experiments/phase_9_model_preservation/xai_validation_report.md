# Explainable AI Validation Report (PHASE 9)

Both LSTM and BERT were validated using live forward passes via **Exact Feature Perturbation**.
Values represent model sensitivity only, NOT causal effects.

## LSTM
- **Method**: Exact Feature Perturbation (Counterfactual Sensitivity)
- **Target Class**: `Sedang` (base score `33.38%`)
- **Features Tested**: `5 / 5`
- **Most Sensitive Feature**: `Mother Degree`

| Feature | Value | Mean Delta | Direction | Variants |
|---|---|---:|---|---:|
| `Mother Degree` | `Master` | `-0.0115 pp` | `Decreases score` | `3` |
| `Father Degree` | `Bachelor` | `+0.0078 pp` | `Increases score` | `3` |
| `Student Age` | `16` | `-0.0058 pp` | `Decreases score` | `5` |
| `Student year` | `Year 10` | `-0.0047 pp` | `Decreases score` | `3` |
| `Education Type` | `IB` | `-0.0038 pp` | `Decreases score` | `2` |

## BERT
- **Method**: Exact Feature Perturbation (Counterfactual Sensitivity)
- **Target Class**: `Rendah` (base score `33.44%`)
- **Features Tested**: `5 / 5`
- **Most Sensitive Feature**: `Education Type`

| Feature | Value | Mean Delta | Direction | Variants |
|---|---|---:|---|---:|
| `Education Type` | `IB` | `+0.1062 pp` | `Increases score` | `2` |
| `Mother Degree` | `Master` | `-0.0121 pp` | `Decreases score` | `3` |
| `Father Degree` | `Bachelor` | `-0.0066 pp` | `Decreases score` | `3` |
| `Student Age` | `16` | `-0.0012 pp` | `Decreases score` | `5` |
| `Student year` | `Year 10` | `-0.0000 pp` | `Minimal / Neutral` | `3` |
