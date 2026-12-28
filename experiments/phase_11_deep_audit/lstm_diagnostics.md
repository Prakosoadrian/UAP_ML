# LSTM Learning Diagnostics (PHASE 11)

## 1. Phase 10 Saved LSTM Collapse Audit (`n = 10,000` untouched test)

| Scenario | Accuracy | Macro F1 | Log Loss | Brier | Predicted Counts `[R, S, T]` | Single-Class Collapse? | Unique Inputs (in 2k dev) |
|---|---:|---:|---:|---:|---|:---:|---:|
| Scenario A | `0.3334` | `0.166692` | `1.098617` | `0.66667` | `[10000, 0, 0]` | `True` | `1101` |
| Scenario B | `0.3415` | `0.169711` | `1.098575` | `0.666642` | `[0, 0, 10000]` | `True` | `2000` |
| Scenario C *(target-derived)* | `0.9591` | `0.959031` | `0.096424` | `0.059555` | `[3488, 3298, 3214]` | `False` | `2000` |

## 2. Gradient & Weight Update Probe (3 Epochs, `n = 512`)

| Scenario | Loss Before | Loss Epoch 1 | Loss Epoch 3 | Total Weight L2 Delta | Weights Updated? |
|---|---:|---:|---:|---:|:---:|
| Scenario A | `1.099732` | `1.098524` | `1.096738` | `0.645202` | `True` |
| Scenario B | `1.099586` | `1.099019` | `1.097087` | `0.626156` | `True` |
| Scenario C | `1.099653` | `1.097991` | `1.091429` | `1.142226` | `True` |

## 3. Conclusion
Optimizer, loss function, and backpropagation all work properly (`weights_updated = True` in all 3 scenarios).
In Scenarios A and B, the model collapses to predicting a single majority class with probabilities tightly clustered around `0.333` (`LogLoss = 1.0986 ≈ ln 3`) because the input features carry near-zero predictive signal — NOT due to a broken LSTM implementation.
