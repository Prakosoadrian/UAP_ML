# Model Integrity Report (PHASE 9)

- **Artifacts Directory**: `academic_performance_artifacts\academic_performance_artifacts`
- **Canonical Features (5)**: `Student Age, Student year, Father Degree, Mother Degree, Education Type`
- **Label Mapping**: `0 = Rendah`, `1 = Sedang`, `2 = Tinggi`
- **Artifacts Modified**: **NO** (read-only audit)

## LSTM Artifacts
| File | Exists | Size | SHA-256 (prefix) |
|---|:---:|---:|---|
| `lstm_model.keras` | Yes | `0.3910 MB` | `052ef9cc4f6e7cde` |
| `lstm_preprocessor.joblib` | Yes | `0.0041 MB` | `60618ff701bf5e9a` |

- **Runtime Load Status**: `available = True` | `source = local (torch, exact_params_fallback)`

## BERT Artifacts
| File | Exists | Size | SHA-256 (prefix) |
|---|:---:|---:|---|
| `config.json` | Yes | `0.0009 MB` | `805486800ad1ee9a` |
| `model.safetensors` | Yes | `417.6728 MB` | `ead6bcb01fecc26f` |
| `tokenizer.json` | Yes | `0.6785 MB` | `79ea220416a57ca8` |
| `tokenizer_config.json` | Yes | `0.0003 MB` | `e1c2a61a99bda00f` |
| `training_args.bin` | Yes | `0.0050 MB` | `cc35b0cc1e8d9946` |

- **Runtime Load Status**: `available = True` | `source = local`
