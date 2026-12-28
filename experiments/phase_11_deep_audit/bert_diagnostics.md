# BERT Tokenization & Gradient Diagnostics (PHASE 11)

| Scenario | Min Tokens | Median Tokens | Max Tokens | Truncated @ 128 | Step-1 Loss | Classifier Grad Norm | Weight Delta | Gradients Flowing? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Scenario A (5 Demo) | `27` | `29.0` | `31` | `0` | `1.105582` | `1.808854` | `0.00096` | `True` |
| Scenario B (Demo + Subj 1–5) | `62` | `64.0` | `66` | `0` | `1.110467` | `2.119174` | `0.00096` | `True` |
| Scenario C (Demo + Subj 1–10) | `97` | `99.0` | `101` | `0` | `1.11203` | `1.449029` | `0.00096` | `True` |

- **Label Mapping Verified**: `{'0': 'Rendah', '1': 'Sedang', '2': 'Tinggi'}`
- **Truncation Risk**: **`0` truncated sequences** at `max_length = 128` across all three scenarios.
- **GPU Recommendation**: Because this machine is CPU-only (`cuda: False`), any future larger fine-tuning experiment (e.g., 10,000+ rows, 3 epochs) should be executed on a **Google Colab T4 GPU**, NOT forced on CPU.
- **Scientific Caveat**: Even with GPU acceleration, Scenarios A and B have near-zero statistical signal, so GPU fine-tuning is unlikely to lift accuracy meaningfully above ~33.3%.
