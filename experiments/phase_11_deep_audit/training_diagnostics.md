# Training Diagnostics Summary (PHASE 11)

- Both **LSTM** (`Keras 3 + PyTorch`) and **BERT** (`transformers`) pass live gradient and weight update checks.
- Zero truncation occurs at `max_length = 128` for BERT across Scenarios A, B, and C.
- Label mapping (`0=Rendah, 1=Sedang, 2=Tinggi`) and preprocessing feature order are consistent between training and inference.
- Single-class collapse in Phase 10 Scenarios A and B is a **data-signal phenomenon** (cross-entropy optimum under uniform noise), NOT a training bug.
