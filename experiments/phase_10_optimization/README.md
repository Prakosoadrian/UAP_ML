# Phase 10 — Advanced LSTM & BERT Optimization

Self-contained, reproducible experiment directory evaluating controlled **LSTM** (Keras 3 + PyTorch CPU backend) and **BERT** (fine-tuned from saved checkpoint under documented CPU budget) optimization across three strictly separated scenarios:

- **Scenario A (`scenario_A_demographic/`)**: 5 demographic features → `target_all` (valid prediction).
- **Scenario B (`scenario_B_early_academic/`)**: 5 demographic + `Subject_1..5` → `target_6_10` (valid prediction, zero overlap).
- **Scenario C (`scenario_C_full_academic/`)**: 5 demographic + `Subject_1..10` → `target_all` (**`target-derived classification`** — 100% mathematical overlap).

See [final_report.md](final_report.md) and [comparison/performance_analysis.md](comparison/performance_analysis.md) for complete tables and findings.

```bash
python experiments/phase_10_optimization/run_phase10.py
```
