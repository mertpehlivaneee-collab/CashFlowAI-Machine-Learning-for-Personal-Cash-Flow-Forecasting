# CashFlowAI Modeling Execution Log

- 2026-11-27T21:03:07.762226+00:00 | `start` | **RUNNING** | `{}`
- 2026-11-27T21:03:15.786718+00:00 | `data_contract` | **PASS** | `{"input_hashes": {"customer_week_panel.parquet": "f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc", "forecasting_features.parquet": "bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7", "preprocessing_completion_manifest.json": "396fa0b8d9392696021ee4d563b9744a4a7a2f4777173b46e1a7de21deac6dce", "split_manifest.parquet": "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"}}`
- 2026-11-27T21:26:02.086196+00:00 | `optuna` | **PASS** | `{"completed": 24, "trials": 64}`
- 2026-11-27T21:26:02.259996+00:00 | `failure` | **FAIL** | `{"error": "KeyError('bagging_freq')"}`
- 2026-11-27T21:26:18.778922+00:00 | `start` | **RUNNING** | `{}`
- 2026-11-27T21:26:27.884064+00:00 | `data_contract` | **PASS** | `{"input_hashes": {"customer_week_panel.parquet": "f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc", "forecasting_features.parquet": "bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7", "preprocessing_completion_manifest.json": "396fa0b8d9392696021ee4d563b9744a4a7a2f4777173b46e1a7de21deac6dce", "split_manifest.parquet": "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"}}`
- 2026-11-27T21:29:29.332441+00:00 | `grouped_cv` | **PASS** | `{"folds": 5}`
- 2026-11-27T21:36:17.984471+00:00 | `model_selection` | **FROZEN** | `{"selected_candidate": "lgb_calibrated_raw"}`
- 2026-11-27T21:36:47.336212+00:00 | `failure` | **FAIL** | `{"error": "ImportError('`Import tabulate` failed.  Use pip, conda, or your preferred package management tool to install the tabulate package.')"}`
- 2026-11-27T21:37:36.872538+00:00 | `failure` | **FAIL** | `{"error": "FileNotFoundError(2, 'No such file or directory')"}`
- 2026-11-27T21:37:53.436251+00:00 | `complete` | **PASS** | `{"selected_candidate": "lgb_calibrated_raw"}`
