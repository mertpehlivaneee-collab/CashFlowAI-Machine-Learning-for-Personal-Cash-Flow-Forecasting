# Upload Integration Summary

## Result

The teammate handover was integrated selectively. The project received the new
Streamlit upload page, CSV validation adapter, CatBoost inference model, and the
XGBoost/CatBoost experiment folders. The ZIP's bundled `.venv`, bytecode,
CatBoost logs, and duplicate copies of existing data were not extracted into
the project root.

## Missing and corrected handover items

The handover stated that a synthetic sample CSV was included, but the ZIP did
not contain it. A new synthetic sample was created at
`cashflowai_sample_transactions.csv`.

The initial integration test exposed these issues:

- `rolling_8_std_eur` used a sample standard deviation (`ddof=1`) while the
  verified training pipeline uses population standard deviation (`ddof=0`).
- Zero-filled weekly reindexing failed with pandas Arrow string columns.
- Infinite transaction amounts were not rejected explicitly.

All three issues were corrected.

## Sample inference

The sample CSV contains 43 transactions and three synthetic customers:

| Customer | Last complete week | Forecast week | Predicted net flow |
| --- | --- | --- | ---: |
| `SAMPLE001` | 2024-02-19 | 2024-02-26 | 1217.77 EUR |
| `SAMPLE002` | 2024-02-19 | 2024-02-26 | -26.25 EUR |
| `SAMPLE003` | 2024-02-19 | 2024-02-26 | 2975.19 EUR |

No customer was skipped.

## Feature parity

The upload adapter was compared with one deterministic verified training row
for all 20 CatBoost inputs. Maximum absolute difference was
`1.4210854715202004e-14`, below the `1e-9` tolerance. The check is reproducible
with:

```powershell
.\.venv\Scripts\python.exe -B scripts\check_upload_feature_parity.py
```

This result verifies the selected comparison row. It is not a full-population
audit of every possible upload date range.

## Model status

The CatBoost upload model remains experimental. It uses 20 features instead of
the frozen primary 18-predictor LightGBM contract and was evaluated after the
primary test split was opened. The selected LightGBM model remains the
confirmatory deployment model.
