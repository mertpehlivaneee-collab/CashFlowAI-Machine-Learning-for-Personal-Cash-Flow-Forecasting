
# 1. Executive summary

This report documents what happened when the teammate ZIP
`cashflow_with_UI_handover.zip` was reconciled with the existing CashFlowAI
repository. The source ZIP was not treated as a replacement project. It was
audited, selectively extracted and merged with the verified main branch.

The integration produced three verified additions:

1. XGBoost and CatBoost experiments using the frozen split.
2. A six-page Streamlit application with an experimental transaction CSV page.
3. A synthetic 43-row transaction CSV and a tested CSV-to-CatBoost inference path.

The original ZIP was not modified. Its SHA-256 was
`bf8ced165167a9a03967babda5a16a60f2fac44884cf00af306ef6f77530c50a`.

# 2. Archive audit and extraction policy

The ZIP contained **25,977 entries** and was **480,803,522 bytes**.

- `.venv` entries: 25,697
- Non-environment source/report entries after excluding bytecode and CatBoost logs: 262
- Archive path traversal warnings: none
- Existing data replacement: none

The bundled `.venv` targeted another Python environment and therefore was not
extracted into the project root. Bytecode, CatBoost logs and duplicate copies
of existing Parquet data were also excluded.

The existing project used Python **3.14.9**. Compatible wheels were installed and
pinned:

- `catboost==1.2.10`
- `xgboost==3.4.1`

# 3. Integration changes

The main application now contains a sixth page, `Upload Transactions`.
`upload_backend.py` performs:

- Required-column and data-type validation.
- Monday-Sunday weekly aggregation.
- Zero-activity week construction after first observation.
- Eight-week minimum-history validation.
- 20-feature generation.
- CatBoost model loading and inference.
- Customer-level prediction output.

The synthetic sample is `cashflowai_sample_transactions.csv`.

The handover text claimed that a sample CSV existed, but the received ZIP did
not contain it. The sample was therefore created locally from clearly synthetic
customer IDs and transactions.

IMAGE::reports/figures/dashboard/upload_transactions_current.png::Figure 1. Current Upload Transactions page before a CSV is selected.

# 4. Defects found and corrected

The integration was not accepted as a simple copy. Tests exposed and corrected
the following issues:

| Defect | Effect | Resolution |
| --- | --- | --- |
| Missing sample CSV | Handover claim could not be tested | Added a 43-row synthetic sample |
| `ddof=1` for rolling volatility | Upload features differed from training | Switched to population standard deviation `ddof=0` |
| Arrow string reindexing | Zero-activity week construction raised `TypeError` | Dropped string metadata before numeric weekly reindexing |
| Infinite amount accepted | Invalid monetary input could reach aggregation | Rejected all non-finite amounts |
| Wrong model-file reference in modeling pipeline | Future reruns could use a missing fingerprint path | Corrected to `lgbm_full18.txt` |

These are concurrency and reproducibility fixes, not cosmetic edits.

# 5. Additional model experiment results

| Model | Validation MAE | Test MAE | Test RMSE | Status |
| --- | ---: | ---: | ---: | --- |
| Frozen LightGBM | 738.480 | 730.997 | 1,630.175 | Confirmatory deployment model |
| CatBoost | 736.622 | 729.389 | 1,628.720 | Exploratory |
| XGBoost | 818.122 | 814.196 | 1,581.137 | Exploratory |

IMAGE::reports/figures/modeling/additional_experiments_comparison.png::Figure 2. Validation and test MAE for the frozen LightGBM reference and additional experiments.

CatBoost produced a slightly lower descriptive test MAE than the frozen
LightGBM model. This must not be presented as a new winning model because the
test set had already been opened for the original frozen selection protocol.
The additional experiments also use 20 inputs, including origin week index and
history week count, rather than the approved primary 18-predictor allow-list.

XGBoost produced lower descriptive test RMSE but a higher test MAE. This means
its errors were typically larger, while its largest squared errors were smaller.

# 6. CSV upload inference

The sample was processed successfully with no skipped customers.

| Customer | Last complete week | Forecast week | Predicted net flow |
| --- | --- | --- | ---: |
| `SAMPLE001` | 2024-02-19 | 2024-02-26 | 1,217.77 EUR |
| `SAMPLE002` | 2024-02-19 | 2024-02-26 | -26.25 EUR |
| `SAMPLE003` | 2024-02-19 | 2024-02-26 | 2,975.19 EUR |

IMAGE::reports/figures/dashboard/upload_transactions_results_current.png::Figure 3. Genuine browser rendering after uploading the synthetic CSV and generating three CatBoost forecasts.

# 7. Feature parity verification

A deterministic comparison case reconstructed the original training history
from a verified sampled transaction row. All 20 features were compared with the
frozen feature table:

- Features compared: **20**
- Maximum absolute difference: **1.421e-14**
- Tolerance: **1.0e-09**
- Result: **PASS**

This resolves the handover's stated pending question for the selected
deterministic row: the upload feature logic now matches the original training
pipeline in the tested case.

The check does not prove parity for every possible upload time range. It
verifies the implemented formulas and the selected comparison row.

# 8. Testing, GitHub and reconciliation

- Full test suite: **139 passed**
- Upload backend tests: PASS
- Upload feature parity tests: PASS
- Additional model metric reconciliation tests: PASS
- Six-page AppTest navigation: PASS
- `pip check`: PASS
- V2 preprocessing fingerprints: unchanged
- Git working tree: clean
- Original team commit preserved: `0912617`
- Local integration commit: `c5b914a`
- Normal merge commit: `f5a08c2`
- Final verification commit: `cabbb75`
- Remote branch: `origin/main`
- Force-push or history reset: none

The remote branch had advanced concurrently with the teammate's experiment
commit. Histories shared the same base and were reconciled with a normal merge.
The only conflict was `.gitignore`; the final rule combines both CatBoost-log
and local artifact exclusions. No source file was discarded.

# 9. Current risks and limitations

- CatBoost and XGBoost are exploratory because the primary test set was reused.
- The upload model is not the frozen 18-predictor LightGBM deployment model.
- CSV upload expects clean transaction-level data and does not infer missing context.
- Uploaded-date coverage outside the observed training period may be
  out-of-distribution.
- The sample acceptance does not replace human visual and usability review.
- The project remains an academic prototype on synthetic data and must not be
  used for real financial advice or credit decisions.

# 10. Recommended next actions

1. Decide with the team whether the upload prototype belongs in the final
   academic scope or remains an appendix.
2. Add the additional experiment results to the final report and presentation
   without changing the frozen deployment model.
3. Complete the manual dashboard acceptance checklist, including CSV upload.
4. Keep model binaries and row-level prediction exports local where practical.
5. Complete academic approval, reflection, rehearsal, Moodle and viva actions.

# 11. Conclusion

The teammate contribution was successfully integrated without replacing the
verified project. The original upload prototype required material corrections
before it could produce training-consistent features. After those corrections,
the CSV-to-CatBoost path works on synthetic data and the key feature-parity
question is answered for a deterministic training comparison case.
