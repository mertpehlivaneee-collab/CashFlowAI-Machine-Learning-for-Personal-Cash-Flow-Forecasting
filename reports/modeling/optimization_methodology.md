# Optimization Methodology

The frozen 18-feature LightGBM model is the primary ML reference. A persistent
Optuna study uses seed 202401 and a MedianPruner. Sixty-four broad trials are
split evenly across squared-error, absolute-error, Huber and Fair objectives.
Each broad trial uses two customer-grouped folds from the training split. The
best configuration for each objective is re-evaluated with the full five-fold
customer-grouped protocol.

Official validation customers select the final candidate using MAE, then RMSE.
A 0.1% practical tie tolerance favors simpler and faster candidates. Test rows
remain unavailable until the model-selection decision and test-unlock files are
written.

Calibration uses training-only out-of-fold residuals. Prediction intervals use
5% and 95% training OOF residual offsets. Negative-cash-flow alert thresholds
are optimized on validation F1 and remain separate from regression metrics.
