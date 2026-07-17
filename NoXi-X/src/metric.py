import numpy as np


def concordance_correlation_coefficient(y_true, y_pred, eps=1e-8):
    """Compute CCC after removing non-finite pairs."""

    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"CCC shape mismatch: labels={y_true.shape}, predictions={y_pred.shape}")
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if y_true.size == 0:
        raise ValueError("Cannot compute CCC without valid samples.")

    mean_true = y_true.mean()
    mean_pred = y_pred.mean()
    var_true = y_true.var()
    var_pred = y_pred.var()
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    return (2.0 * covariance) / (var_true + var_pred + (mean_true - mean_pred) ** 2 + eps)
