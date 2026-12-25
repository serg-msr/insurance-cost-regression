import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def regression_metrics(X_train, X_test, y_train, y_test, model):
    """Compute train and test metrics (MAE, RMSE, R²) for a fitted model.

    Args:
        X_train: pd.DataFrame
        X_test: pd.DataFrame
        y_train: pd.Series
        y_test: pd.Series
        model: already fitted model with a predict method

    Returns:
        pd.DataFrame: rows "train" and "test", columns "mae", "rmse", "r2".
    """
    metrics = pd.DataFrame(
        {
            "train": calculate_metrics(y_train, model.predict(X_train)),
            "test": calculate_metrics(y_test, model.predict(X_test)),
        }
    )

    return metrics.T


def calculate_metrics(y_true, y_pred):
    """Compute MAE, RMSE and R² for one set of predictions.

    Args:
        y_true: pd.Series
        y_pred: np.ndarray

    Returns:
        dict[str, float]: keys "mae", "rmse", "r2".
    """

    return {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
    }