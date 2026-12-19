import numpy as np
import pandas as pd


def calculate_forecast_metrics(
    evaluation_data,
    actual_column="sales",
    forecast_column="forecast",
):
    """
    Calculate standard forecasting evaluation metrics.

    Parameters
    ----------
    evaluation_data : pandas.DataFrame
        DataFrame containing actual and forecast values.
    actual_column : str
        Column containing observed demand.
    forecast_column : str
        Column containing predicted demand.

    Returns
    -------
    dict
        MAE, RMSE, and WAPE metrics.
    """

    evaluation = evaluation_data[
        [actual_column, forecast_column]
    ].dropna().copy()

    if evaluation.empty:
        raise ValueError(
            "No valid observations are available for forecast evaluation."
        )

    actual = evaluation[actual_column].to_numpy(dtype=float)
    forecast = evaluation[forecast_column].to_numpy(dtype=float)

    errors = actual - forecast

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    actual_total = np.abs(actual).sum()

    if actual_total == 0:
        wape = np.nan
    else:
        wape = (
            np.abs(errors).sum()
            / actual_total
            * 100
        )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
    }


def evaluate_forecast(
    actual,
    forecast,
):
    """
    Evaluate actual and forecast arrays using standard demand metrics.

    This wrapper provides a simple interface for direct array evaluation.
    """

    evaluation_data = pd.DataFrame(
        {
            "sales": actual,
            "forecast": forecast,
        }
    )

    return calculate_forecast_metrics(
        evaluation_data,
        actual_column="sales",
        forecast_column="forecast",
    )