import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.features.forecasting_features import create_forecast_features


def run_tuned_lgbm_backtest(
    origin_date,
    horizon,
    data,
    feature_columns,
    categorical_features,
    model_params,
):
    """
    Train LightGBM at one historical forecast origin and
    generate a recursive forecast for the requested horizon.

    The model is trained only on observations available
    up to the forecast origin. Forecasts are generated
    one day at a time so that previous predictions are used
    for future lag and rolling demand features.

    Parameters
    ----------
    origin_date : str or pandas.Timestamp
        Historical forecast origin.
    horizon : int
        Number of future days to forecast.
    data : pandas.DataFrame
        Modeling dataset containing historical observations
        and the required future forecast context.
    feature_columns : list
        Model input features.
    categorical_features : list
        Categorical feature columns to encode.
    model_params : dict
        Parameters for the LightGBM regressor.

    Returns
    -------
    pandas.DataFrame
        Recursive forecasts containing date, store, family,
        and forecast columns.
    """

    origin_date = pd.Timestamp(origin_date)

    forecast_dates = pd.date_range(
        origin_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )

    origin_train = data[
        data["date"] <= origin_date
    ].copy()

    origin_train = origin_train.dropna(
        subset=feature_columns
    ).copy()

    origin_model_input = origin_train[
        feature_columns
    ].copy()

    origin_model_input[
        categorical_features
    ] = (
        origin_model_input[
            categorical_features
        ]
        .apply(
            lambda col: col.astype("category").cat.codes
        )
    )

    model = LGBMRegressor(
        **model_params
    )

    model.fit(
        origin_model_input[feature_columns],
        origin_train["sales"],
    )

    recursive_history = (
        origin_train[
            [
                "date",
                "store_nbr",
                "family",
                "sales",
            ]
        ]
        .copy()
        .sort_values(
            [
                "store_nbr",
                "family",
                "date",
            ]
        )
        .reset_index(drop=True)
    )

    recursive_demand_features = [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
        "rolling_std_28",
    ]

    origin_forecasts = []

    for forecast_date in forecast_dates:

        day_context = data[
            data["date"] == forecast_date
        ].copy()

        if day_context.empty:
            raise ValueError(
                f"No forecast context available for "
                f"{forecast_date}."
            )

        day_demand_features = create_forecast_features(
            recursive_history,
            day_context[
                [
                    "date",
                    "store_nbr",
                    "family",
                ]
            ].copy(),
        )

        day_context = day_context.drop(
            columns=recursive_demand_features,
            errors="ignore",
        )

        day_context = day_context.merge(
            day_demand_features,
            on=[
                "date",
                "store_nbr",
                "family",
            ],
            how="left",
            validate="one_to_one",
        )

        missing_features = (
            day_context[
                feature_columns
            ]
            .isna()
            .sum()
            .sum()
        )

        if missing_features > 0:
            raise ValueError(
                f"Missing model features for "
                f"{forecast_date}: "
                f"{missing_features}"
            )

        forecast_keys = day_context[
            [
                "date",
                "store_nbr",
                "family",
            ]
        ].copy()

        day_model_input = day_context[
            feature_columns
        ].copy()

        day_model_input[
            categorical_features
        ] = (
            day_model_input[
                categorical_features
            ]
            .apply(
                lambda col: col.astype("category").cat.codes
            )
        )

        day_predictions = model.predict(
            day_model_input[
                feature_columns
            ]
        )

        day_predictions = np.clip(
            day_predictions,
            0,
            None,
        )

        day_forecast = forecast_keys.copy()

        day_forecast["forecast"] = (
            day_predictions
        )

        origin_forecasts.append(
            day_forecast
        )

        recursive_history = pd.concat(
            [
                recursive_history,
                day_forecast.rename(
                    columns={
                        "forecast": "sales"
                    }
                )[
                    [
                        "date",
                        "store_nbr",
                        "family",
                        "sales",
                    ]
                ],
            ],
            ignore_index=True,
        )

    return pd.concat(
        origin_forecasts,
        ignore_index=True,
    )