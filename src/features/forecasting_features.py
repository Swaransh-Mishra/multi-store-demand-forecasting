import pandas as pd


def create_forecast_features(
    history,
    forecast_rows,
    group_columns=("store_nbr", "family"),
    target_column="sales",
    lag_periods=(1, 7, 14, 28),
    rolling_windows=(7, 28),
):
    """
    Create forecasting features from historical demand and forecast rows.

    Demand-dependent features are calculated from the supplied history so that
    recursive forecasting can use previously generated predictions without
    introducing future-target leakage.

    Parameters
    ----------
    history : pandas.DataFrame
        Historical observations containing date, group columns, and target.
    forecast_rows : pandas.DataFrame
        Rows for which forecasting features are required.
    group_columns : tuple
        Columns identifying each independent demand series.
    target_column : str
        Historical demand column.
    lag_periods : tuple
        Lag periods to calculate.
    rolling_windows : tuple
        Rolling window sizes used for demand statistics.

    Returns
    -------
    pandas.DataFrame
        Forecast rows with lag and rolling demand features.
    """

    history = history.copy()
    forecast_rows = forecast_rows.copy()

    history["date"] = pd.to_datetime(history["date"])
    forecast_rows["date"] = pd.to_datetime(forecast_rows["date"])

    history = history.sort_values(
        list(group_columns) + ["date"]
    ).reset_index(drop=True)

    forecast_rows = forecast_rows.sort_values(
        list(group_columns) + ["date"]
    ).reset_index(drop=True)

    feature_frames = []

    for group_values, group_history in history.groupby(
        list(group_columns),
        observed=True,
    ):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        group_forecast = forecast_rows.copy()

        for column, value in zip(group_columns, group_values):
            group_forecast = group_forecast[
                group_forecast[column] == value
            ].copy()

        if group_forecast.empty:
            continue

        group_history = group_history.sort_values("date").copy()
        group_forecast = group_forecast.sort_values("date").copy()

        combined = pd.concat(
            [
                group_history[
                    ["date", target_column]
                ],
                group_forecast[
                    ["date"]
                ].assign(**{target_column: pd.NA}),
            ],
            ignore_index=True,
        )

        combined = (
            combined
            .drop_duplicates("date", keep="first")
            .sort_values("date")
            .reset_index(drop=True)
        )

        demand = combined[target_column]

        for lag in lag_periods:
            combined[f"lag_{lag}"] = demand.shift(lag)

        shifted_demand = demand.shift(1)

        for window in rolling_windows:
            combined[f"rolling_mean_{window}"] = (
                shifted_demand
                .rolling(window=window, min_periods=window)
                .mean()
            )

        if 28 in rolling_windows:
            combined["rolling_std_28"] = (
                shifted_demand
                .rolling(window=28, min_periods=28)
                .std()
            )

        demand_features = combined[
            combined["date"].isin(group_forecast["date"])
        ].copy()

        feature_columns = [
            column
            for column in demand_features.columns
            if column.startswith("lag_")
            or column.startswith("rolling_")
        ]

        demand_features = demand_features[
            ["date"] + feature_columns
        ]

        group_forecast = group_forecast.merge(
            demand_features,
            on="date",
            how="left",
            validate="one_to_one",
        )

        feature_frames.append(group_forecast)

    if not feature_frames:
        return forecast_rows.copy()

    result = pd.concat(
        feature_frames,
        ignore_index=True,
    )

    return result.sort_values(
        ["date"] + list(group_columns)
    ).reset_index(drop=True)