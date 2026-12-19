
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-Store Demand Forecasting",
    page_icon="📊",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"
FORECAST_PATH = PROJECT_ROOT / "outputs" / "final_forecast_submission.csv"


# --------------------------------------------------
# 2. Load and validate saved forecasts
# --------------------------------------------------

@st.cache_data
def load_forecast_data():
    test_data = pd.read_csv(TEST_PATH)
    forecast_data = pd.read_csv(FORECAST_PATH)

    required_test_columns = {
        "id", "date", "store_nbr", "family", "onpromotion"
    }
    required_forecast_columns = {"id", "forecast"}

    if not required_test_columns.issubset(test_data.columns):
        raise ValueError("test.csv is missing required columns.")

    if not required_forecast_columns.issubset(forecast_data.columns):
        raise ValueError("The final forecast CSV is missing required columns.")

    if test_data["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in test.csv.")

    if forecast_data["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in the forecast CSV.")

    if set(test_data["id"]) != set(forecast_data["id"]):
        raise ValueError(
            "The IDs in test.csv and the forecast CSV do not match."
        )

    data = test_data.merge(
        forecast_data,
        on="id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    if data["date"].isna().any():
        raise ValueError("Invalid dates found in the test data.")

    if data["forecast"].isna().any():
        raise ValueError("Missing forecast values found.")

    if (data["forecast"] < 0).any():
        raise ValueError("Negative forecast values found.")

    return data


# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

st.title("Multi-Store Demand Forecasting & Planning")

st.caption(
    "Explore daily demand forecasts across stores and product families."
)

try:
    data = load_forecast_data()
except Exception as error:
    st.error(f"Unable to load forecast data: {error}")
    st.info(
        "Check that test.csv and final_forecast_submission.csv "
        "are in their expected project folders."
    )
    st.stop()


# --------------------------------------------------
# 4. Sidebar filters
# --------------------------------------------------

st.sidebar.header("Forecast Filters")

stores = sorted(data["store_nbr"].unique().tolist())
families = sorted(data["family"].unique().tolist())

selected_stores = st.sidebar.multiselect(
    "Select stores",
    options=stores,
    default=stores,
)

selected_families = st.sidebar.multiselect(
    "Select product families",
    options=families,
    default=families,
)

minimum_date = data["date"].min().date()
maximum_date = data["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select forecast period",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
)

if isinstance(selected_dates, (tuple, list)):
    if len(selected_dates) == 2:
        start_date, end_date = selected_dates
    elif len(selected_dates) == 1:
        start_date = end_date = selected_dates[0]
    else:
        start_date, end_date = minimum_date, maximum_date
else:
    start_date = end_date = selected_dates

filtered_data = data[
    data["store_nbr"].isin(selected_stores)
    & data["family"].isin(selected_families)
    & data["date"].between(
        pd.Timestamp(start_date),
        pd.Timestamp(end_date),
    )
].copy()


# --------------------------------------------------
# 5. Overview metrics
# --------------------------------------------------

st.subheader("Forecast Overview")

if filtered_data.empty:
    st.warning("No forecast records match the selected filters.")
    st.stop()

total_demand = filtered_data["forecast"].sum()
average_demand = filtered_data["forecast"].mean()
store_count = filtered_data["store_nbr"].nunique()
family_count = filtered_data["family"].nunique()
forecast_days = filtered_data["date"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Forecasted Demand", f"{total_demand:,.0f}")
col2.metric("Average Forecast", f"{average_demand:,.2f}")
col3.metric("Stores Covered", f"{store_count:,}")
col4.metric("Product Families", f"{family_count:,}")

st.caption(
    f"Showing {len(filtered_data):,} records across "
    f"{forecast_days} forecast days."
)


# --------------------------------------------------
# 6. Daily demand trend
# --------------------------------------------------

st.divider()
st.subheader("Daily Forecasted Demand")

daily_demand = (
    filtered_data.groupby("date", as_index=False)["forecast"]
    .sum()
    .sort_values("date")
    .set_index("date")
)

st.line_chart(
    daily_demand,
    y="forecast",
    use_container_width=True,
)

# --------------------------------------------------
# 7. Product-family analysis
# --------------------------------------------------

st.divider()
st.subheader("Demand by Product Family")

family_demand = (
    filtered_data.groupby("family", as_index=False)["forecast"]
    .sum()
    .sort_values("forecast", ascending=False)
)

st.bar_chart(
    family_demand.head(10).set_index("family"),
    y="forecast",
    use_container_width=True,
)

# --------------------------------------------------
# 8. Store-level analysis
# --------------------------------------------------

st.divider()
st.subheader("Demand by Store")

store_demand = (
    filtered_data.groupby("store_nbr", as_index=False)["forecast"]
    .sum()
    .sort_values("forecast", ascending=False)
)

st.bar_chart(
    store_demand.set_index("store_nbr"),
    y="forecast",
    use_container_width=True,
)

# --------------------------------------------------
# 9. Detailed forecast table
# --------------------------------------------------

st.divider()
st.subheader("Forecast Details")

display_columns = [
    "id",
    "date",
    "store_nbr",
    "family",
    "onpromotion",
    "forecast",
]

display_data = filtered_data[display_columns].sort_values(
    ["date", "store_nbr", "family"]
)

st.dataframe(
    display_data,
    use_container_width=True,
    hide_index=True,
    column_config={
        "id": st.column_config.NumberColumn("ID"),
        "date": st.column_config.DateColumn("Date"),
        "store_nbr": st.column_config.NumberColumn("Store"),
        "family": st.column_config.TextColumn("Product Family"),
        "onpromotion": st.column_config.NumberColumn("On Promotion"),
        "forecast": st.column_config.NumberColumn(
            "Forecasted Demand",
            format="%.2f",
        ),
    },
)

# --------------------------------------------------
# 10. Download files
# --------------------------------------------------

st.divider()
st.subheader("Download Forecasts")

download_col1, download_col2 = st.columns(2)

filtered_csv = display_data.to_csv(index=False).encode("utf-8")

full_submission = (
    data[["id", "forecast"]]
    .to_csv(index=False)
    .encode("utf-8")
)

with download_col1:
    st.download_button(
        label="Download Filtered Forecast",
        data=filtered_csv,
        file_name="filtered_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

with download_col2:
    st.download_button(
        label="Download Complete Submission",
        data=full_submission,
        file_name="final_forecast_submission.csv",
        mime="text/csv",
        use_container_width=True,
    )
