# Multi-Store Demand Forecasting & Planning

An end-to-end retail demand forecasting project focused on predicting daily product demand across multiple stores and product families. Built using historical retail sales data, machine learning models, classical time-series benchmarking, chronological backtesting, and an interactive Streamlit dashboard.

The project develops a structured forecasting workflow to support demand planning and provide visibility into expected sales across different stores and product categories.

---
<p align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</p>

## Project Snapshot

| Category | Details |
|---|---|
| Project Type | Time Series Forecasting & Retail Analytics |
| Domain | Retail Demand Planning |
| Dataset | Store Sales - Time Series Forecasting (Kaggle / Corporación Favorita) |
| Historical Coverage | January 2013 – August 2017 |
| Stores Covered | 54 |
| Product Families | 33 |
| Forecasting Approaches | Statistical Time Series and Machine Learning |
| Models Evaluated | Naive, Seasonal Naive, SARIMA/SARIMAX, LightGBM, XGBoost |
| Selected Model | Tuned XGBoost |
| Evaluation Strategy | Chronological Validation and Temporal Backtesting |
| Evaluation Metrics | MAE, RMSE, WAPE |
| Final Forecast Records | 28,512 |
| Interactive Application | Streamlit Dashboard |

---

## Business Problem

Retail businesses operate across multiple stores and product categories, where demand can vary considerably over time.

Accurate demand forecasting is important for planning inventory, allocating stock, and anticipating changes in product demand. However, forecasting across numerous store and product-family combinations introduces additional complexity due to differences in historical sales patterns, seasonal behaviour, promotions, and other influencing factors.

The objective of this project is to develop a systematic forecasting solution that uses historical retail data to estimate daily demand across multiple stores and product families.

## Project Objectives

- Prepare and integrate historical retail sales data with relevant supporting datasets.
- Explore historical demand patterns across stores, product families, and time periods.
- Develop forecasting features using historical demand, lagged values, rolling statistics, calendar information, and relevant external variables.
- Establish baseline forecasting approaches and evaluate a classical SARIMA/SARIMAX benchmark.
- Develop and compare machine-learning forecasting models, including LightGBM and XGBoost.
- Evaluate forecasting performance using chronological validation and temporal backtesting.
- Compare models using MAE, RMSE, and WAPE.
- Select a suitable forecasting model based on backtesting performance.
- Generate demand forecasts for the supplied Kaggle test period.
- Build an interactive Streamlit dashboard to explore forecast results and download predictions.


---

## Dataset Overview

This project uses the [Store Sales - Time Series Forecasting dataset](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) from Kaggle, provided by Corporación Favorita, an Ecuadorian grocery retailer.

The dataset contains historical daily sales information across multiple stores and product families, along with supporting information that helps explain retail demand patterns.

### Datasets Used

| Dataset | Description |
|---|---|
| `train.csv` | Historical daily sales records, including store, product family, date, and sales. |
| `test.csv` | Records for the forecast period for which demand predictions are required. |
| `stores.csv` | Store-level information, including location and store type. |
| `oil.csv` | Daily oil price information. |
| `holidays_events.csv` | Holiday and event information relevant to the retail calendar. |
| `transactions.csv` | Historical daily transaction counts by store. |

### Dataset Scale

| Data Attribute | Value |
|---|---:|
| Historical Sales Records | 3,000,888 |
| Stores | 54 |
| Product Families | 33 |
| Store–Product Family Combinations | 1,782 |
| Test Records | 28,512 |
| Historical Date Range | January 1, 2013 – August 15, 2017 |
| Forecast Test Period | August 16 – August 31, 2017 |

---

## Data Preparation and Integration

The raw datasets were processed and integrated to create a consolidated modelling dataset suitable for demand analysis and forecasting.

The preparation workflow included:

- Loading and inspecting the historical sales and supporting datasets.
- Converting date columns into appropriate datetime formats.
- Integrating store information, oil prices, holidays and events, and transaction data with historical sales.
- Handling missing values in the integrated dataset.
- Preserving the store and product-family structure required for forecasting.
- Preparing the corresponding test-period data and future forecasting features.

### Historical Time-Series Continuity

The historical data was checked for continuity across each store–product-family series. Known Christmas closure dates (December 25, 2013–2016) were retained as zero-demand observations to preserve the regular daily time-series structure.

This ensured that lag-based features and the classical seasonal forecasting benchmark used a consistent historical date sequence.

### Data Quality Checks

The integrated dataset was checked to ensure that it was suitable for downstream analysis and modelling.

| Validation Check | Result |
|---|---:|
| Missing Values in Integrated Dataset | 0 |
| Duplicate Date–Store–Family Records | 0 |
| Future Feature Missing Values | 0 |

These checks helped establish a consistent dataset for exploratory analysis and forecasting feature development.

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand historical retail demand behaviour and identify patterns that could inform the forecasting approach.

The analysis examined sales trends over time, weekly demand patterns, and differences in demand across stores and product families.

### 1. Monthly Sales Trend

The monthly sales trend was examined to understand how aggregate retail demand evolved throughout the historical period.

![Monthly Total Sales Trend](assets/images/monthly_sales_trend.png)

### 2. Weekly Demand Seasonality

Average sales were analysed across the days of the week to investigate recurring weekly demand patterns.

![Average Sales by Day of Week](assets/images/weekly_seasonality.png)

### Key Areas of EDA

Additional exploratory analysis covered:

- Daily and annual sales trends.
- Sales distribution across stores.
- Demand differences across product families.
- Average monthly and weekly sales patterns.
- Promotion-related demand behaviour.
- Oil price trends and their relationship with the retail dataset.

The findings from this analysis informed the subsequent forecasting strategy and feature engineering process.


---

## Forecasting Methodology

The forecasting workflow was designed to evaluate different approaches to retail demand prediction, progressing from simple baseline methods to classical statistical forecasting and machine-learning models.

The overall methodology consisted of:

1. Establishing baseline forecasting approaches.
2. Evaluating a classical time-series benchmark.
3. Engineering historical demand and contextual features.
4. Training and tuning machine-learning models.
5. Evaluating model performance through chronological backtesting.
6. Selecting the final forecasting model.

---

## Feature Engineering

Feature engineering was performed to capture historical demand behaviour, recurring patterns, and relevant contextual information.

The main feature groups included:

| Feature Category | Features / Description |
|---|---|
| Historical Demand | Previous sales observations for each store–product-family combination. |
| Lag Features | `lag_1`, `lag_7`, `lag_14`, `lag_28` |
| Rolling Mean | `rolling_mean_7`, `rolling_mean_28` |
| Rolling Standard Deviation | `rolling_std_28` |
| Calendar Features | Date-related features capturing temporal patterns. |
| Promotion Features | Product promotion information. |
| External Features | Supporting variables including holidays, events, oil prices, and transactions. |
| Categorical Features | Store and product-family identifiers and other categorical attributes. |

- **Target Leakage Prevention:** Rolling statistics were calculated using historical observations shifted by one day.
- **Recursive Feature Updates:** Previously generated predictions were incorporated into the historical context when generating subsequent forecast days.
---

## Forecasting Approaches and Models

Multiple forecasting approaches were investigated to establish meaningful baselines and evaluate more advanced forecasting methods.

### 1. Baseline Forecasting

Simple forecasting approaches were established as reference points for evaluating model improvements.

- **Naive Forecast:** Uses the most recently observed demand as the forecast for subsequent periods.
- **Seasonal Naive Forecast:** Uses demand from the corresponding previous seasonal period as the forecast.

These approaches provide reference performance against which more advanced models can be assessed.

### 2. Classical Statistical Forecasting

**SARIMA (Seasonal Autoregressive Integrated Moving Average)** was evaluated as a classical statistical forecasting benchmark.

- **Implementation:** Statsmodels `SARIMAX` class.
- **Evaluation Series:** One representative store–product-family demand series.
- **Non-Seasonal Order:** `(1, 1, 1)`
- **Seasonal Order:** `(1, 1, 1, 7)`
- **Seasonality:** 7-day weekly cycle.
- **Forecast Horizon:** 16 days.

The model was used as a statistical benchmark and evaluated separately from the multi-series machine-learning comparison.

### 3. Machine Learning Forecasting

Machine-learning models were developed to capture relationships between historical demand, temporal features, promotions, and other relevant variables across multiple store–product-family combinations.

| Model | Approach |
|---|---|
| LightGBM | Gradient boosting using decision trees |
| XGBoost | Gradient boosting using decision trees |

Both models were tuned and evaluated through chronological backtesting to assess their forecasting performance.

---

## Backtesting and Evaluation Strategy

A chronological backtesting strategy was implemented to evaluate forecasting performance while preserving the time order of observations.

Instead of randomly splitting the time-series data, the evaluation used historical training periods followed by future validation periods.

### Backtesting Configuration

| Parameter | Configuration |
|---|---|
| Evaluation Approach | Chronological Backtesting |
| Number of Backtesting Origins | 4 |
| Forecast Horizon per Origin | 16 Days |
| Forecasting Strategy | Recursive Multi-Step Forecasting |
| Evaluation Level | Store–Product-Family Demand |
| Evaluation Metrics | MAE, RMSE, WAPE |

- **Training Window:** Historical observations available up to each backtesting origin.
- **Validation Window:** Subsequent 16 days after each origin.
- **Forecasting:** Recursive predictions generated one day at a time.
- **Evaluation:** Actual and predicted demand compared across store–product-family combinations.
- **Repeated Evaluation:** The process was performed across four chronological origins.

### Evaluation Metrics

Three metrics were used to assess forecast accuracy:

| Metric | Description |
|---|---|
| MAE (Mean Absolute Error) | Measures the average absolute difference between actual and predicted demand. |
| RMSE (Root Mean Squared Error) | Measures prediction error while penalising larger errors more heavily. |
| WAPE (Weighted Absolute Percentage Error) | Measures total absolute forecast error relative to total actual demand. |

Using these metrics provided a broader assessment of forecasting performance, considering both absolute errors and errors relative to overall demand.

The backtesting results and final model selection are presented in the next section.


---

## Model Performance and Evaluation Results

The forecasting models were evaluated using the chronological backtesting strategy described in the previous section.

The comparison focused on three evaluation metrics: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Weighted Absolute Percentage Error (WAPE).

### Backtesting Performance Comparison

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Seasonal Naive | 94.45 | 393.99 | 18.83% |
| Tuned LightGBM | 71.58 | 288.74 | 14.27% |
| **Tuned XGBoost** | **69.25** | **287.51** | **13.81%** |

### SARIMA Benchmark Results

SARIMA was evaluated separately on a representative store–product-family series (Store 44, GROCERY I) using four chronological backtesting origins and a 16-day forecasting horizon.

| Metric | SARIMA |
|---|---:|
| MAE | 1398.98 |
| RMSE | 2139.76 |
| WAPE | 12.54% |

These results represent a single store–product-family series and are therefore not directly comparable with the global machine-learning model results.

### Model Selection

Tuned XGBoost achieved the best performance across all three evaluation metrics in the completed backtesting experiments.

Compared with the Seasonal Naive baseline, XGBoost achieved:

- Lower Mean Absolute Error, indicating smaller average absolute prediction errors.
- Lower Root Mean Squared Error, indicating reduced impact from larger prediction errors.
- Lower Weighted Absolute Percentage Error, indicating improved forecasting accuracy relative to total actual demand.

XGBoost also marginally outperformed tuned LightGBM across all three metrics.

Based on these results, **Tuned XGBoost was selected as the final forecasting model**.

*Note: The SARIMA benchmark was evaluated separately on a representative store–product-family time series. Its results are not included in this multi-series model comparison.*

---

## Final Model Training and Forecast Generation

Following model selection, the final XGBoost model was trained using the available historical training data.

The trained model was then used to generate recursive daily demand forecasts for the supplied Kaggle test dataset.

### Final Forecast Configuration

| Parameter | Details |
|---|---|
| Selected Model | Tuned XGBoost |
| Training Data | Available historical training observations |
| Forecast Period | August 16 – August 31, 2017 |
| Forecast Duration | 16 Days |
| Stores Covered | 54 |
| Product Families | 33 |
| Total Forecast Records | 28,512 |
| Output File | `outputs/final_forecast_submission.csv` |

The final prediction output contains the required record identifiers and corresponding forecast values.

### Forecast Output Validation

The generated forecast file was validated to ensure that it was suitable for downstream dashboard use and submission formatting.

The validation included:

- Checking the expected number of forecast records.
- Verifying that forecast identifiers matched the supplied test dataset.
- Checking for missing and duplicate identifiers.
- Checking predictions for negative and non-finite values.
- Confirming the expected output columns and structure.

---

## Forecast Evaluation Scope

The backtesting metrics presented above represent the measured forecasting performance on historical validation periods.

The final Kaggle test-period predictions cover August 16–31, 2017. Since actual sales values for this supplied test period are not available in the project dataset, these predictions are presented as generated forecasts rather than as independently measured test-set accuracy.

The final predictions are subsequently used by the Streamlit dashboard for interactive forecast exploration.



---

## Interactive Forecasting Dashboard

An interactive Streamlit dashboard was developed to make the generated demand forecasts accessible and easier to explore.

The dashboard reads the final forecast output and combines it with the supplied test dataset to provide store-level, product-family-level, and date-based forecast analysis.

### Dashboard Overview

The overview section provides a summary of the generated forecasts through key performance indicators and visualisations.

![Forecasting Dashboard Overview](assets/images/dashboard_overview.png)

**Overview features:**
- Total forecast demand.
- Average forecast demand.
- Number of stores and product families covered.
- Daily forecast demand trend.
- Demand distribution across stores and product families.

### Forecast Exploration and Details

The detailed section allows users to filter forecast records and inspect the resulting demand predictions.

![Forecasting Dashboard Details](assets/images/dashboard_details.png)

**Interactive features:**
- Filter forecasts by store.
- Filter by product family.
- Select a forecast date range.
- Explore detailed forecast records in a data table.
- Download filtered forecast data as a CSV file.
- Download the complete forecast submission file.

The dashboard is designed for exploring and analysing the generated predictions. It does not retrain the forecasting model or generate predictions for arbitrary future dates.

---

## Project Architecture

The project follows a modular structure, separating data preparation, forecasting, evaluation, and dashboard functionality.

### Workflow Overview

```text
Historical Retail Datasets
          |
          v
Data Preparation & Integration
          |
          v
Exploratory Data Analysis
          |
          v
Feature Engineering
          |
          v
Forecasting & Model Evaluation
          |
          v
Chronological Backtesting
          |
          v
Final XGBoost Model
          |
          v
Final Forecast Generation
          |
          v
Forecast CSV Output
          |
          v
Streamlit Dashboard
```

### Reusable Components

The forecasting workflow also includes reusable Python modules to avoid duplicating common functionality.

| Module | Responsibility |
|---|---|
| `forecasting_features.py` | Creates historical demand features, including lag and rolling features. |
| `metrics.py` | Calculates forecasting evaluation metrics such as MAE, RMSE, and WAPE. |
| `xgboost_forecasting.py` | Implements the tuned XGBoost chronological backtesting workflow. |
| `lightgbm_forecasting.py` | Implements the tuned LightGBM chronological backtesting workflow. |

These modules support a more organised and reusable forecasting codebase.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | XGBoost, LightGBM, Scikit-learn |
| Statistical Forecasting | SARIMA / SARIMAX |
| Development Environment | Jupyter Notebook |
| Interactive Dashboard | Streamlit |
| Data Storage | CSV, Parquet |
| Version Control | Git, GitHub |


---

## Installation and Setup

Follow the steps below to set up the project locally.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the [Store Sales - Time Series Forecasting dataset](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) from Kaggle.

Place the required dataset files in the following directory:

```text
data/
└── raw/
    ├── train.csv
    ├── test.csv
    ├── stores.csv
    ├── oil.csv
    ├── holidays_events.csv
    └── transactions.csv
```

### 5. Run the Notebooks

Execute the notebooks in the following order:

1. `01_data_preparation_and_eda.ipynb` — prepares and explores the historical retail data.
2. `02_forecasting_and_backtesting.ipynb` — performs forecasting experiments, backtesting, final model training and forecast generation.

The forecasting notebook generates the final prediction file:

```text
outputs/final_forecast_submission.csv
```

### 6. Launch the Streamlit Dashboard

Once the required forecast output and `data/raw/test.csv` are available, run:

```bash
streamlit run app/app.py
```

The dashboard will open in your browser and allow you to explore and download the generated forecasts.

---

## Repository Structure

```text
Multi-Store-Demand-Forecasting/
│
├── app/
│   └── app.py
│
├── assets/
│   └── images/
│       ├── monthly_sales_trend.png
│       ├── weekly_seasonality.png
│       ├── dashboard_overview.png
│       └── dashboard_details.png
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_preparation_and_eda.ipynb
│   └── 02_forecasting_and_backtesting.ipynb
│
├── outputs/
│   └── final_forecast_submission.csv
│
├── src/
│   ├── evaluation/
│   │   └── metrics.py
│   │
│   ├── features/
│   │   └── forecasting_features.py
│   │
│   └── forecasting/
│       ├── lightgbm_forecasting.py
│       └── xgboost_forecasting.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Project Limitations

- The final forecasts cover the supplied Kaggle test period of August 16–31, 2017.
- Final test-period accuracy cannot be independently measured using the supplied test dataset because actual sales values are not provided.
- SARIMA/SARIMAX was evaluated as a statistical benchmark on a representative store–product-family series rather than as the final multi-series forecasting solution.
- The Streamlit dashboard visualises the generated forecast output and does not retrain models or generate arbitrary future forecasts.
- Forecasting performance may vary across individual stores, product families, and demand patterns.

## Future Improvements

Potential extensions to the project include:

- Evaluating additional forecasting approaches and model ensembles.
- Exploring more advanced methods for capturing store-specific and product-specific demand patterns.
- Extending forecast evaluation across additional historical periods and forecast horizons.
- Incorporating additional external variables where relevant.
- Developing automated forecasting pipelines for regularly updated retail data.

---

## Conclusion

This project demonstrates an end-to-end retail demand forecasting workflow, covering data preparation, exploratory analysis, feature engineering, statistical benchmarking, machine-learning model evaluation, and final forecast generation.

By selecting XGBoost through chronological backtesting and making the resulting predictions accessible through an interactive Streamlit dashboard, the project brings together forecasting methodology and practical retail demand analysis in a single solution.

### Connect with Me

<p align="left">

<a href="https://github.com/Swaransh-Mishra">
<img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github"/>
</a>

<a href="https://www.linkedin.com/in/swaransh-mishra-a85123258/">
<img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin"/>
</a>

<a href="mailto:swaransh03122003@gmail.com">
<img src="https://img.shields.io/badge/Email-EA4335?style=for-the-badge&logo=gmail"/>
</a>

</p>