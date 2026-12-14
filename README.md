# Opioid Overdose Hotspot Prediction

## Overview

This project investigates the use of machine learning to predict opioid-related mortality and identify future geographic hotspots in Cook County, Illinois, using historical mortality data.

By analyzing historical overdose patterns, geographic distributions, and temporal trends, we aim to evaluate whether machine learning models can outperform traditional forecasting baselines and identify areas likely to experience elevated opioid-related mortality.

This project was developed as part of a Data Mining and Machine Learning course at Marquette University.

## Motivation

The opioid epidemic remains a significant public health challenge in the United States. Public health organizations often have limited resources for overdose prevention, community outreach, naloxone distribution, and treatment services.

Identifying geographic areas likely to experience elevated opioid-related mortality could help inform more proactive resource allocation.

Rather than relying exclusively on retrospective analysis, this project explores whether historical mortality patterns can be used to anticipate future overdose hotspots.

## Project Objectives

- Predict future quarterly opioid-related mortality using historical data.
- Identify geographic areas at elevated risk of opioid-related deaths.
- Compare machine learning models against historical forecasting baselines.
- Investigate temporal and seasonal patterns in opioid-related mortality.
- Evaluate the effectiveness of machine learning for geographic hotspot identification.
- Identify the features that contribute most strongly to model predictions.

## Dataset

The primary dataset used in this project is the **Cook County Medical Examiner Case Archive**, publicly available through the Cook County Open Data Portal.

**Data Source:** [Cook County Medical Examiner Case Archive](https://datacatalog.cookcountyil.gov/d/cjeq-bs86)

The dataset contains mortality records investigated by the Cook County Medical Examiner, including information about causes of death, geographic locations, and opioid involvement.

### Selected Attributes

| Attribute | Description |
|---|---|
| Date of Death | Date of the recorded death |
| Opioid Related | Indicator of opioid involvement |
| Incident Zip Code | ZIP code associated with the incident |
| Quarter | Derived quarterly time period |
| Deaths | Aggregated opioid-related death count |

### Study Period

The current analysis focuses on mortality records from **2015–2025**.

- 2014 is excluded because it contains only partial-year data.
- 2026 is excluded because the year is incomplete and recent cases may not yet be finalized.

## Methodology

### 1. Data Preprocessing

Raw mortality records are processed to construct a structured dataset suitable for machine learning.

Preprocessing includes:

- Filtering for opioid-related deaths.
- Converting dates into standardized datetime values.
- Cleaning ZIP codes.
- Removing records with missing essential information.
- Aggregating mortality records by ZIP code and quarter.
- Filling ZIP-quarter combinations without recorded deaths with zero.
- Filtering extremely sparse geographic observations.

### 2. Feature Engineering

Historical mortality features are generated to capture temporal trends and seasonal patterns.

| Feature | Description |
|---|---|
| `lag1` | Death count during the previous quarter |
| `lag2` | Death count two quarters prior |
| `lag3` | Death count three quarters prior |
| `lag4` | Death count four quarters prior |
| `avg_last4` | Average mortality count over the previous four quarters |
| `Q_1` | First-quarter indicator |
| `Q_2` | Second-quarter indicator |
| `Q_3` | Third-quarter indicator |
| `Q_4` | Fourth-quarter indicator |

Lagged features are constructed using historical observations preceding the target quarter.

The notebook also tests three feature groups: the previous quarter's total and year-over-year change across modeled ZIPs, each ZIP's expanding historical mean, and the previous quarter's deaths in modeled ZIPs with touching [2020 Census ZCTA boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2020.html). It freezes the ZIP list using data through 2022, selects added features on rolling forecasts in 2023, and compares them with the original features on 2024–2025. The Census boundary file is downloaded and cached on the first run.

### 3. Training and Testing Strategy

To simulate a realistic forecasting scenario, the dataset is divided chronologically rather than randomly.

| Dataset | Time Period |
|---|---|
| Historical feature initialization | 2015 |
| Training | 2016–2023 |
| Testing | 2024–2025 |

This approach allows models to learn from historical mortality patterns and be evaluated against more recent observations.

The forecasting notebook also compares the same baselines and models on a reproducible stratified random split. It holds out the same number of ZIP-quarter rows and preserves the proportion of hotspot labels. Use this split as a diagnostic because its training and test rows span the same years and can share lagged information. Use the chronological split for the forecasting conclusions and quarterly hotspot capture.

### 4. Baseline Models

Two baseline forecasting methods provide reference points for evaluating machine learning performance.

#### Previous Quarter Baseline

Predicts that the upcoming quarter's death count will equal the previous quarter's death count.

#### Four-Quarter Moving Average

Predicts the upcoming quarter's death count using the average mortality count from the previous four quarters.

These baselines help determine whether more complex machine learning models provide meaningful predictive improvements.

### 5. Machine Learning Models

#### Clustering and Association Rules

The forecasting notebook compares a K-means cluster average and a blend of 75% four-quarter average and 25% cluster average with the four-quarter baseline. It also mines Apriori rules linking combinations of past death counts to next-quarter hotspots. The notebook reports count errors for the clustering forecasts, hotspot capture and ROC-AUC for all methods, and support, confidence, and lift for the strongest rules. Each fit uses only quarters before the one being forecast. The implementation is in [`models/pattern_forecasts.py`](models/pattern_forecasts.py).

#### Logistic Regression

A classification model used to estimate the probability that a geographic area will become an opioid mortality hotspot.

Logistic regression provides an interpretable starting point for binary hotspot classification.

#### Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to classify geographic areas according to hotspot risk.

Random forests can capture nonlinear relationships and interactions between historical mortality features.

#### XGBoost

A gradient boosting algorithm that sequentially constructs decision trees to improve predictive performance.

XGBoost is investigated for its ability to capture complex patterns within structured historical mortality data.

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[Cook County Mortality Dataset] --> B[Data Cleaning]
    B --> C[Filter Opioid-Related Deaths]
    C --> D[Aggregate by ZIP Code and Quarter]
    D --> E[Feature Engineering]
    E --> F[Chronological Train-Test Split]
    F --> G[Baseline Models]
    F --> H[Logistic Regression]
    F --> I[Random Forest Classifier]
    F --> J[XGBoost]
    G --> K[Model Evaluation]
    H --> K
    I --> K
    J --> K
    K --> L[Hotspot Analysis and Visualization]
```

## Evaluation Metrics

The project considers both numerical forecasting performance and geographic hotspot classification.

### Forecasting Metrics

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error between predicted and actual death counts |
| RMSE | Root Mean Squared Error, which penalizes larger prediction errors |

### Classification Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations |
| Precision | Proportion of predicted hotspots that are actual hotspots |
| Recall | Proportion of actual hotspots correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish hotspots from non-hotspots |

### Geographic Hotspot Evaluation

An additional evaluation approach examines how effectively models prioritize geographic areas with elevated mortality.

For each testing quarter, ZIP codes are ranked according to their predicted mortality or hotspot risk. The highest-ranked 10% of ZIP codes are selected, and the proportion of actual deaths occurring within these areas is measured.

This metric evaluates the potential usefulness of model predictions for geographically targeted public health interventions.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and model evaluation |
| XGBoost | Gradient boosting |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Git and GitHub | Version control and collaboration |

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pip
- Jupyter Notebook

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-name>
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on macOS or Linux:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn geopandas jupyter
```

### Download the Dataset

Download the dataset from the [Cook County Open Data Portal](https://datacatalog.cookcountyil.gov/d/cjeq-bs86).

Place the downloaded CSV file in the appropriate project directory and update the dataset path in the notebook if necessary.

### Run the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute the cells sequentially to preprocess the dataset, train the models, and evaluate their performance.

## Results

Model development and evaluation are currently in progress.

| Model | Status |
|---|---|
| Previous Quarter Baseline | Implemented |
| Four-Quarter Moving Average | Implemented |
| Logistic Regression | Implemented |
| Random Forest Classifier | Implemented |
| XGBoost | Implemented |

Final performance metrics, model comparisons, and geographic visualizations will be added as experimentation progresses.

## Project Roadmap

### Completed

- [x] Define research problem and objectives
- [x] Conduct initial literature review
- [x] Collect mortality dataset
- [x] Clean and preprocess data
- [x] Aggregate mortality by ZIP code and quarter
- [x] Generate historical and seasonal features
- [x] Implement baseline models
- [x] Implement logistic regression
- [x] Implement random forest classifier
- [x] Implement XGBoost

### In Progress and Planned

- [ ] Complete exploratory data analysis
- [ ] Compare model performance
- [ ] Evaluate hotspot classification
- [ ] Investigate quarterly model retraining
- [ ] Refine geographic filtering
- [ ] Address potential data leakage
- [ ] Perform hyperparameter tuning
- [ ] Analyze feature importance
- [ ] Generate geographic hotspot visualizations
- [ ] Complete final research report

## Limitations

- Historical mortality records may not capture all factors influencing future overdose risk.
- Some geographic areas contain relatively few recorded deaths, making prediction difficult.
- Mortality reporting delays may affect the availability of recent observations.
- ZIP codes do not necessarily correspond to standardized neighborhood boundaries.
- Geographic eligibility and preprocessing decisions must be carefully evaluated to prevent data leakage.
- Mortality records represent fatal opioid-related incidents rather than all opioid overdoses.
- Model predictions represent aggregate geographic patterns and should not be interpreted as individual risk assessments.

## Future Work

Potential extensions of this project include:

- Integrating socioeconomic data from the American Community Survey.
- Incorporating demographic and geographic characteristics.
- Investigating spatial relationships between neighboring ZIP codes.
- Evaluating additional time-series forecasting methods.
- Exploring count-based regression models.
- Developing interactive geographic visualizations.
- Evaluating model generalizability across other counties or metropolitan areas.

## Related Research

This project draws inspiration from previous research applying machine learning to opioid mortality prediction and geographic hotspot identification.

### Mao et al. (2021)

*Predicting Next Hotspot for Opioid Crisis with SVC and Deep Learning.*

Association for Computing Machinery.

[Read Paper](https://doi.org/10.1145/3507959.3507960)

### Schell et al. (2022)

*Identifying Predictors of Opioid Overdose Death at a Neighborhood Level With Machine Learning.*

American Journal of Epidemiology, 191(3), 526–533.

[Read Paper](https://doi.org/10.1093/aje/kwab279)

## Contributors

- Andrei Rotaru
- Ben Lainson

**Marquette University | Fall 2026**

## Disclaimer

This project is intended for academic and research purposes. Its predictions have not been validated for operational public health decision-making and should not be used as a substitute for professional epidemiological analysis or public health expertise.
