# Cancer Survival Prediction System

An interactive Streamlit application for exploring cancer survival outcomes, estimating risk from environmental and lifestyle factors, comparing treatment effectiveness, and visualizing trained-model results.

The repository combines:

- A survival and cancer-risk prediction interface
- Statistical and machine-learning training pipelines
- Preprocessed datasets and serialized trained models
- Treatment-effectiveness analysis
- Cox proportional-hazards and Kaplan-Meier survival analysis
- Docker and Docker Compose support

> **Clinical disclaimer:** This project is for education and research. It is not a validated medical device and must not be used as a substitute for diagnosis, prognosis, or professional clinical judgment.

## Features

### Survival Predictor

Uses the trained classifier and regression models to estimate:

- A binary survival outcome
- Probability-based risk stratification
- Estimated survival time in days
- Patient-specific input profiles

### Cancer Risk Predictor

Uses environmental, lifestyle, demographic, genetic, and symptom inputs to classify a patient as **Low**, **Medium**, or **High** cancer risk.

### Treatment Recommender

Compares observed survival outcomes across cancer stages and treatment types, including surgery, chemotherapy, radiation, and combined treatment.

### Data Explorer

Provides dataset summaries, class distributions, feature information, and interactive views of the available patient and outcome data.

### Model Performance

Displays the saved evaluation artifacts and visualizations for classification, regression, treatment, and risk-prediction experiments.

## Technology Stack

- **Application:** Streamlit
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn, XGBoost, imbalanced-learn
- **Visualization:** Plotly, Matplotlib, seaborn
- **Survival analysis:** lifelines
- **Serialization:** pickle
- **Containerization:** Docker and Docker Compose

## Repository Structure

```text
.
├── data/
│   ├── Lung Cancer.csv                 # Lung-cancer patient records
│   ├── cancer patient data sets.csv    # Environmental/lifestyle risk dataset
│   ├── encoders.pkl                    # Categorical label encoders
│   ├── feature_names.pkl               # Feature metadata
│   └── imbalance_stats.pkl             # Class-balancing statistics
├── models/
│   ├── best_classifier.pkl             # Best survival classifier
│   ├── best_regressor.pkl              # Survival-time regressor
│   ├── best_risk_predictor.pkl         # Cancer-risk classifier
│   └── treatment_recommendations.pkl   # Treatment comparison results
├── results/
│   ├── cancer_risk_prediction/         # Risk-model metrics and visualizations
│   ├── cox_analysis/                   # Kaplan-Meier and hazard-ratio results
│   ├── visualizations/                 # Model and validation plots
│   ├── classification_results.csv
│   └── treatment_effectiveness.csv
├── src/
│   ├── 01_data_preprocessing.py
│   ├── 02_handle_imbalance.py
│   ├── 03_train_classification.py
│   ├── 05_train_regression.py
│   ├── 06_treatment_analysis.py
│   ├── 10_advanced_visualizations.py
│   ├── 11_cox_survival_model.py
│   └── 13_cancer_risk_prediction.py
├── streamlit_app/
│   ├── app.py
│   └── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Quick Start

### Option 1: Docker Compose

Docker is the easiest way to run the prebuilt application.

```bash
docker compose up --build
```

Open <http://localhost:8501>.

Stop the application:

```bash
docker compose down
```

Rebuild after changing dependencies:

```bash
docker compose build --no-cache
docker compose up
```

The Compose configuration maps port `8501` and mounts the repository into `/app` for development. For a production-style immutable image, remove the bind mount from `docker-compose.yml`.

### Option 2: Local Python Environment

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Open <http://localhost:8501>.

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Running the Analysis and Training Pipeline

Run scripts from the repository root. The pipeline relies on files created by earlier stages, so use the order below.

```bash
# 1. Clean and preprocess both datasets
python src/01_data_preprocessing.py

# 2. Apply class balancing and create training variants
python src/02_handle_imbalance.py

# 3. Train survival classifiers
python src/03_train_classification.py

# 4. Train survival-time regression models
python src/05_train_regression.py

# 5. Compare treatment effectiveness
python src/06_treatment_analysis.py

# 6. Generate advanced visualizations
python src/10_advanced_visualizations.py

# 7. Run Cox and Kaplan-Meier survival analysis
python src/11_cox_survival_model.py

# 8. Train and evaluate cancer-risk classification
python src/13_cancer_risk_prediction.py
```

Retraining the analysis scripts requires a few additional packages beyond the Streamlit app requirements:

```bash
python -m pip install matplotlib seaborn scipy lifelines
```

The preprocessing script samples the large lung-cancer CSV to 100,000 rows by default. Set `SAMPLE_SIZE = None` in [src/01_data_preprocessing.py](/Users/wayne/GitHub/Cancer-Survival-Prediction-System/src/01_data_preprocessing.py) to use the full available dataset, and allow additional memory and training time.

## Input Data

### Lung-Cancer Dataset

[data/Lung Cancer.csv](/Users/wayne/GitHub/Cancer-Survival-Prediction-System/data/Lung%20Cancer.csv) includes patient attributes and outcomes such as:

- Age, sex, BMI, cholesterol level
- Cancer stage
- Smoking status
- Hypertension, asthma, cirrhosis, and other-cancer history
- Family history
- Treatment type
- Diagnosis and treatment dates
- Survival outcome

### Cancer-Risk Dataset

[data/cancer patient data sets.csv](/Users/wayne/GitHub/Cancer-Survival-Prediction-System/data/cancer%20patient%20data%20sets.csv) contains environmental, lifestyle, symptom, and demographic features with **Low**, **Medium**, and **High** risk labels.

The repository contains serialized artifacts created by the preprocessing and training scripts. If these files are missing or incompatible with the installed package versions, rerun the applicable training pipeline before starting the app.

## Model and Analysis Outputs

The saved outputs include:

- Classifier, regression, cancer-risk, and treatment artifacts under `models/`
- Classification metrics in `results/classification_results.csv`
- Treatment-stage comparisons in `results/treatment_effectiveness.csv`
- Cancer-risk model comparisons and feature importance
- Cox model summaries and hazard-ratio plots
- Kaplan-Meier survival curves
- Confusion matrices, ROC curves, precision-recall curves, calibration curves, and performance dashboards

The repository currently includes a sample classification result in which XGBoost with scaled positive class weighting achieved the highest reported recall (`43.5%`) among the survival models. Cancer-risk model results in `results/cancer_risk_prediction/model_comparison.csv` report `100%` for the evaluated models, while treating those numbers cautiously: perfect benchmark performance may indicate an easy or unrepresentative dataset and should be confirmed through external validation.

Model accuracy depends on the data distribution and preprocessing choices and is not a guarantee of real-world performance.

## Docker Details

The Docker image:

- Uses `python:3.11-slim`
- Installs build tools for compiled Python dependencies
- Installs packages from `streamlit_app/requirements.txt`
- Copies the application, data, and model artifacts into `/app`
- Runs Streamlit on `0.0.0.0:8501`

To build and run only the image:

```bash
docker build -t cancer-survival-prediction .
docker run --rm -p 8501:8501 cancer-survival-prediction
```

## Troubleshooting

### Streamlit cannot load a model

Ensure `models/` and `data/` exist at the repository root and contain the expected `.pkl` files. Re-run preprocessing and training if artifacts are missing.

### Docker reports a missing artifact

Rebuild the image after adding or regenerating model or data files:

```bash
docker compose build --no-cache
docker compose up
```

### XGBoost cannot import

Install or rebuild the app environment from `streamlit_app/requirements.txt`. On macOS, an environment with XGBoost support is recommended:

```bash
python -m pip install --upgrade xgboost
```

### Training fails with missing intermediate files

Start with [src/01_data_preprocessing.py](/Users/wayne/GitHub/Cancer-Survival-Prediction-System/src/01_data_preprocessing.py), then continue the pipeline in numerical order.

### Port 8501 is already in use

Stop the existing process or change the host mapping in `docker-compose.yml`, for example:

```yaml
ports:
  - "8502:8501"
```

## Responsible Use

The models in this project are experimental and use retrospective data. Before any clinical or population-health use:

- Validate performance on independent, representative cohorts
- Assess calibration and subgroup fairness
- Establish confidence intervals and uncertainty reporting
- Review data leakage and censoring assumptions
- Integrate clinical oversight and governance
- Confirm compliance with applicable privacy and medical-regulation requirements
- Never present model output as an individualized guarantee

## License

No license file is currently included in this repository. Review the provenance of datasets and models before redistributing or deploying derived artifacts.

## Disclaimer

This tool supports clinical decision-making and is not a substitute for professional judgment. Validate outputs before clinical use.
