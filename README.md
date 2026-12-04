# Machine Learning, Deep Learning, NLP & ML Engineering – Projects

This repository collects projects from my M.Sc. studies in *Applied Artificial Intelligence* and my Machine Learning Engineering training. They cover medical image and text classification, time-series forecasting, data pipelines, putting ML code into production-ready shape and deploying models as public APIs.

**Technologies:** Python · TensorFlow / Keras · PyTorch · Hugging Face Transformers · scikit-learn · XGBoost · Optuna · SHAP · Pandas / NumPy · SQL / DuckDB · Prefect · MLflow · FastAPI · SQLAlchemy · PostgreSQL · DVC · Docker · Render · Prometheus · Grafana · Evidently · GitHub Actions · pytest · uv

## Overview

| # | Project | Area | Key technologies |
|---|---|---|---|
| 1 | [Pneumonia Detection](#1-pneumonia-detection) | Computer vision | TensorFlow / Keras, CNN |
| 2 | [Lung Disease Classification](#2-lung-disease-classification) | Computer vision | CNN-LSTM, Albumentations, class weights |
| 3 | [Disease Categorisation](#3-disease-categorisation-nlp) | NLP | Bio_ClinicalBERT, XGBoost, Optuna |
| 4 | [Electricity Price Forecasting](#4-electricity-price-forecasting) | Time series | PyTorch, LSTM / GRU, ARIMA |
| 5 | [NYC Taxi Revenue Pipeline](#5-nyc-taxi-revenue-pipeline-elt) | Data engineering | DuckDB, SQL, Prefect, pytest |
| 6 | [House Price Refactoring & CRUD API](#6-house-price-data--refactoring--crud-api) | ML engineering | FastAPI, SQLAlchemy, PostgreSQL, Docker |
| 7 | [NYC Taxi Trip Duration](#7-nyc-taxi-trip-duration--training-tracking--deployment) | MLOps & deployment | MLflow, Optuna, FastAPI, Docker, Render · [live demo](https://taxi-duration-api.onrender.com/docs) |
| 8 | [NYC Taxi Trip Duration – MLOps Workflow](#8-nyc-taxi-trip-duration--mlops-workflow) | MLOps & monitoring | DVC, MLflow, GitHub Actions, FastAPI, Docker, Prometheus, Grafana, Evidently |

---

## Machine Learning & Deep Learning

### 1. Pneumonia Detection
Binary classification of chest X-rays (*normal* vs. *pneumonia*).

- **Approach:** custom CNN with four convolutional blocks, dropout and early stopping.
- **Data pipeline:** pixel normalisation and data augmentation (flip, rotation).
- **Result:** **78 % test accuracy** on 624 unseen X-rays (97.8 % on validation data split from the training set, which shares patients with it).
- **Technologies:** TensorFlow / Keras, NumPy, Matplotlib.
- 📓 [`ML Pneumonia Detection.ipynb`](ML%20Pneumonia%20Detection.ipynb)

### 2. Lung Disease Classification
Multi-class classification of X-ray images into **four disease classes**.

- **Approach:** CNN-LSTM hybrid model with systematic hyperparameter tuning.
- **Class imbalance:** class-weighted training compared with the unweighted model, evaluated with per-class recall.
- **Data augmentation:** Albumentations (rotation, shift/scale, horizontal flip, brightness/contrast) on 50 % of each class to reduce overfitting.
- **Result:** **92.7 % test accuracy** with the best hyperparameter configuration.
- **Technologies:** TensorFlow / Keras, Albumentations, scikit-learn, OpenCV, NumPy.
- 📓 [`ML Lung Disease Classification.ipynb`](ML%20Lung%20Disease%20Classification.ipynb)

### 3. Disease Categorisation (NLP)
NLP pipeline that assigns unstructured medical texts to **five disease categories**.

- **Approach:** fine-tuning of the domain-specific language model **Bio_ClinicalBERT** with a class-weighted loss; its logits then serve as features for an XGBoost classifier.
- **Class imbalance:** SMOTE and class weights; hyperparameter optimisation with Optuna, model interpretation with SHAP.
- **Result:** **64 % test accuracy** (macro F1 0.64) across the five categories; the XGBoost stage adds about one percentage point over the fine-tuned language model alone.
- **Technologies:** PyTorch, Hugging Face Transformers, scikit-learn, XGBoost, Optuna, SHAP.
- 📓 [`NLP Disease Categorisation.ipynb`](NLP%20Disease%20Categorisation.ipynb)

### 4. Electricity Price Forecasting
Forecasting hourly electricity prices from historical energy and weather data.

- **Data preparation:** merging energy and weather time series, ARIMA-based imputation of missing values, sequence generation, min-max scaling of the features and a standardised target.
- **Approach:** comparison of two deep learning architectures (**LSTM vs. GRU**) with early stopping.
- **Result:** the GRU produced more accurate forecasts (R² ≈ 0.40, MAE ≈ 5.3 €/MWh) than the LSTM (R² ≈ 0.34, MAE ≈ 5.6 €/MWh) and needed fewer epochs.
- **Technologies:** PyTorch, statsmodels (ARIMA), scikit-learn, Pandas, Matplotlib.
- 📓 [`DL Electricity Price Forecasting.ipynb`](DL%20Electricity%20Price%20Forecasting.ipynb)

---

## Data & ML Engineering

### 5. NYC Taxi Revenue Pipeline (ELT)
Local ELT pipeline that downloads three months of NYC Green Taxi trip data (≈ 146,000 trips), loads it unchanged into DuckDB and calculates the daily revenue with SQL.

- **Approach:** separate extract, load and transform modules, a pipeline entry point and the same steps orchestrated as a **Prefect** flow.
- **Data quality:** documented cleaning rules based on the official data dictionary (refunds, disputes, out-of-period trips); idempotent steps.
- **Testing:** pytest tests with a synthetic DuckDB table covering every filter rule and idempotency.
- **Technologies:** Python, SQL, DuckDB, Prefect, pytest, uv.
- 📁 [`data-pipeline/`](data-pipeline/)

### 6. House Price Data – Refactoring & CRUD API
Refactoring of a monolithic data science notebook (King County house sales) into reusable code, plus a REST service.

- **Refactoring:** cleaning and feature engineering (incl. geo-distance features) extracted into side-effect-free functions and pipelines.
- **API:** FastAPI CRUD service with Pydantic validation, SQLAlchemy 2.0 ORM and PostgreSQL running in Docker.
- **Technologies:** Pandas, NumPy, FastAPI, Pydantic, SQLAlchemy, PostgreSQL, Docker.
- 📁 [`house-price-refactoring/`](house-price-refactoring/)

### 7. NYC Taxi Trip Duration – Training, Tracking & Deployment
End-to-end ML project that predicts the duration of NYC Yellow Taxi trips (January 2025, ≈ 3.2M trips) and serves the model as a public API.

- **Approach:** Random Forest with a mean baseline, experiment tracking with MLflow and hyperparameter tuning with Optuna (trials as nested MLflow runs).
- **Serving:** FastAPI `/predict` endpoint with Pydantic validation; the same feature function is used in training and serving.
- **Deployment:** Docker image deployed on Render, with a [live demo](https://taxi-duration-api.onrender.com/docs).
- **Result:** test RMSE of **4.39 minutes** (baseline 9.77, −55 %). Optuna reached 4.06, but the model was 17× larger, so the smaller model was kept in production.
- **Technologies:** scikit-learn, MLflow, Optuna, FastAPI, Pydantic, Docker, Render, uv.
- 📁 [`taxi-duration-deployment/`](taxi-duration-deployment/)

### 8. NYC Taxi Trip Duration – MLOps Workflow
A notebook-based model for NYC Green Taxi trip durations turned into a reproducible, automated and monitored MLOps workflow.

- **Reproducibility:** DVC pipeline (`prepare_data` → `train_model`) with locked dependencies (uv); runs, metrics and the registered model (alias `production`) tracked in MLflow.
- **Automation:** GitHub Actions workflow retrains the model on code, pipeline or dependency changes and stores model and tracking data as build artifacts.
- **Serving:** FastAPI `/predict` with Pydantic validation and the same feature function as in training, packaged with Docker.
- **Monitoring:** Prometheus metrics (prediction count, predicted-duration and latency histograms) and a provisioned Grafana dashboard via Docker Compose; the API logs every request, and Evidently compares the logged requests with the training data (drift) and January with February (drift and regression quality).
- **Testing:** pytest smoke tests for the API and preprocessing, run in CI right after retraining.
- **Result:** test RMSE of **5.07 minutes**; on 10,000 February trips no column drifts and the MAE only moves from 3.44 to 3.50 minutes.
- **Technologies:** scikit-learn, DVC, MLflow, GitHub Actions, FastAPI, Pydantic, Docker, Prometheus, Grafana, Evidently, pytest, uv.
- 📁 [`taxi-duration-mlops/`](taxi-duration-mlops/)

---

## Running the projects

Projects 1–4 were written during my studies; their notebooks and comments are in German. Install the dependencies with `pip install -r requirements.txt`, download the dataset and place it next to the notebook (or attach it to a Kaggle notebook, where it is found automatically):

| Project | Dataset |
|---|---|
| Pneumonia Detection | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) → `chest_xray/` |
| Lung Disease Classification | [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) → `COVID-19_Radiography_Dataset/` |
| Disease Categorisation | [Medical Abstracts TC Corpus](https://github.com/sebischair/Medical-Abstracts-TC-Corpus) → `medical_tc_train.csv`, `medical_tc_test.csv` |
| Electricity Price Forecasting | [Energy consumption, generation, prices and weather](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather) → `energy_dataset.csv`, `weather_features.csv` |

Projects 2 and 3 need a GPU. Projects 5–8 have their own setup instructions in their folders.

---

*The projects are self-contained case studies that deepen the practical side of my studies and training.*
