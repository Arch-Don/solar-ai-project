# Solar AI Project

A machine learning system for predicting solar power generation from historical solar-generation and weather data.

## Project Overview

This project uses historical solar generation and weather measurements to build a regression model that predicts solar power generation.

The project covers the complete machine learning workflow:

- Data loading
- Data cleaning
- Feature engineering
- Time-based train/validation/test splitting
- Baseline modeling
- XGBoost modeling
- Model evaluation
- Model deployment
- Flask API
- Web interface

## Dataset

The dataset contains solar-generation and weather observations recorded at multiple sites.

Important variables include:

- SiteKey
- Timestamp
- SolarGeneration
- AirTemperature
- ApparentTemperature
- DewPointTemperature
- RelativeHumidity
- WindSpeed

Time-based features were also created, including:

- Hour
- Day
- Month
- Year
- DayOfWeek
- Hour_sin
- Hour_cos
- Month_sin
- Month_cos

Lag features were created from previous solar-generation observations.

## Machine Learning Model

The main model used is XGBoost regression.

A persistence baseline was first established before training the machine learning model.

The model was evaluated using:

- MAE
- RMSE
- R²

## Deployment

The trained deployment model is stored in:

```text
models/deployment_xgboost.pkl