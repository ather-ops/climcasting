# 🌦️ ClimCasting

### Understand the atmosphere. Predict what comes next.

ClimCasting is a machine learning weather prediction project focused on understanding atmospheric conditions and predicting next-day rainfall.

<p align="center">
  <a href="https://climcasting-app.streamlit.app/">
    <strong>🌐 Live Demo — Try ClimCasting</strong>
  </a>
</p>

![ClimCasting Cover](artifacts/cover.png)

---

## Project Overview

ClimCasting aims to grow into an atmospheric intelligence platform for weather prediction, environmental analysis, and climate insights.

The project is being developed in phases, beginning with a machine learning MVP for next-day rainfall classification.

<details>
<summary><strong>Phase 1 — MVP Completed</strong></summary>

- Historical weather data collection and preprocessing.
- Exploratory data analysis.
- Logistic Regression classification model.
- Model evaluation and persistence.
- Interactive Streamlit application.
- User-input-based rainfall predictions.
- Rain and no-rain probability estimates.
- Automated tests using pytest.

</details>

## Features

- **Weather Inputs:** Enter six atmospheric measurements.
- **Rainfall Classification:** Predict whether rainfall is expected tomorrow.
- **Probability Estimates:** View predicted rain and no-rain probabilities.
- **Interactive Interface:** Use the deployed Streamlit application.
- **Saved ML Pipeline:** Load the trained model for predictions.
- **Automated Testing:** Verify data processing and model functionality.

## Machine Learning Approach

### Dataset

Historical weather data was collected using the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).

| Property | Details |
|---|---|
| Location | Srinagar, Jammu and Kashmir, India |
| Period | January 2021 – December 2025 |
| Original observations | 1,826 daily records |
| Prepared observations | 1,825 records |

### Input Features

The model uses six atmospheric features:

| Feature | Description |
|---|---|
| `temperature_2m_mean` | Mean daily temperature |
| `temperature_2m_max` | Maximum daily temperature |
| `relative_humidity_2m_mean` | Mean relative humidity |
| `pressure_msl_mean` | Mean sea-level pressure |
| `wind_speed_10m_max` | Maximum wind speed |
| `cloud_cover_mean` | Mean cloud cover |

### Target Variable

The classifier predicts next-day rainfall:

- `0` — No rainfall (≤ 0.1 mm)
- `1` — Rainfall (> 0.1 mm)

### Model Pipeline

- Algorithm: Logistic Regression
- Feature scaling: StandardScaler
- Implementation: Scikit-learn Pipeline
- Data split: Chronological 80/20 train-test split
- Training observations: 1,460
- Testing observations: 365

##  Model Evaluation

Initial test-set performance:

| Metric | Score |
|---|---:|
| Accuracy | 73.42% |
| Precision | 65.67% |
| Recall | 63.31% |
| F1-score | 64.47% |

### Confusion Matrix

| Actual / Predicted | No Rain | Rain |
|---|---:|---:|
| No Rain | 180 | 46 |
| Rain | 51 | 88 |

The model correctly classified 268 out of 365 test observations.

These results establish an initial baseline for future experimentation and improvement.

##  Live Application

Try the deployed application:

### [🌐 Open ClimCasting — Streamlit App](https://climcasting-app.streamlit.app/)

The application allows users to enter atmospheric measurements and receive a next-day rainfall classification with estimated rain and no-rain probabilities.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Joblib | Model persistence |
| Streamlit | Interactive web application |
| Pytest | Automated testing |
| Git & GitHub | Version control |

## Project Structure

```text
climcasting/
│
├── artifacts/
│   ├── cover.png
│   └── weather_model.joblib
│
├── data/
│   └── raw/
│       └── weather_data.csv
│
├── notebooks/
│
├── src/
│   └── climcasting/
│       ├── processing.py
│       ├── model.py
│       └── ...
│
├── tests/
│   ├── test_model.py
│   └── test_preprocessing.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

##  Current Limitations

- The application uses manually entered weather measurements and does not fetch live weather observations.
- The model is an educational MVP, not an operational weather forecasting system.
- Historical observations are used as training inputs. This does not fully reproduce the information available to a real forecasting system at prediction time.
- Predicted probabilities are model estimates and are not necessarily calibrated real-world rainfall probabilities.
- The current implementation focuses on rainfall classification. Rainfall amount regression is planned for a future phase.

## Future Development

### Phase 2 — Model Improvements

- Rainfall regression to estimate rainfall amounts.
- Feature engineering and experimentation.
- Improved model evaluation.
- More rigorous forecasting validation.

### Phase 3 — Atmospheric Intelligence

- Weather data integration.
- Automated weather predictions.
- Environmental insights.
- Broader atmospheric analysis and forecasting capabilities.

## Project Vision

ClimCasting is an ongoing machine learning and engineering project built with the long-term goal of understanding atmospheric conditions and predicting what comes next.

**Phase 1: MVP — Completed.**

---

##License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
