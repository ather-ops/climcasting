# 🌦️ ClimCasting

### Understand the atmosphere. Predict what comes next.

ClimCasting is an atmospheric intelligence project focused on weather prediction and environmental insights using machine learning.

The project is being developed step by step, starting with rainfall prediction and gradually expanding towards a broader weather forecasting platform.

## Current Progress

The first machine learning pipeline for rainfall classification is implemented.

### Data Collection & Processing
- Historical weather data collected using the Open-Meteo Historical Weather API.
- Dataset covers 2021–2025.
- Data exploration and preprocessing completed.
- Weather features prepared for next-day rainfall prediction.
- Classification target:
  - `0` — No rain
  - `1` — Rain expected (more than 0.1 mm)

### Machine Learning

A Logistic Regression classifier is trained using:

- Mean temperature
- Maximum temperature
- Mean relative humidity
- Mean atmospheric pressure
- Maximum wind speed
- Mean cloud cover

**Training approach:**
- 80% training data
- 20% testing data
- Chronological train-test split to preserve time order.
- StandardScaler and Logistic Regression combined using a Scikit-learn Pipeline.

## Model Evaluation

Current classification results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 73.42% |
| Precision | 65.67% |
| Recall | 63.31% |
| F1-score | 64.47% |

### Confusion Matrix

```text
                 Predicted
                 No Rain   Rain
Actual No Rain     180      46
Actual Rain         51      88
```

The model correctly classified 180 no-rain days and 88 rainy days in the test set.

These results represent an initial baseline and will be improved through further experimentation.

## Upcoming Development

- [ ] Add automated tests using pytest.
- [ ] Build an interactive Streamlit application.
- [ ] Allow users to enter current weather features.
- [ ] Generate rainfall predictions from user-provided features.
- [ ] Display prediction probabilities and results.
- [ ] Develop a rainfall regression model to estimate expected rainfall in millimetres.
- [ ] Combine classification and regression into a unified prediction interface.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Requests
- Matplotlib
- Seaborn
- Streamlit (planned)

## Project Vision

ClimCasting aims to grow into a complete atmospheric intelligence platform capable of providing weather forecasts, rainfall estimates, environmental analysis, and climate insights.

**This is an ongoing learning and engineering project.**
