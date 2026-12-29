from .model import WeatherModel
from .evaluation import EvaluateModel

if __name__ == "__main__":
    model = WeatherModel()

    model.split_data()
    model.train_classifier()

    pred, prob = model.predict_proba()

    evaluation = EvaluateModel(
        model.y_clf_test,
        pred
    )

    results = evaluation.evaluate()
    print("\nEvaluation Results:\n", results)
