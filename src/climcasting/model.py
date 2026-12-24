from src.climcasting.processing import DataProcessor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class ClimCastingModel:
    def __init__(self):
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None
        self.y_proba = None
        self.model = None

    def prepare_data(self):
        processor = DataProcessor()
        features, rain_amount = processor.load_data()
        self.X = features.drop(columns=["dry_days"])
        self.y = (rain_amount > 0).astype(int).rename("is_raining")
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
        ) = train_test_split(
            self.X,
            self.y,
            random_state=42,
            stratify=self.y,
            test_size=0.2,
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_model(self):
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        self.model.fit(self.X_train, self.y_train)
        return self.model

    def predict(self):
        self.y_pred = self.model.predict(self.X_test)
        return self.y_pred

    def predict_proba(self):
        self.y_proba = self.model.predict_proba(self.X_test)
        return self.y_proba


if __name__ == "__main__":
    model = ClimCastingModel()
    model.prepare_data()
    model.train_model()
    prediction = model.predict()
    probabilities = model.predict_proba()
    print(model.X_train.shape)
    print(model.X_test.shape)
    print("Model:", model.model)
    print("Training Completed")
    print("Actual values :",model.y_test.head().values)
    print("Predicted Values :",prediction[:5])
    print("First 5 probabilities :",probabilities[:5])
