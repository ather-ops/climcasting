from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .processing import DataProcessor
import joblib
class WeatherModel:
    def __init__(self):
        self.X = None
        self.y_regression = None
        self.y_classification = None
        self.X_train = None
        self.X_test = None
        self.y_reg_train = None
        self.y_reg_test = None
        self.y_clf_train = None
        self.y_clf_test = None
        self.y_pred = None
        self.y_proba = None
        self.model = None

    # chronological train test split
    def split_data(self):
        processor = DataProcessor()
        processor.load_data()
        self.X = processor.prepare_features()
        self.y_regression,self.y_classification = processor.prepare_targets()
        split_index = int(len(self.X)*0.80)

        self.X_train = self.X.iloc[:split_index].copy()
        self.X_test = self.X.iloc[split_index:].copy()

        self.y_reg_train = self.y_regression.iloc[:split_index].copy()
        self.y_reg_test = self.y_regression.iloc[split_index:].copy()

        self.y_clf_train = self.y_classification.iloc[:split_index].copy()
        self.y_clf_test = self.y_classification.iloc[split_index:].copy()

        return (self.X_train,self.X_test, self.y_reg_train,self.y_reg_test,self.y_clf_train,self.y_clf_test)

    # Training te Model
    def train_classifier(self):
        self.model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
        self.model.fit(self.X_train, self.y_clf_train)

        return self.model
    def predict_proba(self):
        self.y_pred = self.model.predict(self.X_test)
        self.y_proba = self.model.predict_proba(self.X_test)
        return self.y_pred, self.y_proba
    def save_model(self):
        if self.model is None:
            raise RuntimeError("Train the model before saving it.")

        artifacts_dir = Path(__file__).resolve().parents[2] / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifacts_dir / "weather_model.joblib"
        joblib.dump(self.model, model_path)
        return model_path

if __name__ == "__main__":
    model = WeatherModel()
    model.split_data()
    model.train_classifier()
    saved_path = model.save_model()
    print("Model saved at:",saved_path)
    pred , prob = model.predict_proba()

    print("X train shape:",model.X_train.shape)
    print("X test shape:",model.X_test.shape)
    print("Y reg_train shape:",model.y_reg_train.shape)
    print("Y reg_test shape:",model.y_reg_test.shape)
    print("Y clf test shape:",model.y_clf_test.shape)
    print("Y clf train shape:",model.y_clf_train.shape)
    print("Modeltrained successfully")
    print("Predictions:", pred[:10])
    print("Probabilities:", prob[:5])
