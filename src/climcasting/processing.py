import pandas as pd
from pathlib import Path


class DataProcessor:
    def __init__(self):
        self.data = None
        self.X = None
        self.y_classification = None
        self.y_regression = None

    def load_data(self):
        data_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / "weather_data.csv"
        )
        self.data = pd.read_csv(data_path)
        return self.data
    def prepare_features(self):
        self.X = self.data.loc[:,[
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_max",
    "cloud_cover_mean"
]]
        self.X = self.X.iloc[:-1].copy()
        return self.X
    def prepare_targets(self):
        self.y_regression = self.data["rain_sum"].shift(-1)
        self.y_regression = self.y_regression.iloc[:-1].copy()
        self.y_classification = (self.y_regression > 0.1).astype(int)

        return self.y_regression,self.y_classification



if __name__ == "__main__":
    processor = DataProcessor()
    processor.load_data()
    X = processor.prepare_features()
    processor.prepare_targets()
    print(processor.X.head())
    print(processor.X.shape)
    print(processor.y_regression.head())
    print(processor.y_classification.value_counts())
