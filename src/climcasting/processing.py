import pandas as pd
from pathlib import Path


class DataProcessor:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None

    def load_data(self):
        data_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / "weather_data.csv"
        )
        self.data = pd.read_csv(data_path)
        self.X = self.data.drop(columns=["time", "rain_sum"])
        self.y = self.data["rain_sum"]

        return self.X, self.y


if __name__ == "__main__":
    processor = DataProcessor()
    processor.load_data()
    print(processor.data.head())
    print(processor.X.head())
    print(processor.y.head())
