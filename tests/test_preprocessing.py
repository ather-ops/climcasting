from src.climcasting.processing import DataProcessor

def test_load_data():
    data_loader = DataProcessor()
    data_loader.load_data()
    X = data_loader.prepare_features()
    y_reg,y_clf = data_loader.prepare_targets()

    assert len(X) == 1825
    assert len(y_reg) == 1825
    assert len(y_clf) == 1825
def test_feature_columns():
    data_loader = DataProcessor()
    data_loader.load_data()
    X = data_loader.prepare_features()
    assert X.columns.tolist() == [
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_max",
    "cloud_cover_mean"
]

def test_classification_target():
    data_loader = DataProcessor()
    data_loader.load_data()

    y_reg, y_clf = data_loader.prepare_targets()

    expected = (y_reg > 0.1).astype(int)

    assert y_clf.equals(expected)

if __name__ == "__main__":
    test_load_data()
    test_feature_columns()
    test_classification_target()
