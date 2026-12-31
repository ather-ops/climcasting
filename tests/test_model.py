from src.climcasting.model import WeatherModel

def test_train_split():
    model = WeatherModel()
    x_train,x_test,y_reg_train,y_reg_test , y_clf_train,y_clf_test = model.split_data()

    assert len(x_train) == len(y_reg_train)
    assert len(x_train) == len(y_clf_train)
    assert len(y_reg_train) == len(y_clf_train)
    assert len(x_test) == len(y_reg_test)
    assert len(x_test) == len(y_clf_test)
    assert len(y_reg_test) == len(y_clf_test)

def test_model():
    model = WeatherModel()
    x_train,x_test,y_reg_train,y_reg_test , y_clf_train,y_clf_test = model.split_data()
    model.train_classifier()
    y_pred , y_proba = model.predict_proba()

    assert len(x_test) == len(y_pred)
    assert len(y_reg_test) == len(y_pred)
    assert len(y_clf_test) == len(y_pred)
    assert len(y_pred)  == len(y_proba)




if __name__ == "__main__":
    test_train_split()
    test_model()
