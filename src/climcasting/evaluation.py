from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

class EvaluateModel:
    def __init__(self,y_true,y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.Accuracy_score = None
        self.Precision_score = None
        self.Recall_score = None
        self.F1_score = None
        self.Confusion_matrix = None
    def evaluate(self):
        self.Accuracy_score = accuracy_score(self.y_true,self.y_pred)
        self.Precision_score = precision_score(self.y_true,self.y_pred)
        self.Recall_score = recall_score(self.y_true,self.y_pred)
        self.F1_score = f1_score(self.y_true,self.y_pred)
        self.Confusion_matrix = confusion_matrix(self.y_true,self.y_pred)

        return {"Accuracy_score":self.Accuracy_score,
                "Preciosn_score":self.Precision_score,
                "Recall_score":self.Recall_score,
                "F1_score":self.F1_score,
                "Confusion_matrix":self.Confusion_matrix}
