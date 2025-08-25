from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sklearn.linear_model as lr
import sklearn.neighbors as knn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import joblib

data=pd.read_csv("car_condition_resale_100k.csv")
x = data[["CarAgeYears","MileageKm","FuelEfficiencyKmPerL","AccidentCount","MaintenanceCostINR","EngineCC"]]
y = data[["ResaleCondition"]]
x_train,x_test,y_train,y_test = train_test_split(
    x,y, test_size=0.2
)
lr.model = knn.KNeighborsClassifier(n_neighbors=4)
lr.model.fit(x_train,y_train)
y_pred = lr.model.predict(x_test)
print("Accuracy Score:", round(accuracy_score(y_test,y_pred) * 100, 2), "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test,y_pred))
joblib.dump(lr.model,"car_fit.pkl")
print("Training completed")
