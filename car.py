import joblib
model = joblib.load("car_fit.pkl")

car_age = int(input("Enter Car Age (years): "))
mileage = float(input("Enter Mileage (km): "))
fuel_efficiency = float(input("Enter Fuel Efficiency (km/l): "))
accident_count = int(input("Enter Accident Count: "))
maintenance_cost = float(input("Enter Maintenance Cost (INR): "))
engine_cc = int(input("Enter Engine CC: "))

features = [[car_age, mileage, fuel_efficiency, accident_count, maintenance_cost, engine_cc]]
result = model.predict(features)
print("Predicted Resale Condition:", result[0])