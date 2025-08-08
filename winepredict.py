import joblib
import numpy as np
model = joblib.load("wine_model.pkl")
print(model.predict(np.array([[  5.2,0.054000000000000006,0.9927,3.54,0.62,12.2]])))