import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib
import numpy as np



mydata=pd.read_csv("WineQT.csv")



x=mydata[["fixed acidity","chlorides","density","pH","sulphates","alcohol"]]
y=mydata[["quality"]]


print(mydata)


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5)



model=Sequential()
model.add(Dense(10,activation='relu',input_shape=(6,) ))
model.add((Dense(10,activation='relu')))
model.add(Dense(10,activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam',loss='mse')
model.fit(x_train,y_train,epochs=100)

joblib.dump(model,"wine_model.pkl")
print("Training is completed")

test_result=model.predict(x_test)

print("MSE",mean_squared_error(y_test,test_result))
print("RMSE",np.sqrt(mean_squared_error(y_test,test_result)))