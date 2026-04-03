import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, r2_score
##################################################################
#
#   Step 1 : Load the dataset
#
##################################################################

df = pd.read_csv("California_Housing.csv")

print("Shape of dataset : ",df.shape)
print("First 5 records are : ",df.head())

##################################################################
#
#   Step 2 : Seperate features and labels
#
##################################################################

X = df.drop("target",axis = 1)
Y = df["target"]

##################################################################
#
#   Step 3 : Split the dataset for training and testing
#
##################################################################

X_train, X_test, Y_train, Y_test = train_test_split(X, Y,test_size= 0.2,random_state=42)

##################################################################
#
#   Step 4 : Create base model (Homogenous) hite linearRegression pn deu shakto
#
##################################################################

base_model = DecisionTreeRegressor(random_state=42)

##################################################################
#
#   Step 5 : Create bagging model
#
##################################################################

bagging_model = BaggingRegressor(
                                    estimator = base_model,
                                    n_estimators = 10,
                                    random_state = 42
                                )


##################################################################
#
#   Step 6 : Train the bagging model
#
##################################################################

bagging_model.fit(X_train, Y_train)

##################################################################
#
#   Step 7 : test the bagging model
#
##################################################################

Y_pred = bagging_model.predict(X_test)

##################################################################
#
#   Step 8 : Evaluate bagging model(mean squared error jevdha kami tevdha model changla)
#
##################################################################

print("MeanSquaredError : ",mean_squared_error(Y_test,Y_pred))

print("R Square : ",r2_score(Y_test,Y_pred)*100)