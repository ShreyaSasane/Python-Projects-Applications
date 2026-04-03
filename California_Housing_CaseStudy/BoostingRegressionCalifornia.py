import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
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

boost_model = GradientBoostingRegressor(random_state=42,
                                   n_estimators= 100,
                                   learning_rate = 1.0,
                                   max_depth = 3
                    
                                   )

##################################################################
#
#   Step 5 : Train the boost model
#
##################################################################

boost_model.fit(X_train, Y_train)

##################################################################
#
#   Step 7 : test the boosting model
#
##################################################################

Y_pred = boost_model.predict(X_test)

##################################################################
#
#   Step 8 : Evaluate boosting model(mean squared error jevdha kami tevdha model changla)
#
##################################################################

print("MeanSquaredError : ",mean_squared_error(Y_test,Y_pred))

print("R Square : ",r2_score(Y_test,Y_pred)*100)