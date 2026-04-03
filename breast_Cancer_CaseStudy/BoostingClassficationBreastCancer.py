import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,classification_report

##################################################################
#
#   Step 1 : Load the dataset
#
##################################################################

df = pd.read_csv("breast_Cancer.csv")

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
#   Step 4 : Create boosting model (AdaBoost)
#
##################################################################

boost_model = AdaBoostClassifier(
                                    random_state=42,
                                    n_estimators = 50,
                                    learning_rate= 1.0 #dar veles 1 ne value vadhavnar
                                )


##################################################################
#
#   Step 5 : Train the boosting model
#
##################################################################

boost_model.fit(X_train, Y_train)

##################################################################
#
#   Step 6 : test the boosting model
#
##################################################################

Y_pred = boost_model.predict(X_test)

##################################################################
#
#   Step 7 : Evaluate boost model
#
##################################################################

print("Boost accuracy : ", accuracy_score(Y_test,Y_pred) * 100)

print("Confusion matrix : ")
print(confusion_matrix(Y_test, Y_pred))