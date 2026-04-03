#data loading unloading, manipulation for the data
import pandas as pd
#used for grapgical visualisation
import matplotlib.pyplot as plt
#used to decide the model(Algorithm)
from sklearn.model_selection import train_test_split
#here imported the decided model(Algorithm)
from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
                                accuracy_score,
                                confusion_matrix,
                                classification_report,
                                ConfusionMatrixDisplay
                            )
#imported this for better graphicval visualisation 
import seaborn as sns

border = "-"*50

#################################################################
#Step 1 : Load the dataset
#################################################################

print(border)
print("Step 1 : Load the dataset")
print(border)

DataSetPath = "iris.csv"

df = pd.read_csv(DataSetPath)

print("Dataset gets loaded successfully")
print("Initial entries from dataset : ")
print(df.head())

#################################################################
#Step 2 : Data Analysis (EDA) expolatory data analysis
#################################################################

print(border)
print("Step 2 : Data Analysis (EDA) expolatory data analysis")
print(border)

print("Shape of dataset : ",df.shape)
print("Column names : ",list(df.columns))

print("Missing values (Per Column)")
print(df.isnull().sum())

print("Class distribution (species count)")

print(df["species"].value_counts())

print("Statistical Report Of Dataset")
print(df.describe())

#################################################################
#
#Step 3 : Decide independent and dependent variables
#
#################################################################

print(border)
print("Step 3 : Decide independent and dependent variables")
print(border)

#   X:  Independent variable / Features
#   Y:  Dependent variables /  labels

feture_cols = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

X = df[feture_cols]
Y = df["species"]

print("X Shape : ",X.shape)
print("Y Shape : ",Y.shape)

#################################################################
#
#Step 4 : Visualisation of dataset
#
#################################################################

print(border)
print("Step 4 : Visualisation of dataset")
print(border)

#scatter plot
plt.figure(figsize=(7,5))       #size for graph

for sp in df["species"].unique():   #3time iterate karna 
    temp = df[df["species"] == sp]
    plt.scatter(temp["petal length (cm)"], temp["petal width (cm)"], label = sp)

plt.title("Iris : Petal Length Vs Petal Width")
plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")

plt.legend()    #hyachya mule kalt konta colour kontya sathi ahe
plt.grid(True) #hyachya mule square box aale
plt.show()

#################################################################
#Step 5 : Split the dataset for training and testing
#################################################################

print(border)
print("Step 5 :  Split the dataset for training and testing")
print(border)
print()
#test size = 20%
#train size = 80%

X_train, X_test, Y_train, Y_test = train_test_split(

        X,
        Y,
        test_size=0.5,   #test sathi 20% dila data
        #train_size=0.8 #hya mule 80% data training la jato
        random_state=42 #shuffle honar 
)

print("Data spliting activity done")

print("X - Indpendent : ",X.shape)               #(150,4)
print("Y - Dependent : ",Y.shape)                #(150,)
print(border)
print("X_train : ",X_train.shape)               #(120,4)
print("X_test : ",X_test.shape)                 #(30,4)
print(border)
print("Y_train : ",Y_train.shape)               #(120,)
print("Y_test : ",Y_test.shape)                 #(30,)

#################################################################
#Step 6 : Build the model
#################################################################

print(border)
print("Step 6 :  Build the model")
print(border)

print("We are going to use decision tree classifier")       #supervised -> classification

Model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,    #hyperparametertunning ha parameter ahe
    random_state=42
)

print("Model successfully created : ",Model)

#################################################################
#Step 7 : Train the model
#################################################################

print(border)
print("Step 7 :  Train the model")
print(border)

Model.fit(X_train,Y_train)
print("Model traing completed")

#################################################################
#Step  8: Test(Evalute) the model
#################################################################

print(border)
print("Step  8: Test the model")
print(border)

Y_pred = Model.predict(X_test)

print("Model Evaluation(testing) complete")

print(Y_pred.shape)
print(Y_test)

print("Predicted answer : ")
print(Y_pred)

#################################################################
#Step  9: Evalute the model performance
#################################################################

print(border)
print("Step  9: Evalute the model performance")
print(border)

accuracy = accuracy_score(Y_test,Y_pred)

print("Accuracy of a model is : ",accuracy*100)

cm = confusion_matrix(Y_test,Y_pred)
print("Confusion matrix : ")
print(cm)

print("Classification  Report : ")
print(classification_report(Y_test, Y_pred))

#################################################################
#Step  10: Plot confusion matrix
#################################################################

print(border)
print("Step  10: plot confusion matrix")
print(border)

data = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=Model.classes_)
data.plot()
plt.title("Confusion matrix of iris dataset")
plt.show()
