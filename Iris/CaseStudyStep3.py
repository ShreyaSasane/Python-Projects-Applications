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
#Step 3 : Decide independent and dependent variables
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

