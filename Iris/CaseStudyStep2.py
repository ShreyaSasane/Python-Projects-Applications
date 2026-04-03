
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
                                accuracy_score,
                                confusion_matrix,
                                classification_report,
                                ConfusionMatrixDisplay
                            )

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
