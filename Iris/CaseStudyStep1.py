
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
print(df.head())        #head hives the first 5 entries from the dataset
print(df.tail())        #it gives alst 5 entries it is inbuilt method from pandas library

#################################################################
#Step 1 : Load the dataset
#################################################################



