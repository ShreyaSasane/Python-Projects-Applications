import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib           #hya madhe hdd vr store karnyache functions ahet

#-------------------------------------------------------------------
#   Function Name  : DisplayInfo
#   Description    : It displays the formated title
#   Parameters     : Ntitle (String)
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def DisplayInfo(title):
    print("\n" + "="*70)
    print(title)
    print("="*70)


#-------------------------------------------------------------------
#   Function Name  : ShowData
#   Description    : It shows basic information about dataset
#   Parameters     : df (Dataset)
#                    df -> pandas dataframe object
#                    Message
#                    Message -> Heading text to display
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def ShowData(df,message):

    DisplayInfo(message)

    print("First 5 rows of dataset")
    print(df.head())

    print("\n Shape of dataset")
    print(df.shape)

    print("\nColumn names : ")
    print(df.columns.tolist())

    print("\nMissing values in each column")
    print(df.isnull().sum())

#-------------------------------------------------------------------
#   Function Name  : MarvellousTitanicLogistic
#   Description    : This is main pipe line controller 
#                    It loads the dataset, show raw data
#                    It preprocess the dataset &train the model.
#   Parameters     : DataPath of data set file 
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def MarvellousTitanicLogistic(DataPath):

    DisplayInfo("Step 1 : Loading the data set")

    df = pd.read_csv(DataPath)

    ShowData(df, "Initial dataset")



#-------------------------------------------------------------------
#   Function Name  : main
#   Description    : Staring point of the application
#   Parameters     : None
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def main():
    MarvellousTitanicLogistic("MarvellousTitanicDataset.csv")

if __name__ == "__main__":
    main()