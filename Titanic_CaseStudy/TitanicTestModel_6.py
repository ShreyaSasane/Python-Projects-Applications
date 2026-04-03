import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib           #hya madhe hdd vr store karnyache functions ahet

#-------------------------------------------------------------------
#   Function Name  : LoadPreserveModel
#   Description    : It is used to load preserve model
#   Parameters     : model, filename
#   Returns        : Model
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------


def LoadPreserveModel(filename):

    loaded_model = joblib.load(filename)

    print("Model successfully loaded")

    return loaded_model

#-------------------------------------------------------------------
#   Function Name  : PreserveModel
#   Description    : It is used to preserve model on secondary 
#   Parameters     : model, filename
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def PreserveModel(model,filename):
    joblib.dump(model,filename)

    print("Model preserved successfully with name : ",filename)
#-------------------------------------------------------------------
#   Function Name  : TrainTitanicModel
#   Description    : It does split X, Y, traing data, testing data
#   Parameters     : df -> dataframe
#   Returns        : None
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def TrainTitanicModel(df):

    #split the features and labels
    X = df.drop("Survived", axis = 1)

    Y = df["Survived"]

    print("Independent : ")
    print(X.head())

    print("Dependent : ")
    print(Y.head())

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2,random_state=42)

    print("X_train shape",X_train.shape)
    print("X_test shape",X_test.shape)
    print("Y_train shape",Y_train.shape)
    print("Y_test shape",Y_test.shape)

    model = LogisticRegression(max_iter= 1000)

    model.fit(X_train,Y_train)

    print("Model trained successfully")

    print("\nIntercept of model : ")
    print(model.intercept_)

    print("\nCoefficient of model ")

    for feature,coefficient in zip(X.columns, model.coef_[0]):
        print(feature, ":",coefficient)

    PreserveModel(model, "marvelloustitanic.pkl")

    loaded_model = LoadPreserveModel("marvelloustitanic.pkl")

    Y_pred = loaded_model.predict(X_test)

    accuracy = accuracy_score(Y_pred,Y_test)

    print("Accuracy is : ",accuracy*100)

    cm = confusion_matrix(Y_pred,Y_test)

    print("Confusion matrix is : ")
    print(cm)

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
#   Function Name  : CleanTitanicData
#   Description    : It does preprocessing(EDA)
#                    It removes unnecessary columns
#                    It handles missing values 
#                    It converts text data to numeric format
#                    It does encoding to categorical columns 
#
#   Parameters     : df -> pandas dataframe
#   Returns        : df -> clean pandas dataset
#
#   Date           : 14-03-2026
#   Author         : Shreya Siddharth Sasane
#-------------------------------------------------------------------

def CleanTitanicData(df):
    DisplayInfo("Step 2 : Original data")

    print(df.head())

    #Remove unnecessary columns

    drop_columns = ["Passengerid", "zero", "Name", "Cabin"]

    existing_columns = [col for col in drop_columns if col in df.columns]

    print("\nColumns to be droped : ")
    print(existing_columns)

    #Drop the unwanted columns 
    df = df.drop(columns = existing_columns)

    DisplayInfo("Step 2 : Data after column removal")

    print(df.head())

     #Handle Age column
    if "Age" in df.columns:
        print("Age column before filling missing values")
        print(df["Age"].head(10))

        #coerce -> invalid values gets converted as NaN (like None)
        df["Age"] = pd.to_numeric(df["Age"], errors= "coerce")

        age_median = df["Age"].median()

        #Replace missing values with median
        df["Age"] = df["Age"].fillna(age_median)

        print("\nAge column after preprocesing : ")
        print(df["Age"].head(10))


        #Handle fare column 

        if "Fare" in df.columns:
            print("\n Fare column before preprocessing :")
            print(df["Fare"].head(10))

            df["Fare"] = pd.to_numeric(df["Fare"], errors= "coerce")

            fare_median = df["Fare"].median()

            print("\n Median of fare column is : ",fare_median)

            #Replace missing values with median
            df["Fare"] = df["Fare"].fillna(fare_median)

            print("\nFare column after preprocesing : ")
            print(df["Fare"].head(10))

        #Handle Embark column - south north kuthe room ghetly hya mule assign hote

        if "Embarked" in df.columns:
            print("\n Embarked column before prepocessing")
            print(df["Embarked"].head(10))


            #astype -> convert any datatype in string it is like tostring method
            #due to this line it covert the data into string
            df["Embarked"] = df["Embarked"].astype(str).str.strip()

            #Remove missing values 
            df["Embarked"] = df["Embarked"].replace(['nan', 'None', ''],np.nan)

            #mode() -> Get most frequent value
            embarked_mode = df["Embarked"].mode()[0]

            print("Mode of embarked column : ", embarked_mode)
            
            #Replace 
            df["Embarked"] = df["Embarked"].fillna(embarked_mode)
            
            print("\Embarked column after preprocesing : ")
            print(df["Embarked"].head(10))


            #Handle Sex column :
            if "Sex" in df.columns:
                print("\n Sex column before preprocessing :")
                print(df["Sex"].head(10))

                df["Sex"] = pd.to_numeric(df["Sex"], errors= "coerce")

                print("\Sex column after preprocesing : ")
                print(df["Sex"].head(10))

            DisplayInfo("Data after perprocessing")
            print(df.head())

            print("\nMissing values after preprocessing")
            print(df.isnull().sum())

            #Encode Embarked column
            df = pd.get_dummies(df,columns=['Embarked'], drop_first= True)
            print("\nData after encoding")

            print(df.head())
            print("Shape of dataset : ",df.shape)

            #Convert boolean columns into integer
            for col in df.columns:
                if df[col].dtype == bool:
                    df[col] = df[col].astype(int)

            print("\n Dat after encoding")

            print(df.head())

    return df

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

    df = CleanTitanicData(df)

    TrainTitanicModel(df)
    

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