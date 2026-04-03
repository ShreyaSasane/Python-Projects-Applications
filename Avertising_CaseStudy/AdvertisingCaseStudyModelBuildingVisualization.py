import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def MarvellousAdvertise(DataPath):

    Boarder = "-"*40
    #------------------------------------------------------------------
    #       Step 1 : Load dataset
    #------------------------------------------------------------------
    Boarder = "-"*40
    print("Step 1 : Load dataset")
    Boarder = "-"*40
    df = pd.read_csv(DataPath)

    print("Few records from the dataset :")
    print(df.head())

    #------------------------------------------------------------------
    #       Step 2 : Remove unwanted columns
    #------------------------------------------------------------------
    Boarder = "-"*40
    print("Step 2 : Remove unwanted columns")
    Boarder = "-"*40

    print("Shape of dataset before removal",df.shape)

    if 'Unnamed: 0' in df.columns:

        df.drop(columns=['Unnamed: 0'], inplace= True)

    print("Shape of dataset after removal",df.shape)

    print(Boarder)
    print("Clean dataset is : ")
    print(Boarder)

    print(df.head())

    #------------------------------------------------------------------
    #       Step 3 : Check missing values
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 3 : Check missing values")
    print(Boarder)

    print("Missing values count : ")
    print(df.isnull().sum())

    #------------------------------------------------------------------
    #       Step 4 : Display statistical summary
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 4 : Display statistical summary")
    print(Boarder)

    print(df.describe())

    #------------------------------------------------------------------
    #       Step 5 : Correlation between columns
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 5 : Correlation between columns")
    print(Boarder)

    print("Correlation Matrix : ") 
    print(df.corr())

    #------------------------------------------------------------------
    #       Step 6 : Split dataset into independent and dependent variables
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 6 : Split dataset into independent and dependent variables")
    print(Boarder)

    X = df[['TV', 'radio', 'newspaper']]

    Y = df['sales']

    print("Shape of independent variables",X.shape)
    print("Shape of dependent variables",Y.shape)

    #------------------------------------------------------------------
    #       Step 7 : Split dataset for training and testing
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 7 : Split dataset for training and testing")
    print(Boarder)

    X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

    print("X_train shape : ",X_train.shape)
    print("X_test shape : ",X_test.shape)
    print("Y_train shape : ",Y_train.shape)
    print("Y_test shape : ",Y_test.shape)

    #------------------------------------------------------------------
    #       Step 8 : Create & train the model
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 8 : Create & train the model")
    print(Boarder)

    model = LinearRegression()

    model.fit(X_train,Y_train)

    #------------------------------------------------------------------
    #       Step 9 : Test the model
    #------------------------------------------------------------------

    print(Boarder)
    print(" Step 9 : Test the model")
    print(Boarder)

    Y_pred = model.predict(X_test)

    #------------------------------------------------------------------
    #       Step 10 : Evaluate the model
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 10 : Evaluate the model")
    print(Boarder)

    MSE = mean_squared_error(Y_test,Y_pred)

    RMSE = np.sqrt(MSE)

    R2 = r2_score(Y_test,Y_pred)

    print("Mean square error : ",MSE)
    print("Root mean square Error : ",RMSE)
    print("R square value : ",R2)

    #------------------------------------------------------------------
    #       Step 11 : Calculate model coefficient
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 11 : Calculate model coefficient")
    print(Boarder)

    for column, value in zip(X.columns, model.coef_):     #zip is used to merge
        print(f"Column : {value}")

    print("Intercept : ",model.intercept_)

    #------------------------------------------------------------------
    #       Step 12 : Compare the actual and predicted values
    #------------------------------------------------------------------

    print(Boarder)
    print("Step 12 : Compare the actual and predicted values")
    print(Boarder)

    Result = pd.DataFrame({'Actual sale' : Y_test.values,
                          'Predicted sale' : Y_pred
                            })
    
    print(Result.head())

    #------------------------------------------------------------------
    #       Step 13 : Plot actual VS Predicted
    #------------------------------------------------------------------

    print(Boarder)
    print(" Step 13 : Plot actual VS Predicted")
    print(Boarder)
    
    plt.figure(figsize=(8,5))
    plt.scatter(Y_test,Y_pred)
    plt.xlabel("Actual sale")
    plt.ylabel("Predicted sales")
    plt.title("Actual sales VS Predicted sales")
    plt.grid(True)
    plt.show() 

def main():
   MarvellousAdvertise("Advertising.csv")
if __name__ == "__main__":
    main()

#assignment madhli ekhadi jamli tr karun yaychy (head brain Classification kara)