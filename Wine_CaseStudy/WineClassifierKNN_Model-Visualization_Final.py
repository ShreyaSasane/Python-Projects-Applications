import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

def MarvellousClassifier(DataPath):
    border = "-"*40

    #Step 1 : Load the dataset from CSV file
    print(border)
    print("Step 1 : Load the dataset from CSV file")
    print(border)

    df = pd.read_csv(DataPath)

    print("Some elements from dataset")
    print(df.head())
    print(border)


    #Step 2 : Clean the dataset by removing empty rows

    print(border)
    print("Step 2 : Clean the dataset by removing empty rows")
    print(border)

    df.dropna(inplace = True)
    print("Total records : ",df.shape[0])
    print("Total records : ",df.shape[1])
    print(border)

    #Step 3 : Independent and ependent variables

    print(border)
    print("Step 3 : Independent and ependent variables")
    print(border)
    
    X = df.drop(columns=['Class'])

    Y = df['Class']

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    print(border)
    print("Input columns : ",X.columns.tolist())
    print("Output columns : Class")

    #####################################################################
    #
    #Step 4 : Split the dataset for training and testing
    #
    #####################################################################

    print(border)
    print("Step 4 : Split the dataset for training and testing")
    print(border)

    X_train, X_test, Y_train, Y_test = train_test_split(X,Y,random_state=42,test_size= 0.2, stratify= Y)

    print(border)
    print("Information for training and Testing data")
    print("X_train shape : ",X_train.shape)
    print("X_test shape : ",X_test.shape)
    print("Y_train shape : ",Y_train.shape)
    print("Y_test shape : ",Y_test.shape)

    #####################################################################
    #
    #   Step 5 : Feature Scaling
    #
    #####################################################################
    print(border)
    print("Step 5 : Feature Scaling")
    print(border)
    
    scaler = StandardScaler()


    #Independent variable scaling.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)
        
    print("Feature scaling is done")

    #####################################################################
    #
    #   Step 6 : Explore the multiple values of K
    #            Hyperparemeter tunning(K)
    #
    #####################################################################
    print(border)
    print("Step 6 : Explore the multiple values of K")
    print(border)

    accuracy_scores = []
    K_values = range(1,21)
    for K in K_values:
        model = KNeighborsClassifier(n_neighbors=K)
        model.fit(X_train_scaled,Y_train)
        Y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(Y_test, Y_pred)
        accuracy_scores.append(accuracy)

        print(border)
        print("Accuracy report of all K values of 1 to 20")
        for value in accuracy_scores:
            print(value)

        print(border)

    #####################################################################
    #
    #   Step 7 : Plot graphn of K VS Accuracy
    #
    #####################################################################

    print(border)
    print("Step 7 : Plot graphn of K VS Accuracy")
    print(border)

    plt.figure(figsize=(8,5))
    plt.plot(K_values, accuracy_scores,marker = 'o')
    plt.title("K values VS accuracy")
    plt.xlabel("Value of K")
    plt.ylabel("Accuracy")
    plt.grid()
    plt.xticks(list(K_values))
    plt.show()

    #####################################################################
    #
    #   Step 8 : Find best value of K
    #
    #####################################################################

    print(border)
    print("Step 8 : Find best value of K")
    print(border)

    best_K = list(K_values)[accuracy_scores.index(max(accuracy_scores))]

    print("Best values of K is : ",best_K)


    #####################################################################
    #
    #   Step 9 : Build final model using best value of K
    #
    #####################################################################

    print(border)
    print("Step 9 : Build final model using best value of K")
    print(border)

    Final_model = KNeighborsClassifier(n_neighbors=best_K)

    Final_model.fit(X_train_scaled,Y_train)

    Y_pred = Final_model.predict(X_test_scaled)

    #####################################################################
    #
    #   Step 10 : Calculate final accuracy
    #
    #####################################################################

    print(border)
    print("Step 10 : Calculate final accuracy")
    print(border)

    accuracy = accuracy_score(Y_test,Y_pred)
    print("Accuracy od model is : ",accuracy*100)

    #####################################################################
    #
    #   Step 11 : Display confusion matrix
    #
    #####################################################################

    print(border)
    print("Step 11 : Display confusion matrix")
    print(border)

    cm = confusion_matrix(Y_test,Y_pred)

    print(cm)


    #####################################################################
    #
    #   Step 12 : Display classification report
    #
    #####################################################################

    print(border)
    print("Step 12 : Display classification report")
    print(border)

    print(classification_report(Y_test,Y_pred))

def main():
    border = "-"*40
    print(border)
    print("Wine Classifier Using KNN\n")
    print(border)

    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()