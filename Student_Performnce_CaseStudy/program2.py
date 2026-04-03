import pandas as pd

def main():
    Boarder = "="*50
    print(Boarder)
    df = pd.read_csv("student_performance_ml.csv")

    print("First 5 records from the dataset : ")
    print(df.head())

    print(Boarder)
    print("Last 5 records from the dataset : ")
    print(df.tail())

    print(Boarder)
    print("Shape of the dataset : ")
    print(df.shape)

    print(Boarder)
    print("columns names in the dataset : ")
    print(df.columns.to_list())

    print(Boarder)
    print("Data type of each column : ")
    print(df.dtypes)    

    print(Boarder)
    print("Total number of student in the dataset : ")
    print(len(df))
    print(Boarder)

    print("Total number of passed student : ",(df['FinalResult'] == 1).sum())

    print(Boarder)
    
    print("Total number of failed student : ",(df['FinalResult'] == 0).sum())


if __name__ == "__main__":
    main()