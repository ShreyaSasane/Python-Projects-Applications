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
    TotalCount = len(df)
    print("Total number of student in the dataset : ")
    print(TotalCount)
    print(Boarder)

    Passed = (df['FinalResult'] == 1).sum()
    Failed = (df['FinalResult'] == 0).sum()

    print("Total number of passed student : ")
    print(Passed)

    print(Boarder)
    
    print("Total number of failed student : ")
    print(Failed)

    print(Boarder)

    Study_Hours = df['StudyHours'].mean()
    print("Average of study hours : ",Study_Hours)

    print(Boarder)

    Attendance = df['Attendance'].mean()
    print("Average of Attendance : ",Attendance)

    print(Boarder)

    PreviousScore = df['PreviousScore'].max()
    print("Maximum Previous score : ",PreviousScore)

    print(Boarder)

    SleepHours = df['SleepHours'].min()
    print("Minimum SleepHours  : ",SleepHours)

    print(Boarder)

    count = df['FinalResult'].value_counts()

    print("Distribution of column final result : ")
    print(count)

    print(Boarder)

    PassStudentPercent = (Passed / TotalCount) * 100
    FailedStudentPercent = (Failed / TotalCount) * 100

    print("Percentage of Pass student : ")
    print(PassStudentPercent)

    print("Percentage of Pass student : ")
    print(FailedStudentPercent)

    print(Boarder)

if __name__ == "__main__":
    main()