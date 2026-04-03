import pandas as pd
import matplotlib.pyplot as plt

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

    plt.hist(df['StudyHours'],bins=10,density=True, color= 'yellow', label= 'StudyHours', )
    plt.grid(True)
    plt.xlabel("StudyHours")
    plt.ylabel("Frequency")
    plt.show()

    Pass_Score = []
    Pass_Hours = []

    Failed_Score = []
    Failed_Hours = []

    for i in range(len(df)):
        if df['PreviousScore'][i] > 55:
            Pass_Hours.append(df['StudyHours'][i])
            Pass_Score.append(df['PreviousScore'][i])
        else:
            Failed_Hours.append(df['StudyHours'][i])
            Failed_Score.append(df['PreviousScore'][i])

    plt.scatter(Pass_Hours, Pass_Score, color='green', label='Pass')
    plt.scatter(Failed_Hours, Failed_Score, color='red', label='Fail')

    plt.grid(True)
    plt.xlabel("Study Hours")
    plt.ylabel("Previous Score")
    plt.title("Study Hours vs Previous Score")

    plt.legend()
    plt.show()

    plt.boxplot(df['Attendance'], patch_artist=True,
            boxprops=dict(facecolor='lightblue'))

    plt.title("Box Plot of Attendance")
    plt.ylabel("Attendance")

    plt.grid(True)
    plt.show()

    pass_df = df[df['FinalResult'] == 1]
    fail_df = df[df['FinalResult'] == 0]

    plt.scatter(pass_df['AssignmentsCompleted'], pass_df['FinalResult'], color='green', label='Pass')
    plt.scatter(fail_df['AssignmentsCompleted'], fail_df['FinalResult'], color='red', label='Fail')

    plt.xlabel("Assignment Completed")
    plt.ylabel("Final Result")
    plt.title("Assignment Completed vs Final Result")

    plt.legend()
    plt.grid(True)
    plt.show()

    pass_df = df[df['FinalResult'] == 1]
    fail_df = df[df['FinalResult'] == 0]

    plt.scatter(pass_df['SleepHours'], pass_df['FinalResult'], color='green', label='Pass')
    plt.scatter(fail_df['SleepHours'], fail_df['FinalResult'], color='red', label='Fail')

    plt.xlabel("Sleep Hours")
    plt.ylabel("Final Result")
    plt.title("Sleep Hours vs Final Result")

    plt.legend()
    plt.grid(True)
    plt.show()
if __name__ == "__main__":
    main()