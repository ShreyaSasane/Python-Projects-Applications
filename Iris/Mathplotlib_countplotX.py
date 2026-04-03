import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():

    Data = pd.Series(["C", "C", "C++", "Java", "C++", "Python", "Javascript", "C++", "Golang", "C"])

    sns.countplot(x= Data)

    plt.show()

if __name__ == "__main__":
    main()

#categorical asel tr countplot
