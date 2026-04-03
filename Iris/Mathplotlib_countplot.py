import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():

    #categorical value
    Data = pd.Series(["A", "B", "A", "A", "B", "A", "C"])

    sns.countplot(x= Data)

    plt.show()

if __name__ == "__main__":
    main()

#categorical asel tr countplot
