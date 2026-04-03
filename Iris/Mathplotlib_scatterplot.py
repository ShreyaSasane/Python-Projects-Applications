import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():

    #linear relationship - used for features(independent data)
    Data1 = pd.Series([1,2,3])

    Data2 = pd.Series([3,1,4])

    sns.scatterplot(x= Data1, y = Data2)

    plt.show()

if __name__ == "__main__":
    main()

#categorical asel tr countplot
