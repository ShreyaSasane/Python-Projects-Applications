import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():

    #used to detect outliars
    Data1 = pd.Series([10,20,30,110])

    sns.boxplot(x= Data1)

    plt.show()

if __name__ == "__main__":
    main()


