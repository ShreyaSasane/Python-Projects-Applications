import matplotlib.pyplot as plt
import seaborn as sns

def main():

    Data = [10,20,30,20,20,20,30,40]

    #contingous value
    sns.histplot(Data = [10,20,30,20,20,20,30,40])

    plt.show()

if __name__ == "__main__":
    main()