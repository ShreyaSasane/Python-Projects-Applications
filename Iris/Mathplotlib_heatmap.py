import matplotlib.pyplot as plt     #graphical representation
import seaborn as sns
import pandas as pd

def main():

    #used for corelation matrix

    dobj = pd.DataFrame(
        {
            "A" :   [1,2,3],
            "B" :   [4,5,6],
            "C" :   [7,8,9]
        }
    )
   
    print(dobj)

    #used for feature correlation
    sns.heatmap(dobj.corr(), annot=True)

    plt.show()

if __name__ == "__main__":
    main()


