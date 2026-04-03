
from sklearn.datasets import load_iris

def main():
    print("Iris classification case study")

    Dataset = load_iris()

    #metadata of dataset    
    print("Independent variables are : ")
    print(Dataset.feature_names)
    print("Lenght of independent variables is : ",len(Dataset.feature_names))


    print("Dependent variables are : ")
    print(Dataset.target_names)
    print("Lenght of dependent variables is : ",len(Dataset.target_names))
    

if __name__ == "__main__":
    main()





