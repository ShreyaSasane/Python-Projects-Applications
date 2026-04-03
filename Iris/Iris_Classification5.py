from sklearn.datasets import load_iris

def main():
    print("Iris classification case study")

    Dataset = load_iris()

    Boarder = "-"*50

    print(Boarder)

    for i in range(len(Dataset.target)):
        print("ID %d, Features %s, Label %s" %(i,Dataset.data[i],Dataset.target[i]))

    print(Boarder)
if __name__ == "__main__":
    main()





