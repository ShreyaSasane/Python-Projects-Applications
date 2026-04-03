import pandas as pd

def main():
    Data = [11,21,51,101,111]

    print(Data)

    sobj = pd.Series(Data)      #to create the series we have to pass the list

    print(sobj)

if __name__ == "__main__":
    main()