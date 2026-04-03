import pandas as pd

def main():
    
    df = pd.read_csv("student_performance_ml.csv")

    print(df.head())
    print(df.tail())

    print(df.shape)

    print(df.columns.to_list())

    print(df.dtypes)    

if __name__ == "__main__":
    main()