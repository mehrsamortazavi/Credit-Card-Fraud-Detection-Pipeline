
def data_prep():

    import pandas as pd
    from pathlib import Path
    #phase-1hgn     
    #data-prepration
    BASE_DIR=Path(__file__).resolve().parent.parent
    DATA_PATH=BASE_DIR/ "data"/ "credit.csv"
    df=pd.read_csv(DATA_PATH)
    X=df.drop(columns=["Class"])
    Y=df["Class"]

    #number-of-sampels-and- features
    print("number of sampels:", X.shape[0])
    print("number of featurs:", X.shape[1])

    #missing-values
    missing_values=df.isnull().sum().sum()
    print("number of misssing values:", missing_values)

    #distribution
    print("distibution",df["Class"].value_counts(normalize=True))
    print("distibution",df["Class"].value_counts())

    #split
    from sklearn.model_selection import train_test_split
    X_train, X_test, Y_train, Y_test= train_test_split(
        X,
        Y,
        random_state=42,
        test_size=0.2,
        stratify=Y
    )

    #scaling 
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled=scaler.fit_transform(X_train)
    X_test_scaled=scaler.transform(X_test)

    return(X_test_scaled, X_train_scaled, Y_test, Y_train, X_train, X_test, scaler)
