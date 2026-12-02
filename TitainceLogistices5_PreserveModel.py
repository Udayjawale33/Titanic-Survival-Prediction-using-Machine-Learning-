import pandas as pd 
import numpy as np
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score , confusion_matrix

# Step 1 :  Load the  Data

#----------------------------------------------------------------
#   Function Name : LoadData
#   Description : Load the data from csv
#   Input      : Name of csv files 
#   Output     : Data Frame 
#   Author  : Uday Balasaheb Jawale
#   Date :  16/08/2026
#-----------------------------------------------------------------

def LoadData(filename):
    df = pd.read_csv(filename)

    print("Dataset loades succesfully")
    print(df.head())

    return df

# Step 2 : Data Preprocessing

#----------------------------------------------------------------
#   Function Name : Preprocessdata
#   Description : it performs data analysis
#   Input      : data frame 
#   Output     : update data frames 
#   Author  : Uday Balasaheb Jawale
#   Date :  16/08/2026
#-----------------------------------------------------------------


def Preprocessdata(df):
    df = df.drop([
        "Passengerid",
        "zero",
        "name"
    ],
    errors = "ignore"
    )

    # handle missing values 

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # convert categorical
    df = pd.get_dummies(
        df,
        columns=["Embarked"],
        drop_first=True,
        dtype=int
    )

    print(df.head())
    print("data preprocessing completed")
    return df

#step 3 : Split Data

#----------------------------------------------------------------
#   Function Name : splitData
#   Description : It performs Splitting Activity
#   Input      : data frame 
#   Output     : 4 subset training and testing
#   Author  : Uday Balasaheb Jawale
#   Date :  16/08/2026
#-----------------------------------------------------------------

def splitdata(df):

    X = df.drop("Survived",axis = 1)
    Y = df["Survived"]

    X_train , X_test , Y_train ,Y_test =train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42
    )

    print("dataset  splitting completed  Succesfully....")

    return  X_train , X_test , Y_train ,Y_test


# Step  4 : Train the Model

#----------------------------------------------------------------
#   Function Name : Train the Model
#   Description : If performs model training
#   Input      : training  features and lables 
#   Output     : training model
#   Author  : Uday Balasaheb Jawale
#   Date :  16/08/2026
#-----------------------------------------------------------------

def Trainmodel(X_train,Y_train):
    model = LogisticRegression(max_iter=1000)

    model = model.fit(X_train,Y_train)

    print(" Model trained succesfully")

    return model


# Step 5 : Evaluate model

#-----------------------------------------------------
#   Function Name : EvaluateModel
#   Description :   It performs model testing
#   Input :         model, testing data (fetures ,labels)
#   Output :        none
#   Author :        Uday Balasaheb Jawale
#   Date :          16/08/2026
#-----------------------------------------------------

def EvaluateModel(model, X_test,Y_test):

    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test,Y_pred)

    print("Accurracy is :",accuracy)

    print(confusion_matrix(Y_test,Y_pred))

# Step 6 : Preserve  model

#-----------------------------------------------------
#   Function Name : PreserveModel
#   Description :   It performs model preservation into .pkl file
#   Input :         model
#   Output :        none
#   Author :        Uday Balasaheb Jawale
#   Date :          16/08/2026
#-----------------------------------------------------

def PreserveModel(model,filename):

    joblib.dump(model,filename)

    print(" Model preserved with name :",filename)

#----------------------------------------------------------------
#   Function Name : Main
#   Description : Entery point function
#   Input      : None
#   Output     : None
#   Author  : Uday Balasaheb Jawale
#   Date :  16/08/2026
#-----------------------------------------------------------------

def main():

    #step 1:
        df = LoadData("MarvellousTitanicDataset.csv")
    
        #step 2:
        df = Preprocessdata(df)
    
        #step  3:
        X_train , X_test , Y_train ,Y_test = splitdata(df)
    
        #step 4:
        model  = Trainmodel(X_train,Y_train)
    
        # step 5:
        EvaluateModel (model,X_test,Y_test)

        # step 6:
        PreserveModel(model,"MarvellousTitanic.pkl")
    
if __name__ == "__main__":
    main()