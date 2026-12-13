import pandas as pd 
from sklearn.model_selection import train_test_split 
import kagglehub
import os
import shutil
from sklearn.preprocessing import StandardScaler



PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CSV_PATH = os.path.join(DATA_DIR, "creditcard.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")




def loader():
    # dataset_path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    # src = os.path.join(dataset_path, "creditcard.csv")

    # shutil.copy(src, CSV_PATH)
    # print(f"Saved to {CSV_PATH}")
    # creating df
    df =  pd.read_csv(CSV_PATH) 
    return df


def statistics(df):
    print(f"Number of Samples: {len(df)}")
    print(f"Number of features: {df.shape[1]-1}") 

def analyze_dataset(df):
    print(f'shape: {df.shape}')
    print(df.head())
    print(df.info())
    print(f'describe: {df.describe()}')

def f_value(df):
    print(df['Class'].value_counts())
    print(f"Fraud percentage: {df['Class'].mean() * 100:.3f}%")


def missing_value(df):
    print(df.isnull().sum())
    print("\nTotal missing:", df.isnull().sum().sum())


def handle_Duplicate(df):
    duplicates = df.duplicated().sum()
    print(f"Duplicate rows: {duplicates}")
    print(f"Percentage: {duplicates / len(df) * 100:.2f}%")

    print(df[df.duplicated(keep=False)]['Class'].value_counts())

    df = df.drop_duplicates().reset_index(drop=True)
    print(f"New shape: {df.shape}")
    return df

def s_f_l(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    print(f"X shape: {X.shape}") 
    print(f"y shape: {y.shape}")
    return X,y

def train_test_s(X,y):
    X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size =0.2,
    stratify=y,
    random_state=42)
    print(f"Train size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Test size:  {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    print(f"Train fraud ratio: {y_train.mean()*100:.3f}%")
    print(f"Test fraud ratio:  {y_test.mean()*100:.3f}%")
    return  X_train, X_test, y_train, y_test


def scaler_f_l(X_train,X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)        

    print(f"Train mean: {X_train_scaled.mean():.6f}") 
    print(f"Train std:  {X_train_scaled.std():.6f}")
    return X_train_scaled , X_test_scaled

