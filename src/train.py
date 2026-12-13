from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import json, sys, joblib
import os 

def train(model,X_train,y_train):
    model.fit(X_train,y_train)
    return model

def save_model(name_model,model,scaler):
    joblib.dump(model, f'models/{name_model}.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print('saved')


def load_artifacts(name_model):
    model = joblib.load(f'models/{name_model}.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

