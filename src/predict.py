from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import numpy as np 


def fit(model,X_train_scaled,y_train):
    model_fit= model.fit(X_train_scaled, y_train)
    return model_fit


def prediction(model_fit,X_test_scaled):
    y_pred = model_fit.predict(X_test_scaled)
    return y_pred


def evaluate_model(model_name,y_pred,y_test):
    accuracy= round(accuracy_score(y_test, y_pred), 3)
    precision = round(precision_score(y_test, y_pred), 3)
    recall = round(recall_score(y_test, y_pred), 3)
    f1 = round(f1_score(y_test, y_pred), 3)
    print(model_name)
    print(f'accuracy: {accuracy}')
    print(f'percision: {precision}')
    print(f'recall: {recall}')
    print(f'f1: {f1}')
    return accuracy, precision, recall, f1


def c_m(model_name,y_pred, y_test):
    cm = confusion_matrix(y_test, y_pred)
    print(model_name)
    print(f'confusion matrix \n{cm}')
    return cm

def cm_state(model_name,c_m):
    # c_mرو باید از تابع خودش بگیریم و بفرستیم 
    tn, fp, fn, tp = c_m.ravel()
    print(f"{model_name} - True Negatives: {tn}, False Positives: {fp}, False Negatives: {fn}, True Positives: {tp}")


def pcv_results(model,X,y):
    # x,yاین همونایی است که ویژگی و هدف رو جدا کردیم 

    if model == LogisticRegression:
        pipeline1 = Pipeline([
            ('scaler', StandardScaler()),
            ('model_c', model(max_iter=1000, random_state=42))
        ])
    elif model == KNeighborsClassifier:
        pipeline1 = Pipeline([
            ('scaler', StandardScaler()),
            ('model_c', model(n_neighbors=5, algorithm='auto'))
        ])
    elif model == DecisionTreeClassifier:
        pipeline1 = Pipeline([
            ('scaler', StandardScaler()),
            ('model_c', model(max_depth=5, random_state=42))
        ])
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline1,
        X,
        y,
        cv=cv,
        scoring={
            'accuracy_score': 'accuracy',
            'precision_score': 'precision',
            'recall_score': 'recall',
            'f1_score': 'f1'
        }
    )


    
    print(model.__name__)
    print(f"cross_validation results: {cv_results.values()}")
    print(f"Mean accuracy: {cv_results['test_accuracy_score'].mean():.3f}")
    print(f"Mean precision: {cv_results['test_precision_score'].mean():.3f}")
    print(f"Mean recall: {cv_results['test_recall_score'].mean():.3f}")
    print(f"Mean F1-score: {cv_results['test_f1_score'].mean():.3f}")


def threshhold(model_name,model,X_test_scaled,y_test):

    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    print(f'model is {model_name}')
    for thresh in [0.3, 0.5, 0.7]:
        y_pred = (y_proba >= thresh).astype(int)
        print('Threshold Precision Recall F1')
        print(f'   {thresh:.3f}   {precision_score(y_test, y_pred):.3f}   {recall_score(y_test, y_pred):.3f}   {f1_score(y_test, y_pred):.3f}')
        c_m(model_name,y_pred,y_test)
    

