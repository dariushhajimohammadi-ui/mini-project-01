# mini priject Credit Card Fraud
# 1. introductin 
``` 
Problem Description: Designing a system capable of distinguishing fraudulent transactions from legitimate ones.
80/20 dataset split between training and testing
Models used in this project:
1.LogisticRegression
2.KNeighborsClassifier
    -k = 1
    -k = 5
    -k = 20
3.DecisionTreeClassifier
    -m = 2
    -m = 5
    -m = 10
    -m = Nona
```

# 2. Data Analysis
Data in ‍‍‍‍
```
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud‍ 
``` 

This dataset has no missing values.

Before data cleaning

```
Number of rows(samples) = 284807
Number of columns(features) = 30
Number of columns(target) = 1
Target Amount:
    1.A zero rate indicates a healthy state(Class = 0): 284315(99.83%)
    2.A rating of one indicates fraud(Class = 1) =492(0.17%)
```
‍‍‍‍‍‍‍‍
This dataset contains 1,081 duplicate records.

After  data cleaning

```
Number of rows(samples) = 283726
Number of columns(features) = 30
```
|features|range|
|:-----|:-----|
|time|0-173|
|v1-v28|-114-121|
|aount|0-25700|


# 3.Initial Hypothesis

Explain your expected model behavior.
```
The model should have a low FN (false negative) rate—which implies high recall—but this must be balanced with the F1 score and precision.
```

# 4.Model Comparison
Information for the other models is in the JSON file.
* best model
    ``` 
    name model = model is KNeighborsClassifier 
    n_neighbors = 5
    Threshold = 0.5  
    ```
* cross_validation results

|Model|Accuracy|Mean Precision|Mean Recall|Mean F1|
|:------|:------|:------|:------|:------|
|Logistic Regression|0.999|0.867|0.607|0.713|
|KNeighborsClassifier|0.999|0.923|0.755|0.830|
|DecisionTreeClassifier|0.999|0.896|0.768|0.826|

# 5. Scaling Experiment

* Explain the effect of scaling.
    ```
    Scaling is very important for models that operate based on distance, such as KNN and LR.
    ```

|Model|Scaling|Preprecision|Recall|F1|
|:------|:-----|:------|:------|:------|
|Knn|without scaling|1.000|0.021|0.041|
|Knn|with scaling|0.956|0.684|0.798|

# 6.Hyperparameter Experiment
This has been done for both the decision tree and KNN; we are showing only KNN here, but the others are included in the JSON files.

Using hyperparameters, we can determine when a model has underfitted, when it has overfitted, and when it has achieved an appropriate fit.

|N_neighbors|Precision|Recall|F1|
|:------|:------|:------|:------|
|1|0.829|0.716|0.768|
|5|0.956|0.684|0.798|
|20|0.915|0.684|0.783|

# 7.Classification Threshold
|Threshold|Precision|Recall|F1|
|:------|:------|:------|:------|
|0.3|0.911|0.758|0.828|
|0.5|0.956|0.684|0.798|
|0.7|0.984|0.632|0.769|

# 8.Final Model Selection
Explain why your final model was selected?
*   Because it performed better than the other models   within the range that mattered to us.


In my opinion, the KNN model with n=5 and a threshold of 0.3 is the best; however, since the project specifications provided different values, a threshold of 0.5 was chosen to ensure alignment with those requirements.

# 9.Running Instructions
```
To use the modules, create a base and place them onto it: first `data_prep`, then `train`, and finally `predict`. First, download the dataset, then follow the instructions provided in the "test" file.
```


# 18.Reflection Questions
### Question 1 
Why is Accuracy a misleading metric for this dataset? because it has imbalance in classes.

-----
## Question 2
What is the trade-off between detecting more fraudulent transactions and generating more false alarms? the first is less costly than the second one. so we try to get as less recall as we can. 

----
## Question 3
If you had one additional week, what would you improve in your fraud detection system?
* I would make my code cleaner and faster.


------------
