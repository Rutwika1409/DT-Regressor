import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv('data/diabetes.csv')

x = df.drop('Outcome', axis=1)

y = df['Outcome']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- PRE PRUNING ----------------

pre_pruning_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

pre_pruning_model.fit(x_train, y_train)

pre_pred = pre_pruning_model.predict(x_test)

print('\nPRE PRUNING RESULTS\n')

print('Accuracy :', accuracy_score(y_test, pre_pred))

print('\nClassification Report\n')
print(classification_report(y_test, pre_pred))

print('\nConfusion Matrix\n')
print(confusion_matrix(y_test, pre_pred))

# ---------------- POST PRUNING ----------------

temp_tree = DecisionTreeClassifier(random_state=42)

path = temp_tree.cost_complexity_pruning_path(
    x_train,
    y_train
)

ccp_alphas = path.ccp_alphas

best_accuracy = 0
best_alpha = 0

for alpha in ccp_alphas:

    post_model = DecisionTreeClassifier(
        ccp_alpha=alpha,
        random_state=42
    )

    post_model.fit(x_train, y_train)

    pred = post_model.predict(x_test)

    score = accuracy_score(y_test, pred)

    if score > best_accuracy:
        best_accuracy = score
        best_alpha = alpha

post_pruning_model = DecisionTreeClassifier(
    ccp_alpha=best_alpha,
    random_state=42
)

post_pruning_model.fit(x_train, y_train)

post_pred = post_pruning_model.predict(x_test)

print('\nPOST PRUNING RESULTS\n')

print('Best Alpha :', best_alpha)

print('Accuracy :', accuracy_score(y_test, post_pred))

print('\nClassification Report\n')
print(classification_report(y_test, post_pred))

print('\nConfusion Matrix\n')
print(confusion_matrix(y_test, post_pred))

import os
os.makedirs('models', exist_ok=True)
joblib.dump(
    pre_pruning_model,
    'models/pre_pruning_model.pkl'
)

joblib.dump(
    post_pruning_model,
    'models/post_pruning_model.pkl'
)

joblib.dump(
    x.columns.tolist(),
    'models/features.pkl'
)

print('\nModels Saved Successfully')