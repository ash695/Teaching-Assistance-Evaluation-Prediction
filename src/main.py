"""
TEACHING-ASSISTANT-EVALUATION - Machine Learning Project
Author: Ashish Abhishek
GitHub: https://github.com/ash695

This module contains the complete ML pipeline for the project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

cols = [
    'native_speaker',
    'instructor',
    'course',
    'semester',
    'class_size',
    'class_attribute'
]

df = pd.read_csv('tae.csv', header=None, names=cols)

df.head()

df.shape

df.info()

df.describe()

df.isnull().sum()

duplicates = df.duplicated().sum()

print("Duplicate Records:", duplicates)

df['class_attribute'].value_counts()

plt.figure(figsize=(6,4))

sns.countplot(
    x='class_attribute',
    data=df
)

plt.title('Teaching Assistant Performance Distribution')
plt.show()

numerical_cols = [
    'native_speaker',
    'instructor',
    'course',
    'semester',
    'class_size'
]

df[numerical_cols].hist(
    figsize=(12,8),
    bins=15
)

plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')
plt.show()

plt.figure(figsize=(12,6))

sns.boxplot(data=df[numerical_cols])

plt.title("Boxplots of Numerical Features")

plt.show()

X = df.drop('class_attribute', axis=1)

y = df['class_attribute']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(),
    "Naive Bayes": GaussianNB(),
    "KNN": KNeighborsClassifier()
}

results = []

predictions = {}

for name, model in models.items():

    if name in [
        "Logistic Regression",
        "SVM",
        "Naive Bayes",
        "KNN"
    ]:

        model.fit(X_train_scaled, y_train)

        pred = model.predict(X_test_scaled)

    else:

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

    predictions[name] = pred

    results.append([
        name,
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, average='weighted'),
        recall_score(y_test, pred, average='weighted'),
        f1_score(y_test, pred, average='weighted')
    ])

comparison_df = pd.DataFrame(
    results,
    columns=[
        'Model',
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score'
    ]
)

comparison_df = comparison_df.sort_values(
    by='Accuracy',
    ascending=False
)

comparison_df

comparison_plot = comparison_df.set_index('Model')

comparison_plot.plot(
    kind='bar',
    figsize=(12,6)
)

plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.xticks(rotation=45)
plt.legend(loc='lower right')
plt.show()

best_model = RandomForestClassifier(random_state=42)

best_model.fit(X_train, y_train)

rf_pred = best_model.predict(X_test)

print("Best Model : Random Forest")
print("Accuracy :", accuracy_score(y_test, rf_pred))
print("F1 Score :", f1_score(y_test, rf_pred, average='weighted'))

cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest Confusion Matrix")

plt.show()

print(classification_report(y_test, rf_pred))

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

feature_importance

plt.figure(figsize=(8,5))

sns.barplot(
    data=feature_importance,
    x='Importance',
    y='Feature'
)

plt.title('Feature Importance - Random Forest')

plt.show()