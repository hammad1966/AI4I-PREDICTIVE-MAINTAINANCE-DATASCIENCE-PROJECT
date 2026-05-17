import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#PREPROCCESING

df = pd.read_csv('ai4i2020.csv')


print(df.isnull().sum())

df.drop(['UDI', 'Product ID'], axis=1, inplace=True)


df.drop_duplicates(inplace=True)


le = LabelEncoder()

df['Type'] = le.fit_transform(df['Type'])


numerical_cols = ['Air temperature [K]', 'Process temperature [K]',
                  'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

scaler = StandardScaler()

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

#EDA
print(df.head())


print(df.describe())

# Histograms
df.hist(figsize=(14,10), bins=25)
plt.tight_layout()
plt.show()

# Scatter plot
plt.figure(figsize=(8,6))
sns.scatterplot(x='Rotational speed [rpm]', y='Torque [Nm]', hue='Machine failure', data=df)
plt.title('Rotational Speed vs Torque')
plt.show()

# Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()


# Features Extraction
# TWF, HDF, PWF, OSF, and RNF are failure-type labels from the dataset.
# They should not be used as user input features because they leak the answer.
leakage_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
X = df.drop(['Machine failure'] + leakage_cols, axis=1)
y = df['Machine failure']

# Model Training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print('Accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

import pickle


pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(le, open('encoder.pkl', 'wb'))
