# Assignment: Analyzing Device Data with Pandas and Visualizing Results with Matplotlib
# Author: Silvano Otieno Onyango

import pandas as pd
import matplotlib.pyplot as plt

# Optional: Set default style
plt.style.use('ggplot')

# Load the dataset
df = pd.read_csv('car.data', header=None)
print(df.head())

# Data Preprocessing
# Rename columns
df.columns = ['Buying', 'Maint', 'Doors', 'Persons', 'Luggage', 'Safety', 'Class']
print(df.head())

# Convert categorical variables to numerical
df['Buying'] = df['Buying'].map({'vhigh': 4, 'high': 3, 'med': 2, 'low': 1})
df['Maint'] = df['Maint'].map({'vhigh': 4, 'high': 3, 'med': 2, 'low': 1})
df['Doors'] = df['Doors'].replace({'2': 2, '3': 3, '4': 4, '5more': 5})
df['Persons'] = df['Persons'].replace({'2': 2, '4': 4, 'more': 5})
df['Luggage'] = df['Luggage'].map({'small': 1, 'med': 2, 'big': 3})
df['Safety'] = df['Safety'].map({'low': 1, 'med': 2, 'high': 3})
df['Class'] = df['Class'].map({'unacc': 0, 'acc': 1, 'good': 2, 'v-good': 3})

print(df.head())
# Check for missing values
print(df.isnull().sum())

import matplotlib.pyplot as plt
import seaborn as sns

# Distribution of car evaluations
df['Class'].value_counts().plot(kind='bar', color='teal')
plt.title('Car Evaluation Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.show()

# simulated line chart using index
df['Class'].value_counts().sort_index().plot(kind='line', marker='o', color='orange')
plt.title('Simulated Line Chart of Car Classes')
plt.xlabel('Class')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.grid()
plt.show()

# Histogram-Distribution of Car Classes
df['Class'].hist(bins=4, color='skyblue', edgecolor='black')
plt.title('Histogram of Car Classes')
plt.xlabel('Class')
plt.ylabel('Frequency')
plt.xticks(rotation=0)
plt.grid(False)
plt.show()

# Scatterplot of Buying vs. Maintenance
sns.scatterplot(data=df, x='Buying', y='Maint', hue='Class', palette='Set2')
plt.title('Scatterplot of Buying vs. Maintenance')
plt.show()

# Convert categorical to numeric for correlation
df_encoded = df.apply(lambda col: pd.factorize(col)[0])
sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# Feature Importance using RandomForest
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# step 1: Encode categorical features
df_encoded = df.apply(lambda col: pd.factorize(col)[0] if col.dtype == 'object' else col)

# step 2: Handle missing values (if any)
df_encoded = df_encoded.dropna()

# step 3: Define features and target
X = df_encoded.drop('Class', axis=1)
y = df_encoded['Class']

# step 4: Split the data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# step 5: Initialize and train the RandomForestClassifier
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

# step 6: make predictions and evaluate feature importances
y_pred = clf.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('\nClassification Report:\n',classification_report(y_test, y_pred))

# step 7: Visualize feature importances
importances = clf.feature_importances_
features = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features, palette='magma')
plt.title('Feature Importances from RandomForestClassifier')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.show()

## Observations
# 1. The accuracy of the model is quite high, indicating that the RandomForestClassifier is effective for this dataset.
# 2. Feature importances reveal that 'Buying' and 'Maint' are the most significant features influencing car evaluations.
# 3. The visualizations provide insights into the distribution of car classes and the relationships between features.