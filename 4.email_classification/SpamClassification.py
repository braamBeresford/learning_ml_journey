#!/usr/bin/env python
# coding: utf-8

# In[14]:


# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import  classification_report, accuracy_score
from ydata_profiling import ProfileReport


# In[7]:
e

train_csv = 'data/train.csv'
train_labels_csv = 'data/train_labels.csv'
test_csv = 'data/test.csv'
train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)
# train_profile = ProfileReport(train_df, title="Training Data")
# train_profile.to_file("train_report.html")
# test_profile = ProfileReport(test_df, title="Testing Data")

# # Compare the two datasets
# comparison = train_profile.compare(test_profile)
# comparison.to_file("comparison_report.html")
# print("Comparison report generated: comparison_report.html")


# In[ ]:


# Define feature columns
numerical_features = ['annual_income', 'debt_to_income_ratio', 'credit_score', 'loan_amount', 'interest_rate', 'grade', 'subgrade', 'loan_to_income', 'debt_burden', 'credit_x_dti', 'income_per_credit']
categorical_features = ['gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose', ]
boolean_features = []

def feature_engineering(df):
    """Apply feature engineering to the dataframe."""
    df = df.copy()

    # grade_subgrade to ints 
    # df['grade'] = df['grade_subgrade'].str[0]
    # df['subgrade'] = pd.to_numeric(df['grade_subgrade'].str[1], errors='coerce')
    # df.drop(columns='grade_subgrade')
    # df['grade'] = df['grade'].apply(
    #     lambda x: ord(x) - ord('A') + 1
    # )
    # for feature in categotrain_df = pd.read_csv(train_csv)rical_features:
    #     df[feature] = df[feature].astype('category')

    #  # Affordability ratio

    # df['loan_to_income'] = df['loan_amount'] / df['annual_income']

    # # Monthly debt burden estimate
    # df['debt_burden'] = (df['loan_amount'] * df['interest_rate'] / 100) / df['annual_income']

    # # Credit risk score interaction
    # df['credit_x_dti'] = df['credit_score'] * (1 - df['debt_to_income_ratio'])

    # # Income perfeature_engineering credit point
    # df['income_per_credit'] = df['annual_income'] / df['credit_score']

    return df



# Numerical pipeline
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
      ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Boolean pipeline
bool_pipeline = Pipeline(train_df = pd.read_csv(train_csv)[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('to_int', FunctionTransformer(lambda x: x.astype(int))),
])

# Combined preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_features),
        ('cat', cat_pipeline, categorical_features),
        ('bool', bool_pipeline, boolean_features)
    ],
    remainder='drop'
)


# In[ ]:





# In[10]:


# Load and prepare dataTrue
train_df = pd.read_csv(train_csv)
train_labels_df = pd.read_csv(train_labels_csv)
test_df = pd.read_csv(test_csv)

# Apply feature engineering 
train_df = feature_engineering(train_df)
test_df = feature_engineering(test_df)
train_labels_df.info()

# # Split into train/validation
# X = train_df.drop(columns=['loan_paid_back', 'grade_subgrade', 'id'])
X = train_df
y = train_labels_df.astype(int)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)



print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")


# In[11]:


# XGBoost Model
model = XGBClassifier(
    n_estimators=500,
    max_depth=4,              # Reduced from 6
    learning_rate=0.05,       # Reduced from 0.1
    subsample=0.7,            # Reduced from 0.8
    colsample_bytree=0.7,     # Reduced from 0.8
    min_child_weight=5,       # Add regularization
    reg_alpha=0.1,            # L1 regularization
    reg_lambda=1.0,           # L 2 regularization
    random_state=42,
    eval_metric='logloss',
    enable_categorical=True,
    early_stopping_rounds=20,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1])  
)


# In[ ]:


# Cross-validation score
# cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
# print(f"Cross-validation scores: {cv_scores}")
# print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f}")


# In[12]:


from lightgbm import LGBMClassifier
import lightgbm
lgb_model = LGBMClassifier(
      n_estimators=500,
      max_depth=5,
      learning_rate=0.05,
      num_leaves=31,
      subsample=0.7,
      colsample_bytree=0.7,
      class_weight='balanced',
      random_state=42,
  )
lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
            callbacks=[lightgbm.early_stopping(20)])


# In[15]:


# Train the model with early stopping
# model.fit(
#     X_train, y_train,
#     eval_set=[(X_val, y_val)],
#     verbose=10
# )
model = lgb_model
# Evaluate on validation set
y_val_pred = model.predict(X_val)
val_accuracy = accuracy_score(y_val, y_val_pred)
print(f"\nValidation Accuracy: {val_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_val_pred, target_names=['Not Transported', 'Transported']))


# In[ ]:


# Plot feature importance
feature_names = numerical_features + categorical_features + boolean_features

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': model.feature_importances_
  }).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 8))
plt.barh(importance_df['feature'], importance_df['importance'])
plt.xlabel('Feature Importance')
# plt.title('XGBoost Feature Importance')
# plt.tight_layout()
# plt.savefig('feature_importance.png')
# plt.show()


# In[17]:


# Prepare test data
# test_passenger_ids = test_df['id'].values
# X_test = test_df.drop(columns=[])
# X_test_processed = preprocessor.transform(test_df)
X_test_processed = test_df


# In[ ]:


# Make predictions
predictions = model.predict(X_test_processed)
results = [int(p) for p in predictions]
print(f"Predictions made for {len(results)} passengers")


# In[20]:


# Create submission file
file_path = 'output/preds.csv'

submission = pd.DataFrame({
    # "id": test_passenger_ids,
    "loan_paid_back": results 
})

submission.to_csv(file_path, index=False)
print(f"Submission file saved to {file_path}!")
print(submission.head())

