
# IMPORT TOOLS
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# LOAD THE DATA
df = pd.read_csv("dataset/customer_churn.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# SEPARATE FEATURES AND TARGET
X = df.drop(columns=["customer_id", "churn"])
Y = df["churn"]

# LIST THE COLUMN TYPES
categorical_features = [
    "contract_type",
    "internet_service",
    "payment_method"
]

numerical_features = [
    "age",
    "tenure_months",
    "monthly_charges",
    "support_calls"
]

# PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_features),

        ("numerical",
         StandardScaler(),
         numerical_features)
    ]
)

# BUILD THE PIPELINE
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression())
    ]
)

# SPLIT DATASET
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

# TRAIN THE MODEL
model.fit(X_train, Y_train)

# PREDICTION
y_pred = model.predict(X_test)

# EVALUATE MODEL
accuracy = accuracy_score(Y_test, y_pred)

print("\nModel Training Completed")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(Y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(Y_test, y_pred))

# SAVE MODEL
os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/customer_churn_model.pkl"
)

print("\nModel Saved Successfully!")
