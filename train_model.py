import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def train_profitleak_model(data_path="ProfitLeak_AI_Cleaned.csv"):
    print("Loading cleaned dataset...")
    df = pd.read_csv(data_path)
    
    # 1. Define Target and Features
    # Create binary target: 1 if Loss-making (Profit < 0), else 0
    df["Loss_Target"] = (df["Profit"] < 0).astype(int)
    y = df["Loss_Target"]
    
    # Drop prohibited/leakage columns and identifiers
    drop_cols = [
        "Profit", "Profit_Status", "Row.ID", "Order.ID", 
        "Product.ID", "Customer.ID", "Customer.Name", 
        "Product.Name", "Shipping_Days", "Ship.Date", 
        "Shipping.Cost", "Record_Count", "Loss_Target"
    ]
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # 2. Date Feature Engineering
    X["Order.Date"] = pd.to_datetime(X["Order.Date"])
    X["Order_Month"] = X["Order.Date"].dt.month
    X["Order_DayOfWeek"] = X["Order.Date"].dt.day_of_week
    X = X.drop(columns=["Order.Date"])
    
    # 3. Group-Based Train/Test Split (Preventing order leakage)
    groups = df["Order.ID"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # 4. Identify Feature Types
    numeric_features = ["Discount", "Quantity", "Sales", "weeknum", "Order_Month", "Order_DayOfWeek", "Year"]
    categorical_features = [col for col in X.columns if col not in numeric_features]
    
    # 5. Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [col for col in numeric_features if col in X.columns]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [col for col in categorical_features if col in X.columns])
        ]
    )
    
    # 6. Model Pipeline with Class Weighting for Imbalance
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    
    print("Training Logistic Regression model...")
    model.fit(X_train, y_train)
    
    # 7. Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    
    # 8. Save Model
    joblib.dump(model, "trained_model.pkl")
    print("Model successfully saved to trained_model.pkl")

if __name__ == "__main__":
    train_profitleak_model()