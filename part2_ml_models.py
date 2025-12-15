import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# Load the preprocessed training and testing datasets
train_df = pd.read_csv("KDDTrain.csv")
test_df = pd.read_csv("KDDTest.csv")

# Separate target variable (binary: normal vs attack)
y_train = train_df["label"] 
y_test = test_df["label"]   

# Drop the label and the detailed attack_type column to get features only
X_train = train_df.drop(columns=["label", "attack_type"])
X_test = test_df.drop(columns=["label", "attack_type"])

# Initialize Decision Tree classifier
dt_model = DecisionTreeClassifier(random_state=42)

# Initialize Random Forest classifier with 100 trees
rf_model = RandomForestClassifier(
    n_estimators=100,   
    random_state=42     
)

# Train both models on the training data
dt_model.fit(X_train, y_train)   
rf_model.fit(X_train, y_train)   

print("\n=== Models Trained ===")
print("Decision Tree model trained.")
print("Random Forest model trained.")

# Generate predictions on the test set
dt_pred = dt_model.predict(X_test)  
rf_pred = rf_model.predict(X_test)  

# Utility function to print evaluation metrics for a model
def evaluate_model(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print("Accuracy :", accuracy_score(y_true, y_pred))    
    print("Precision:", precision_score(y_true, y_pred))    
    print("Recall   :", recall_score(y_true, y_pred))      
    print("F1-score :", f1_score(y_true, y_pred))           

# Evaluate both models
evaluate_model("Decision Tree", y_test, dt_pred)
evaluate_model("Random Forest", y_test, rf_pred)

# Save the best performing model (here we assume Random Forest is best)
joblib.dump(dt_model, "best_ids_model.pkl")
print("Best model saved as best_ids_model.pkl")