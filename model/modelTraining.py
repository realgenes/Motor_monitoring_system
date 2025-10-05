import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" MULTI-CLASS MOTOR FAULT DETECTION SYSTEM")
print("="*70)

# Load the dataset
df = pd.read_csv('Enhanced_Motor_Dataset.csv')

print("\n1. DATASET OVERVIEW")
print("-"*70)
print(f"Total samples: {len(df)}")
print(f"Features: {df.columns.tolist()[:-1]}")
print(f"Target: {df.columns[-1]}")

print("\nFault Type Distribution:")
print(df['Fault_Type'].value_counts())

print("\nDataset Statistics:")
print(df.describe())

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# Prepare features and target
X = df.iloc[:, :-1].values  # Current, Voltage, Temperature, Speed
y = df.iloc[:, -1].values   # Fault_Type

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"\nFault Type Encoding:")
for i, fault_type in enumerate(label_encoder.classes_):
    print(f"  {i}: {fault_type}")

# Split dataset with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, 
    test_size=0.25, 
    random_state=42, 
    stratify=y_encoded
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n2. MODEL TRAINING")
print("-"*70)

# Train Random Forest Classifier
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)
print("✓ Random Forest trained successfully")

# Train Gradient Boosting Classifier
print("\nTraining Gradient Boosting Classifier...")
gb_model = GradientBoostingClassifier(
    n_estimators=150,
    max_depth=10,
    learning_rate=0.1,
    random_state=42
)

gb_model.fit(X_train_scaled, y_train)
print("✓ Gradient Boosting trained successfully")

# Make predictions
y_pred_rf = rf_model.predict(X_test_scaled)
y_pred_gb = gb_model.predict(X_test_scaled)

print("\n3. MODEL EVALUATION")
print("-"*70)

# Random Forest Evaluation
print("\n--- RANDOM FOREST CLASSIFIER ---")
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy: {accuracy_rf*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, 
                          target_names=label_encoder.classes_,
                          digits=3))

# Gradient Boosting Evaluation
print("\n--- GRADIENT BOOSTING CLASSIFIER ---")
accuracy_gb = accuracy_score(y_test, y_pred_gb)
print(f"Accuracy: {accuracy_gb*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_gb, 
                          target_names=label_encoder.classes_,
                          digits=3))

# Cross-validation
print("\n4. CROSS-VALIDATION")
print("-"*70)
cv_scores_rf = cross_val_score(rf_model, X_train_scaled, y_train, cv=5)
cv_scores_gb = cross_val_score(gb_model, X_train_scaled, y_train, cv=5)

print(f"\nRandom Forest CV Scores: {cv_scores_rf}")
print(f"Mean CV Score: {cv_scores_rf.mean()*100:.2f}% (+/- {cv_scores_rf.std()*100:.2f}%)")

print(f"\nGradient Boosting CV Scores: {cv_scores_gb}")
print(f"Mean CV Score: {cv_scores_gb.mean()*100:.2f}% (+/- {cv_scores_gb.std()*100:.2f}%)")

# Select best model
best_model = rf_model if accuracy_rf > accuracy_gb else gb_model
best_model_name = "Random Forest" if accuracy_rf > accuracy_gb else "Gradient Boosting"
y_pred_best = y_pred_rf if accuracy_rf > accuracy_gb else y_pred_gb

print(f"\n✓ Best Model: {best_model_name}")

# Feature importance
print("\n5. FEATURE IMPORTANCE")
print("-"*70)
feature_names = ['Current', 'Voltage', 'Temperature', 'Speed']
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance)

# Visualizations
print("\n6. GENERATING VISUALIZATIONS")
print("-"*70)

# Confusion Matrix
plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            cbar_kws={'label': 'Count'})
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=16, fontweight='bold')
plt.ylabel('Actual Fault Type', fontsize=12)
plt.xlabel('Predicted Fault Type', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_multiclass.png', dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved as 'confusion_matrix_multiclass.png'")

# Feature Importance
plt.figure(figsize=(10, 6))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
bars = plt.barh(feature_importance['Feature'], feature_importance['Importance'], color=colors)
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.title('Feature Importance for Fault Detection', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3, linestyle='--')

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', 
             ha='left', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('feature_importance_multiclass.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance saved as 'feature_importance_multiclass.png'")

# Class Distribution
plt.figure(figsize=(12, 6))
fault_counts = df['Fault_Type'].value_counts()
colors_palette = sns.color_palette("husl", len(fault_counts))
bars = plt.bar(fault_counts.index, fault_counts.values, color=colors_palette, edgecolor='black', linewidth=1.5)
plt.xlabel('Fault Type', fontsize=12, fontweight='bold')
plt.ylabel('Number of Samples', fontsize=12, fontweight='bold')
plt.title('Distribution of Fault Types in Dataset', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('fault_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Fault distribution saved as 'fault_distribution.png'")

# Save models
print("\n7. SAVING MODELS")
print("-"*70)
joblib.dump(best_model, 'multiclass_motor_fault_model.pkl')
joblib.dump(scaler, 'multiclass_scaler.pkl')
joblib.dump(label_encoder, 'multiclass_label_encoder.pkl')

print("✓ Model saved as 'multiclass_motor_fault_model.pkl'")
print("✓ Scaler saved as 'multiclass_scaler.pkl'")
print("✓ Label encoder saved as 'multiclass_label_encoder.pkl'")

# Save model metadata
metadata = {
    'model_type': best_model_name,
    'accuracy': float(accuracy_rf if best_model_name == "Random Forest" else accuracy_gb),
    'features': feature_names,
    'fault_types': label_encoder.classes_.tolist(),
    'training_samples': len(X_train),
    'testing_samples': len(X_test)
}

import json
with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)
print("✓ Metadata saved as 'model_metadata.json'")

print("\n" + "="*70)
print(" MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)