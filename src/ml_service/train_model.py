import pandas as pd 
import numpy as np 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder 
import joblib
import json
import os
from model_metrics import ModelMetrics

# Load dataset 
print("\n🏥 Loading dataset...")
df = pd.read_csv('Training.csv')

# Drop unnamed columns (from trailing commas) 
df = df.dropna(axis=1, how='all')
df = df[[col for col in df.columns if not col.startswith('Unnamed')]]

# Get symptom columns (all except prognosis which is the target)
y = df['prognosis']
symptom_columns = [col for col in df.columns if col != 'prognosis'] 
X = df[symptom_columns] 

# Encode disease labels 
label_encoder = LabelEncoder() 
y_encoded = label_encoder.fit_transform(y) 

# Split Data 
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print(f"\n📊 Dataset Information:")
print(f"   Total Samples: {len(X)}")
print(f"   Training Samples: {len(X_train)}")
print(f"   Test Samples: {len(X_test)}")
print(f"   Features (Symptoms): {len(symptom_columns)}")
print(f"   Classes (Diseases): {len(label_encoder.classes_)}")

# Test multiple max_depth configurations
print("\n" + "="*70)
print("  PHASE 1: Hyperparameter Optimization")
print("="*70)

max_depth_values = [5, 10, 15, 20, 25, 30, None]
optimization_results = ModelMetrics.test_max_depth_configurations(
    X_train, X_test, y_train, y_test,
    max_depth_values=max_depth_values,
    n_estimators=100,
    label_encoder=label_encoder
)

best_model = optimization_results['best_model']
best_metrics = optimization_results['best_metrics']
best_max_depth = optimization_results['best_max_depth']

# Print detailed metrics for best model
print("\n" + "="*70)
print("  PHASE 2: Best Model Evaluation")
print("="*70)

y_pred_best = best_model.predict(X_test)
y_pred_proba_best = best_model.predict_proba(X_test)

ModelMetrics.print_metrics(best_metrics, model_name="Random Forest", dataset_name="Test Set")

# Save model and metadata
print("\n" + "="*70)
print("  PHASE 3: Model Persistence")
print("="*70)

print("\n💾 Saving Model and Metadata...")
joblib.dump(best_model, 'disease_model.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

# Save symptom list 
with open('feature_mapping.json', 'w') as f: 
    json.dump(symptom_columns, f)

# Save model metadata
metadata = {
    'max_depth': best_max_depth,
    'n_estimators': 100,
    'test_size': 0.2,
    'random_state': 42,
    'best_f1_score': float(best_metrics['f1_weighted']),
    'accuracy': float(best_metrics['accuracy']),
    'n_diseases': len(label_encoder.classes_),
    'n_symptoms': len(symptom_columns),
    'diseases': list(label_encoder.classes_)
}

with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Model saved as: disease_model.pkl")
print("✅ Label encoder saved as: label_encoder.pkl")
print("✅ Feature mapping saved as: feature_mapping.json")
print("✅ Model metadata saved as: model_metadata.json")

# Final summary
print("\n" + "="*70)
print("  TRAINING SUMMARY")
print("="*70)
print(f"\n  🎯 Best Configuration:")
print(f"     • max_depth: {best_max_depth if best_max_depth is not None else 'Unlimited'}")
print(f"     • n_estimators: 100")
print(f"\n  📊 Performance Metrics:")
print(f"     • Accuracy: {best_metrics['accuracy']*100:.2f}%")
print(f"     • Weighted F1-Score: {best_metrics['f1_weighted']*100:.2f}%")
print(f"     • Weighted Precision: {best_metrics['precision_weighted']*100:.2f}%")
print(f"     • Weighted Recall: {best_metrics['recall_weighted']*100:.2f}%")
print(f"\n  🏥 Disease Classes: {len(label_encoder.classes_)}")
print(f"  🔬 Symptom Features: {len(symptom_columns)}")
print(f"\n✨ Model Training Complete!")
print("="*70 + "\n")