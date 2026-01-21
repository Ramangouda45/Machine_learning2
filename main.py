"""
E-commerce Delivery Analytics - Machine Learning Project
Predicting Delivery Delays and Refund Requests
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*60)
print("E-COMMERCE DELIVERY ANALYTICS - ML PROJECT")
print("="*60)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] Loading Data...")
df = pd.read_csv('archive/Ecommerce_Delivery_Analytics_New.csv')
print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ============================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n[2] Exploratory Data Analysis...")
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- First Few Rows ---")
print(df.head())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Value Counts for Key Columns ---")
print("\nPlatform Distribution:")
print(df['Platform'].value_counts())

print("\nDelivery Delay Distribution:")
print(df['Delivery Delay'].value_counts())

print("\nRefund Requested Distribution:")
print(df['Refund Requested'].value_counts())

print("\nService Rating Distribution:")
print(df['Service Rating'].value_counts())

# ============================================================
# 3. DATA VISUALIZATION
# ============================================================
print("\n[3] Creating Visualizations...")

# Create visualization directory
import os
if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# Plot 1: Delivery Delay by Platform
plt.figure(figsize=(10, 6))
delay_by_platform = df.groupby('Platform')['Delivery Delay'].value_counts(normalize=True).unstack()
delay_by_platform.plot(kind='bar', stacked=False)
plt.title('Delivery Delay Distribution by Platform')
plt.xlabel('Platform')
plt.ylabel('Proportion')
plt.legend(title='Delivery Delay')
plt.tight_layout()
plt.savefig('visualizations/delivery_delay_by_platform.png', dpi=300)
print("✓ Saved: delivery_delay_by_platform.png")

# Plot 2: Service Rating Distribution
plt.figure(figsize=(10, 6))
df['Service Rating'].value_counts().sort_index().plot(kind='bar', color='skyblue')
plt.title('Service Rating Distribution')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('visualizations/service_rating_distribution.png', dpi=300)
print("✓ Saved: service_rating_distribution.png")

# Plot 3: Delivery Time Distribution
plt.figure(figsize=(10, 6))
plt.hist(df['Delivery Time (Minutes)'], bins=50, color='green', alpha=0.7)
plt.title('Delivery Time Distribution')
plt.xlabel('Delivery Time (Minutes)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('visualizations/delivery_time_distribution.png', dpi=300)
print("✓ Saved: delivery_time_distribution.png")

# Plot 4: Correlation Heatmap
plt.figure(figsize=(10, 8))
# Create numerical dataframe for correlation
df_numeric = df.copy()
le = LabelEncoder()
for col in ['Platform', 'Product Category', 'Delivery Delay', 'Refund Requested']:
    df_numeric[col] = le.fit_transform(df[col])

correlation_cols = ['Delivery Time (Minutes)', 'Order Value (INR)', 'Service Rating', 
                    'Platform', 'Product Category', 'Delivery Delay', 'Refund Requested']
corr_matrix = df_numeric[correlation_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('visualizations/correlation_heatmap.png', dpi=300)
print("✓ Saved: correlation_heatmap.png")

# ============================================================
# 4. DATA PREPROCESSING
# ============================================================
print("\n[4] Data Preprocessing...")

# Create a copy for modeling
df_model = df.copy()

# Convert target variables to binary
df_model['Delivery Delay'] = df_model['Delivery Delay'].map({'Yes': 1, 'No': 0})
df_model['Refund Requested'] = df_model['Refund Requested'].map({'Yes': 1, 'No': 0})

# Encode categorical variables
label_encoders = {}
categorical_cols = ['Platform', 'Product Category']

for col in categorical_cols:
    le = LabelEncoder()
    df_model[col + '_Encoded'] = le.fit_transform(df_model[col])
    label_encoders[col] = le

# Select features for modeling
feature_cols = ['Platform_Encoded', 'Delivery Time (Minutes)', 
                'Product Category_Encoded', 'Order Value (INR)', 'Service Rating']

print(f"✓ Features selected: {feature_cols}")

# ============================================================
# 5. MODEL 1: PREDICT DELIVERY DELAY
# ============================================================
print("\n" + "="*60)
print("[5] MODEL 1: Predicting Delivery Delay (Yes/No)")
print("="*60)

X = df_model[feature_cols]
y_delay = df_model['Delivery Delay']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_delay, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Train multiple models
models_delay = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
}

results_delay = {}

for name, model in models_delay.items():
    print(f"\n--- Training {name} ---")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    results_delay[name] = {'accuracy': accuracy, 'auc': auc, 'model': model}
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Delay', 'Delay']))

# Best model for Delivery Delay
best_model_delay = max(results_delay.items(), key=lambda x: x[1]['accuracy'])
print(f"\n🏆 BEST MODEL: {best_model_delay[0]} (Accuracy: {best_model_delay[1]['accuracy']:.4f})")

# Feature Importance (Random Forest)
if 'Random Forest' in models_delay:
    rf_model = models_delay['Random Forest']
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n--- Feature Importance (Random Forest) ---")
    print(feature_importance)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['Feature'], feature_importance['Importance'])
    plt.xlabel('Importance')
    plt.title('Feature Importance for Delivery Delay Prediction')
    plt.tight_layout()
    plt.savefig('visualizations/feature_importance_delay.png', dpi=300)
    print("✓ Saved: feature_importance_delay.png")

# ============================================================
# 6. MODEL 2: PREDICT REFUND REQUEST
# ============================================================
print("\n" + "="*60)
print("[6] MODEL 2: Predicting Refund Request (Yes/No)")
print("="*60)

y_refund = df_model['Refund Requested']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_refund, test_size=0.2, random_state=42)

# Scale features
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Train multiple models
models_refund = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
}

results_refund = {}

for name, model in models_refund.items():
    print(f"\n--- Training {name} ---")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    results_refund[name] = {'accuracy': accuracy, 'auc': auc, 'model': model}
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Refund', 'Refund']))

# Best model for Refund Request
best_model_refund = max(results_refund.items(), key=lambda x: x[1]['accuracy'])
print(f"\n🏆 BEST MODEL: {best_model_refund[0]} (Accuracy: {best_model_refund[1]['accuracy']:.4f})")

# ============================================================
# 7. MODEL COMPARISON
# ============================================================
print("\n" + "="*60)
print("[7] MODEL COMPARISON SUMMARY")
print("="*60)

# Comparison for Delivery Delay
print("\n--- Delivery Delay Prediction ---")
comparison_df_delay = pd.DataFrame({
    'Model': list(results_delay.keys()),
    'Accuracy': [v['accuracy'] for v in results_delay.values()],
    'AUC Score': [v['auc'] for v in results_delay.values()]
})
print(comparison_df_delay.to_string(index=False))

# Comparison for Refund Request
print("\n--- Refund Request Prediction ---")
comparison_df_refund = pd.DataFrame({
    'Model': list(results_refund.keys()),
    'Accuracy': [v['accuracy'] for v in results_refund.values()],
    'AUC Score': [v['auc'] for v in results_refund.values()]
})
print(comparison_df_refund.to_string(index=False))

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Delivery Delay
comparison_df_delay.plot(x='Model', y=['Accuracy', 'AUC Score'], kind='bar', ax=axes[0])
axes[0].set_title('Delivery Delay Prediction - Model Comparison')
axes[0].set_ylabel('Score')
axes[0].set_ylim([0, 1])
axes[0].legend(['Accuracy', 'AUC Score'])
axes[0].tick_params(axis='x', rotation=45)

# Refund Request
comparison_df_refund.plot(x='Model', y=['Accuracy', 'AUC Score'], kind='bar', ax=axes[1])
axes[1].set_title('Refund Request Prediction - Model Comparison')
axes[1].set_ylabel('Score')
axes[1].set_ylim([0, 1])
axes[1].legend(['Accuracy', 'AUC Score'])
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('visualizations/model_comparison.png', dpi=300)
print("\n✓ Saved: model_comparison.png")

# ============================================================
# 8. SAVE RESULTS
# ============================================================
print("\n[8] Saving Results...")

# Save model comparison to CSV
comparison_df_delay.to_csv('results_delivery_delay.csv', index=False)
comparison_df_refund.to_csv('results_refund_request.csv', index=False)
print("✓ Saved: results_delivery_delay.csv")
print("✓ Saved: results_refund_request.csv")

# ============================================================
print("\n" + "="*60)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nGenerated Files:")
print("  📊 Visualizations: visualizations/ folder")
print("  📈 Results: results_delivery_delay.csv, results_refund_request.csv")
print("\nNext Steps:")
print("  1. Review visualizations for insights")
print("  2. Analyze model performance")
print("  3. Fine-tune best models")
print("  4. Deploy models for predictions")
print("="*60)
