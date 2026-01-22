"""
================================================================================
E-commerce Delivery Analytics - Advanced Machine Learning Project
================================================================================
Predicting Delivery Delays and Refund Requests using State-of-the-Art ML

Author: [Your Name]
Institution: [Your College]
Guide: [HOD Name]
Date: January 2026

This project implements:
- Advanced Feature Engineering (Time-based, Text Sentiment, Customer Behavior)
- Multiple ML Algorithms (Logistic Regression, Decision Tree, Random Forest, 
  Gradient Boosting, XGBoost, LightGBM, CatBoost)
- Stratified K-Fold Cross-Validation
- Hyperparameter Optimization using Optuna
- Class Imbalance Handling using SMOTE
- Model Explainability using SHAP
- Comprehensive Evaluation Metrics
================================================================================
"""

# ============================================================
# IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    roc_auc_score, roc_curve, precision_recall_curve, 
    f1_score, precision_score, recall_score, average_precision_score
)

# Advanced ML Models
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Hyperparameter Optimization
import optuna
from optuna.samplers import TPESampler

# Handling Imbalanced Data
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Model Explainability
import shap

# Text Processing
from textblob import TextBlob

# Progress Bar
from tqdm import tqdm

# Statistical Tests
from scipy import stats

# Set style for visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Create output directories
os.makedirs('visualizations', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

print("=" * 80)
print(" " * 15 + "E-COMMERCE DELIVERY ANALYTICS - ADVANCED ML PROJECT")
print("=" * 80)
print(f"\nProject Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ============================================================
# 1. DATA LOADING
# ============================================================
print("\n" + "=" * 80)
print("[1] LOADING DATA")
print("=" * 80)

df = pd.read_csv('archive/Ecommerce_Delivery_Analytics_New.csv')
print(f"✓ Dataset loaded successfully!")
print(f"  • Total Records: {df.shape[0]:,}")
print(f"  • Total Features: {df.shape[1]}")
print(f"  • Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n" + "=" * 80)
print("[2] EXPLORATORY DATA ANALYSIS")
print("=" * 80)

print("\n--- Dataset Structure ---")
print(df.dtypes)

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values Analysis ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0] if missing.sum() > 0 else "No missing values found!")

print("\n--- Target Variable Distribution ---")
print("\nDelivery Delay:")
delay_dist = df['Delivery Delay'].value_counts()
print(f"  No:  {delay_dist.get('No', 0):,} ({delay_dist.get('No', 0)/len(df)*100:.1f}%)")
print(f"  Yes: {delay_dist.get('Yes', 0):,} ({delay_dist.get('Yes', 0)/len(df)*100:.1f}%)")

print("\nRefund Requested:")
refund_dist = df['Refund Requested'].value_counts()
print(f"  No:  {refund_dist.get('No', 0):,} ({refund_dist.get('No', 0)/len(df)*100:.1f}%)")
print(f"  Yes: {refund_dist.get('Yes', 0):,} ({refund_dist.get('Yes', 0)/len(df)*100:.1f}%)")

# ============================================================
# 3. ADVANCED FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 80)
print("[3] ADVANCED FEATURE ENGINEERING")
print("=" * 80)

df_featured = df.copy()

# 3.1 Text Sentiment Analysis from Customer Feedback
print("\n--- Extracting Sentiment from Customer Feedback ---")
def extract_sentiment(text):
    """Extract sentiment polarity and subjectivity from text"""
    if pd.isna(text):
        return 0, 0
    blob = TextBlob(str(text))
    return blob.sentiment.polarity, blob.sentiment.subjectivity

# Apply sentiment analysis
sentiments = df_featured['Customer Feedback'].apply(extract_sentiment)
df_featured['Feedback_Sentiment'] = sentiments.apply(lambda x: x[0])
df_featured['Feedback_Subjectivity'] = sentiments.apply(lambda x: x[1])
print("✓ Sentiment features extracted (Polarity & Subjectivity)")

# 3.2 Feedback Length Feature
df_featured['Feedback_Length'] = df_featured['Customer Feedback'].fillna('').apply(len)
print("✓ Feedback length feature created")

# 3.3 Delivery Time Categories
def categorize_delivery_time(minutes):
    """Categorize delivery time into bins"""
    if minutes <= 20:
        return 'Fast'
    elif minutes <= 40:
        return 'Normal'
    elif minutes <= 60:
        return 'Slow'
    else:
        return 'Very Slow'

df_featured['Delivery_Speed_Category'] = df_featured['Delivery Time (Minutes)'].apply(categorize_delivery_time)
print("✓ Delivery speed categories created")

# 3.4 Order Value Categories
def categorize_order_value(value):
    """Categorize order value into bins"""
    if value <= 200:
        return 'Low'
    elif value <= 500:
        return 'Medium'
    elif value <= 1000:
        return 'High'
    else:
        return 'Premium'

df_featured['Order_Value_Category'] = df_featured['Order Value (INR)'].apply(categorize_order_value)
print("✓ Order value categories created")

# 3.5 Service Rating Categories
df_featured['Rating_Category'] = pd.cut(
    df_featured['Service Rating'], 
    bins=[0, 2, 3, 5], 
    labels=['Poor', 'Average', 'Good']
)
print("✓ Service rating categories created")

# 3.6 Platform-Product Interaction
df_featured['Platform_Category'] = df_featured['Platform'] + '_' + df_featured['Product Category']
print("✓ Platform-Category interaction feature created")

# 3.7 Delivery Efficiency Score (Custom Metric)
# Normalized delivery time per order value
df_featured['Delivery_Efficiency'] = (
    df_featured['Delivery Time (Minutes)'] / 
    (df_featured['Order Value (INR)'] / df_featured['Order Value (INR)'].mean())
)
print("✓ Delivery efficiency score created")

# 3.8 Risk Score (Composite Feature)
# Higher risk = longer delivery + lower rating + higher value
df_featured['Risk_Score'] = (
    (df_featured['Delivery Time (Minutes)'] / df_featured['Delivery Time (Minutes)'].max()) * 0.4 +
    ((6 - df_featured['Service Rating']) / 5) * 0.4 +
    (df_featured['Order Value (INR)'] / df_featured['Order Value (INR)'].max()) * 0.2
)
print("✓ Risk score composite feature created")

print(f"\n✓ Total features after engineering: {df_featured.shape[1]}")

# ============================================================
# 4. DATA VISUALIZATION
# ============================================================
print("\n" + "=" * 80)
print("[4] DATA VISUALIZATION")
print("=" * 80)

# Figure 1: Target Distribution & Platform Analysis
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Delivery Delay Distribution
colors = ['#2ecc71', '#e74c3c']
delay_counts = df['Delivery Delay'].value_counts()
axes[0, 0].pie(delay_counts, labels=delay_counts.index, autopct='%1.1f%%', 
               colors=colors, explode=(0, 0.05), shadow=True, startangle=90)
axes[0, 0].set_title('Delivery Delay Distribution', fontweight='bold', fontsize=14)

# Plot 2: Refund Request Distribution
refund_counts = df['Refund Requested'].value_counts()
axes[0, 1].pie(refund_counts, labels=refund_counts.index, autopct='%1.1f%%',
               colors=colors, explode=(0, 0.05), shadow=True, startangle=90)
axes[0, 1].set_title('Refund Request Distribution', fontweight='bold', fontsize=14)

# Plot 3: Delay Rate by Platform
delay_by_platform = df.groupby('Platform')['Delivery Delay'].apply(lambda x: (x == 'Yes').mean() * 100)
bars = axes[1, 0].bar(delay_by_platform.index, delay_by_platform.values, 
                       color=['#3498db', '#9b59b6', '#e67e22'], edgecolor='black')
axes[1, 0].set_title('Delivery Delay Rate by Platform', fontweight='bold', fontsize=14)
axes[1, 0].set_ylabel('Delay Rate (%)')
axes[1, 0].set_ylim(0, 100)
for bar, val in zip(bars, delay_by_platform.values):
    axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{val:.1f}%', ha='center', fontweight='bold')

# Plot 4: Service Rating Distribution
rating_counts = df['Service Rating'].value_counts().sort_index()
colors_rating = plt.cm.RdYlGn(np.linspace(0.2, 0.8, 5))
axes[1, 1].bar(rating_counts.index, rating_counts.values, color=colors_rating, edgecolor='black')
axes[1, 1].set_title('Service Rating Distribution', fontweight='bold', fontsize=14)
axes[1, 1].set_xlabel('Rating')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_xticks([1, 2, 3, 4, 5])

plt.tight_layout()
plt.savefig('visualizations/01_target_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_target_distribution.png")

# Figure 2: Feature Distributions
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Delivery Time Distribution
axes[0, 0].hist(df['Delivery Time (Minutes)'], bins=50, color='steelblue', 
                alpha=0.7, edgecolor='black')
axes[0, 0].axvline(df['Delivery Time (Minutes)'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Mean: {df["Delivery Time (Minutes)"].mean():.1f}')
axes[0, 0].axvline(df['Delivery Time (Minutes)'].median(), color='orange', 
                   linestyle='--', linewidth=2, label=f'Median: {df["Delivery Time (Minutes)"].median():.1f}')
axes[0, 0].set_title('Delivery Time Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Delivery Time (Minutes)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()

# Plot 2: Order Value Distribution
axes[0, 1].hist(df['Order Value (INR)'], bins=50, color='coral', alpha=0.7, edgecolor='black')
axes[0, 1].axvline(df['Order Value (INR)'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Mean: ₹{df["Order Value (INR)"].mean():.0f}')
axes[0, 1].set_title('Order Value Distribution', fontweight='bold')
axes[0, 1].set_xlabel('Order Value (INR)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()

# Plot 3: Sentiment Distribution
axes[1, 0].hist(df_featured['Feedback_Sentiment'], bins=30, color='purple', alpha=0.7, edgecolor='black')
axes[1, 0].axvline(0, color='gray', linestyle='--', linewidth=1)
axes[1, 0].set_title('Customer Feedback Sentiment Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Sentiment Polarity (-1: Negative, +1: Positive)')
axes[1, 0].set_ylabel('Frequency')

# Plot 4: Risk Score Distribution
axes[1, 1].hist(df_featured['Risk_Score'], bins=30, color='crimson', alpha=0.7, edgecolor='black')
axes[1, 1].set_title('Risk Score Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Risk Score')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('visualizations/02_feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_feature_distributions.png")

# Figure 3: Correlation Heatmap
plt.figure(figsize=(14, 10))

# Prepare numerical data for correlation
df_corr = df_featured.copy()
le_temp = LabelEncoder()
for col in ['Platform', 'Product Category', 'Delivery Delay', 'Refund Requested', 
            'Delivery_Speed_Category', 'Order_Value_Category', 'Rating_Category', 'Platform_Category']:
    if col in df_corr.columns:
        df_corr[col] = le_temp.fit_transform(df_corr[col].astype(str))

correlation_cols = ['Delivery Time (Minutes)', 'Order Value (INR)', 'Service Rating',
                   'Feedback_Sentiment', 'Feedback_Length', 'Delivery_Efficiency', 
                   'Risk_Score', 'Delivery Delay', 'Refund Requested']
corr_matrix = df_corr[correlation_cols].corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0, 
            fmt='.2f', square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('visualizations/03_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_correlation_heatmap.png")

plt.close('all')

# ============================================================
# 5. DATA PREPROCESSING
# ============================================================
print("\n" + "=" * 80)
print("[5] DATA PREPROCESSING")
print("=" * 80)

df_model = df_featured.copy()

# Convert target variables to binary
df_model['Delivery_Delay_Binary'] = df_model['Delivery Delay'].map({'Yes': 1, 'No': 0})
df_model['Refund_Requested_Binary'] = df_model['Refund Requested'].map({'Yes': 1, 'No': 0})
print("✓ Target variables encoded")

# Encode categorical variables
label_encoders = {}
categorical_cols = ['Platform', 'Product Category', 'Delivery_Speed_Category', 
                   'Order_Value_Category', 'Rating_Category', 'Platform_Category']

for col in categorical_cols:
    le = LabelEncoder()
    df_model[col + '_Encoded'] = le.fit_transform(df_model[col].astype(str))
    label_encoders[col] = le
print(f"✓ Encoded {len(categorical_cols)} categorical variables")

# Select features for modeling
feature_cols = [
    'Platform_Encoded',
    'Delivery Time (Minutes)',
    'Product Category_Encoded',
    'Order Value (INR)',
    'Service Rating',
    'Feedback_Sentiment',
    'Feedback_Subjectivity',
    'Feedback_Length',
    'Delivery_Speed_Category_Encoded',
    'Order_Value_Category_Encoded',
    'Delivery_Efficiency',
    'Risk_Score'
]

print(f"\n✓ Selected {len(feature_cols)} features for modeling:")
for i, col in enumerate(feature_cols, 1):
    print(f"   {i}. {col}")

# ============================================================
# 6. MODEL TRAINING - DELIVERY DELAY PREDICTION
# ============================================================
print("\n" + "=" * 80)
print("[6] MODEL TRAINING - DELIVERY DELAY PREDICTION")
print("=" * 80)

X = df_model[feature_cols]
y_delay = df_model['Delivery_Delay_Binary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_delay, test_size=0.2, random_state=42, stratify=y_delay
)

print(f"\n✓ Data Split (Stratified):")
print(f"   Training set: {X_train.shape[0]:,} samples")
print(f"   Test set: {X_test.shape[0]:,} samples")

# Check class distribution
print(f"\n✓ Class Distribution in Training Set:")
train_dist = y_train.value_counts()
print(f"   Class 0 (No Delay): {train_dist[0]:,} ({train_dist[0]/len(y_train)*100:.1f}%)")
print(f"   Class 1 (Delay):    {train_dist[1]:,} ({train_dist[1]/len(y_train)*100:.1f}%)")

# Apply SMOTE for handling class imbalance
print("\n--- Applying SMOTE for Class Balancing ---")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"✓ After SMOTE:")
print(f"   Class 0: {sum(y_train_resampled == 0):,}")
print(f"   Class 1: {sum(y_train_resampled == 1):,}")

# Scale features
scaler = RobustScaler()  # More robust to outliers
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)
print("✓ Features scaled using RobustScaler")

# Define models
print("\n--- Training Multiple ML Models ---")
models_delay = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15, 
                                             class_weight='balanced', n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, 
                                                     max_depth=5, learning_rate=0.1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, max_depth=6, 
                             learning_rate=0.1, use_label_encoder=False, 
                             eval_metric='logloss', n_jobs=-1),
    'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, max_depth=10, 
                               learning_rate=0.1, class_weight='balanced', 
                               verbose=-1, n_jobs=-1),
    'CatBoost': CatBoostClassifier(iterations=100, random_state=42, max_depth=6, 
                                   learning_rate=0.1, verbose=0)
}

results_delay = {}
cv_results_delay = {}

# Stratified K-Fold Cross Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in tqdm(models_delay.items(), desc="Training Models"):
    # Train model
    model.fit(X_train_scaled, y_train_resampled)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train_scaled, y_train_resampled, 
                                cv=skf, scoring='roc_auc', n_jobs=-1)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results_delay[name] = {
        'model': model,
        'accuracy': accuracy,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    cv_results_delay[name] = cv_scores

print("\n✓ All models trained successfully!")

# Print results summary
print("\n" + "-" * 100)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'CV AUC':>15}")
print("-" * 100)
for name, metrics in results_delay.items():
    print(f"{name:<25} {metrics['accuracy']:>10.4f} {metrics['auc']:>10.4f} "
          f"{metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1']:>10.4f} "
          f"{metrics['cv_mean']:>7.4f}±{metrics['cv_std']:.4f}")
print("-" * 100)

# Best model
best_model_delay_name = max(results_delay.items(), key=lambda x: x[1]['f1'])[0]
best_metrics_delay = results_delay[best_model_delay_name]
print(f"\n🏆 BEST MODEL (by F1 Score): {best_model_delay_name}")
print(f"   Accuracy:  {best_metrics_delay['accuracy']:.4f}")
print(f"   AUC:       {best_metrics_delay['auc']:.4f}")
print(f"   Precision: {best_metrics_delay['precision']:.4f}")
print(f"   Recall:    {best_metrics_delay['recall']:.4f}")
print(f"   F1 Score:  {best_metrics_delay['f1']:.4f}")

# ============================================================
# 7. HYPERPARAMETER TUNING WITH OPTUNA
# ============================================================
print("\n" + "=" * 80)
print("[7] HYPERPARAMETER TUNING WITH OPTUNA")
print("=" * 80)

def objective_xgb(trial):
    """Optuna objective function for XGBoost"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'random_state': 42,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'n_jobs': -1
    }
    
    model = XGBClassifier(**params)
    scores = cross_val_score(model, X_train_scaled, y_train_resampled, 
                            cv=3, scoring='f1', n_jobs=-1)
    return scores.mean()

print("\n--- Optimizing XGBoost Hyperparameters ---")
print("(Running 50 trials - this may take a few minutes)")

optuna.logging.set_verbosity(optuna.logging.WARNING)
sampler = TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler)
study.optimize(objective_xgb, n_trials=50, show_progress_bar=True, n_jobs=-1)

print(f"\n✓ Best Trial F1 Score: {study.best_value:.4f}")
print("✓ Best Hyperparameters:")
for key, value in study.best_params.items():
    print(f"   {key}: {value}")

# Train optimized XGBoost
best_xgb = XGBClassifier(**study.best_params, random_state=42, 
                         use_label_encoder=False, eval_metric='logloss', n_jobs=-1)
best_xgb.fit(X_train_scaled, y_train_resampled)

y_pred_opt = best_xgb.predict(X_test_scaled)
y_proba_opt = best_xgb.predict_proba(X_test_scaled)[:, 1]

print(f"\n--- Optimized XGBoost Performance ---")
print(f"   Accuracy:  {accuracy_score(y_test, y_pred_opt):.4f}")
print(f"   AUC:       {roc_auc_score(y_test, y_proba_opt):.4f}")
print(f"   F1 Score:  {f1_score(y_test, y_pred_opt):.4f}")

# Add optimized model to results
results_delay['XGBoost (Optimized)'] = {
    'model': best_xgb,
    'accuracy': accuracy_score(y_test, y_pred_opt),
    'auc': roc_auc_score(y_test, y_proba_opt),
    'precision': precision_score(y_test, y_pred_opt),
    'recall': recall_score(y_test, y_pred_opt),
    'f1': f1_score(y_test, y_pred_opt),
    'predictions': y_pred_opt,
    'probabilities': y_proba_opt
}

# ============================================================
# 8. MODEL EVALUATION VISUALIZATIONS
# ============================================================
print("\n" + "=" * 80)
print("[8] MODEL EVALUATION VISUALIZATIONS")
print("=" * 80)

# Figure 4: ROC Curves
plt.figure(figsize=(12, 8))
for name, metrics in results_delay.items():
    fpr, tpr, _ = roc_curve(y_test, metrics['probabilities'])
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {metrics['auc']:.3f})")

plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Delivery Delay Prediction', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/04_roc_curves_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_roc_curves_delay.png")

# Figure 5: Precision-Recall Curves
plt.figure(figsize=(12, 8))
for name, metrics in results_delay.items():
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, metrics['probabilities'])
    ap = average_precision_score(y_test, metrics['probabilities'])
    plt.plot(recall_vals, precision_vals, linewidth=2, label=f"{name} (AP = {ap:.3f})")

plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - Delivery Delay Prediction', fontsize=14, fontweight='bold')
plt.legend(loc='lower left', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/05_precision_recall_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_precision_recall_delay.png")

# Figure 6: Model Comparison Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

model_names = list(results_delay.keys())
metrics_to_plot = ['accuracy', 'auc', 'precision', 'recall', 'f1']

# Left plot: All metrics
x = np.arange(len(model_names))
width = 0.15
colors_metrics = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

for i, metric in enumerate(metrics_to_plot):
    values = [results_delay[m][metric] for m in model_names]
    axes[0].bar(x + i*width, values, width, label=metric.capitalize(), color=colors_metrics[i])

axes[0].set_xlabel('Model', fontsize=12)
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
axes[0].set_xticks(x + width * 2)
axes[0].set_xticklabels(model_names, rotation=45, ha='right')
axes[0].legend(loc='lower right')
axes[0].set_ylim(0, 1)
axes[0].grid(axis='y', alpha=0.3)

# Right plot: F1 Score ranking
f1_scores = [(name, metrics['f1']) for name, metrics in results_delay.items()]
f1_scores.sort(key=lambda x: x[1], reverse=True)
names_sorted = [x[0] for x in f1_scores]
scores_sorted = [x[1] for x in f1_scores]

colors_bars = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(names_sorted)))
bars = axes[1].barh(names_sorted, scores_sorted, color=colors_bars, edgecolor='black')
axes[1].set_xlabel('F1 Score', fontsize=12)
axes[1].set_title('Model Ranking by F1 Score', fontsize=14, fontweight='bold')
axes[1].set_xlim(0, 1)
for bar, score in zip(bars, scores_sorted):
    axes[1].text(score + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{score:.4f}', va='center', fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/06_model_comparison_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_model_comparison_delay.png")

# Figure 7: Confusion Matrix for Best Model
best_model_for_cm = max(results_delay.items(), key=lambda x: x[1]['f1'])
cm = confusion_matrix(y_test, best_model_for_cm[1]['predictions'])

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Delay', 'Delay'], 
            yticklabels=['No Delay', 'Delay'],
            annot_kws={'size': 14})
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.title(f'Confusion Matrix - {best_model_for_cm[0]}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/07_confusion_matrix_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 07_confusion_matrix_delay.png")

plt.close('all')

# ============================================================
# 9. SHAP ANALYSIS FOR MODEL EXPLAINABILITY
# ============================================================
print("\n" + "=" * 80)
print("[9] SHAP ANALYSIS - MODEL EXPLAINABILITY")
print("=" * 80)

print("\n--- Computing SHAP Values for XGBoost (Optimized) ---")
print("(This may take a moment...)")

# Use a sample for SHAP analysis to speed up
sample_size = min(1000, len(X_test_scaled))
X_sample = X_test_scaled[:sample_size]

explainer = shap.TreeExplainer(best_xgb)
shap_values = explainer.shap_values(X_sample)

# Figure 8: SHAP Summary Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, show=False)
plt.title('SHAP Feature Importance - Delivery Delay Prediction', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/08_shap_summary_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 08_shap_summary_delay.png")

# Figure 9: SHAP Bar Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, 
                  plot_type="bar", show=False)
plt.title('SHAP Feature Importance (Bar) - Delivery Delay', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/09_shap_bar_delay.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 09_shap_bar_delay.png")

plt.close('all')

# ============================================================
# 10. MODEL TRAINING - REFUND REQUEST PREDICTION
# ============================================================
print("\n" + "=" * 80)
print("[10] MODEL TRAINING - REFUND REQUEST PREDICTION")
print("=" * 80)

y_refund = df_model['Refund_Requested_Binary']

# Split data
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_refund, test_size=0.2, random_state=42, stratify=y_refund
)

# Apply SMOTE
X_train_r_resampled, y_train_r_resampled = smote.fit_resample(X_train_r, y_train_r)
print(f"✓ SMOTE applied for Refund prediction")

# Scale features
X_train_r_scaled = scaler.fit_transform(X_train_r_resampled)
X_test_r_scaled = scaler.transform(X_test_r)

# Train models
print("\n--- Training Models for Refund Prediction ---")
models_refund = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, 
                             eval_metric='logloss', n_jobs=-1),
    'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, class_weight='balanced', 
                               verbose=-1, n_jobs=-1),
    'CatBoost': CatBoostClassifier(iterations=100, random_state=42, verbose=0)
}

results_refund = {}

for name, model in tqdm(models_refund.items(), desc="Training Refund Models"):
    model.fit(X_train_r_scaled, y_train_r_resampled)
    y_pred = model.predict(X_test_r_scaled)
    y_proba = model.predict_proba(X_test_r_scaled)[:, 1]
    
    results_refund[name] = {
        'model': model,
        'accuracy': accuracy_score(y_test_r, y_pred),
        'auc': roc_auc_score(y_test_r, y_proba),
        'precision': precision_score(y_test_r, y_pred),
        'recall': recall_score(y_test_r, y_pred),
        'f1': f1_score(y_test_r, y_pred),
        'predictions': y_pred,
        'probabilities': y_proba
    }

print("\n--- Refund Prediction Results ---")
print("-" * 90)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 90)
for name, metrics in results_refund.items():
    print(f"{name:<25} {metrics['accuracy']:>10.4f} {metrics['auc']:>10.4f} "
          f"{metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1']:>10.4f}")
print("-" * 90)

best_refund_model = max(results_refund.items(), key=lambda x: x[1]['f1'])[0]
print(f"\n🏆 BEST MODEL (Refund): {best_refund_model} - F1: {results_refund[best_refund_model]['f1']:.4f}")

# ============================================================
# 11. ENSEMBLE MODEL - STACKING CLASSIFIER
# ============================================================
print("\n" + "=" * 80)
print("[11] ENSEMBLE MODEL - STACKING CLASSIFIER")
print("=" * 80)

# Define base estimators
base_estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ('xgb', XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, 
                          eval_metric='logloss', n_jobs=-1)),
    ('lgbm', LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1))
]

# Meta-learner
meta_learner = LogisticRegression(random_state=42, max_iter=1000)

# Stacking Classifier
stacking_clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_learner,
    cv=5,
    n_jobs=-1
)

print("\n--- Training Stacking Ensemble ---")
stacking_clf.fit(X_train_scaled, y_train_resampled)

y_pred_stack = stacking_clf.predict(X_test_scaled)
y_proba_stack = stacking_clf.predict_proba(X_test_scaled)[:, 1]

print(f"\n✓ Stacking Ensemble Performance (Delivery Delay):")
print(f"   Accuracy:  {accuracy_score(y_test, y_pred_stack):.4f}")
print(f"   AUC:       {roc_auc_score(y_test, y_proba_stack):.4f}")
print(f"   F1 Score:  {f1_score(y_test, y_pred_stack):.4f}")

# Add to results
results_delay['Stacking Ensemble'] = {
    'model': stacking_clf,
    'accuracy': accuracy_score(y_test, y_pred_stack),
    'auc': roc_auc_score(y_test, y_proba_stack),
    'precision': precision_score(y_test, y_pred_stack),
    'recall': recall_score(y_test, y_pred_stack),
    'f1': f1_score(y_test, y_pred_stack),
    'predictions': y_pred_stack,
    'probabilities': y_proba_stack
}

# ============================================================
# 12. SAVE RESULTS
# ============================================================
print("\n" + "=" * 80)
print("[12] SAVING RESULTS")
print("=" * 80)

# Save Delivery Delay Results
delay_results_df = pd.DataFrame({
    'Model': list(results_delay.keys()),
    'Accuracy': [v['accuracy'] for v in results_delay.values()],
    'AUC': [v['auc'] for v in results_delay.values()],
    'Precision': [v['precision'] for v in results_delay.values()],
    'Recall': [v['recall'] for v in results_delay.values()],
    'F1_Score': [v['f1'] for v in results_delay.values()]
}).sort_values('F1_Score', ascending=False)

delay_results_df.to_csv('results/delivery_delay_results.csv', index=False)
print("✓ Saved: results/delivery_delay_results.csv")

# Save Refund Results
refund_results_df = pd.DataFrame({
    'Model': list(results_refund.keys()),
    'Accuracy': [v['accuracy'] for v in results_refund.values()],
    'AUC': [v['auc'] for v in results_refund.values()],
    'Precision': [v['precision'] for v in results_refund.values()],
    'Recall': [v['recall'] for v in results_refund.values()],
    'F1_Score': [v['f1'] for v in results_refund.values()]
}).sort_values('F1_Score', ascending=False)

refund_results_df.to_csv('results/refund_request_results.csv', index=False)
print("✓ Saved: results/refund_request_results.csv")

# Save Feature Importance
feature_importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': best_xgb.feature_importances_
}).sort_values('Importance', ascending=False)

feature_importance_df.to_csv('results/feature_importance.csv', index=False)
print("✓ Saved: results/feature_importance.csv")

# ============================================================
# 13. FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print(" " * 25 + "PROJECT SUMMARY")
print("=" * 80)

print("\n📊 DELIVERY DELAY PREDICTION")
print("-" * 60)
print(delay_results_df.to_string(index=False))

print("\n💰 REFUND REQUEST PREDICTION")
print("-" * 60)
print(refund_results_df.to_string(index=False))

print("\n🔍 TOP 5 IMPORTANT FEATURES")
print("-" * 60)
print(feature_importance_df.head().to_string(index=False))

print("\n📁 OUTPUT FILES GENERATED")
print("-" * 60)
print("   Visualizations:")
print("   ├── 01_target_distribution.png")
print("   ├── 02_feature_distributions.png")
print("   ├── 03_correlation_heatmap.png")
print("   ├── 04_roc_curves_delay.png")
print("   ├── 05_precision_recall_delay.png")
print("   ├── 06_model_comparison_delay.png")
print("   ├── 07_confusion_matrix_delay.png")
print("   ├── 08_shap_summary_delay.png")
print("   └── 09_shap_bar_delay.png")
print("\n   Results:")
print("   ├── delivery_delay_results.csv")
print("   ├── refund_request_results.csv")
print("   └── feature_importance.csv")

print("\n" + "=" * 80)
print(" " * 20 + "✅ PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
