import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Column names
feature_names = ['ID', 'Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                'Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore', 
                'Impulsive', 'SS']

drug_names = ['Alcohol', 'Amphet', 'Amyl', 'Benzos', 'Caff', 'Cannabis',
             'Choc', 'Coke', 'Crack', 'Ecstasy', 'Heroin', 'Ketamine',
             'Legalh', 'LSD', 'Meth', 'Mushrooms', 'Nicotine', 'Semer', 'VSA']

all_columns = feature_names + drug_names

# Read data
data = pd.read_csv('drug_consumption.data', header=None, names=all_columns)

print("="*80)
print("CANNABIS USAGE PREDICTION MODEL")
print("="*80)

# Prepare data for Cannabis prediction
# Binary classification: User (CL1-CL6) vs Non-User (CL0)
data['Cannabis_Binary'] = (data['Cannabis'] != 'CL0').astype(int)

# Multi-class classification: Never/Past/Recent
def classify_usage(cls):
    if cls == 'CL0':
        return 0  # Never
    elif cls in ['CL1', 'CL2']:
        return 1  # Past (over a year ago)
    else:
        return 2  # Recent (within last year)

data['Cannabis_Category'] = data['Cannabis'].apply(classify_usage)

# Features (exclude ID)
X = data[feature_names[1:13]].values
y_binary = data['Cannabis_Binary'].values
y_multiclass = data['Cannabis_Category'].values

print(f"\n1. DATASET PREPARATION")
print(f"   Total samples: {len(X)}")
print(f"   Features: {len(feature_names[1:13])}")
print(f"   Binary classes: Never Used ({sum(y_binary==0)}), Ever Used ({sum(y_binary==1)})")
print(f"   Multi-class: Never ({sum(y_multiclass==0)}), Past ({sum(y_multiclass==1)}), Recent ({sum(y_multiclass==2)})")

# Split data
X_train, X_test, y_train_bin, y_test_bin = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

X_train_mc, X_test_mc, y_train_mc, y_test_mc = train_test_split(
    X, y_multiclass, test_size=0.2, random_state=42, stratify=y_multiclass
)

print(f"\n2. TRAIN-TEST SPLIT")
print(f"   Training set: {len(X_train)} samples")
print(f"   Test set: {len(X_test)} samples")

# ============================================================================
# BINARY CLASSIFICATION: User vs Non-User
# ============================================================================
print(f"\n3. BINARY CLASSIFICATION (User vs Non-User)")
print("   " + "-"*75)

# Train multiple models
models_binary = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

results_binary = {}

for model_name, model in models_binary.items():
    # Train
    model.fit(X_train, y_train_bin)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Metrics
    accuracy = accuracy_score(y_test_bin, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train_bin, cv=5)
    
    results_binary[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"\n   {model_name}:")
    print(f"      Test Accuracy:  {accuracy:.4f}")
    print(f"      CV Accuracy:    {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Best model for binary classification
best_binary_model = max(results_binary.items(), key=lambda x: x[1]['accuracy'])
print(f"\n   Best Model: {best_binary_model[0]} with accuracy {best_binary_model[1]['accuracy']:.4f}")

# ============================================================================
# MULTI-CLASS CLASSIFICATION: Never / Past / Recent
# ============================================================================
print(f"\n4. MULTI-CLASS CLASSIFICATION (Never/Past/Recent)")
print("   " + "-"*75)

models_multiclass = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, multi_class='multinomial')
}

results_multiclass = {}

for model_name, model in models_multiclass.items():
    # Train
    model.fit(X_train_mc, y_train_mc)
    
    # Predict
    y_pred = model.predict(X_test_mc)
    
    # Metrics
    accuracy = accuracy_score(y_test_mc, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_mc, y_train_mc, cv=5)
    
    results_multiclass[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred
    }
    
    print(f"\n   {model_name}:")
    print(f"      Test Accuracy:  {accuracy:.4f}")
    print(f"      CV Accuracy:    {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Best model for multiclass
best_mc_model = max(results_multiclass.items(), key=lambda x: x[1]['accuracy'])
print(f"\n   Best Model: {best_mc_model[0]} with accuracy {best_mc_model[1]['accuracy']:.4f}")

# ============================================================================
# FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print(f"\n5. FEATURE IMPORTANCE (Random Forest)")
print("   " + "-"*75)

rf_model = results_binary['Random Forest']['model']
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': feature_names[1:13],
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\n   Top Features for Cannabis Usage Prediction:")
for idx, row in feature_importance_df.iterrows():
    print(f"      {row['Feature']:12s}: {row['Importance']:.4f}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print(f"\n6. GENERATING VISUALIZATIONS...")

# Figure 1: Model comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1a. Binary classification accuracy comparison
binary_results_df = pd.DataFrame({
    'Model': list(results_binary.keys()),
    'Test Accuracy': [v['accuracy'] for v in results_binary.values()],
    'CV Mean': [v['cv_mean'] for v in results_binary.values()]
})

x = np.arange(len(binary_results_df))
width = 0.35
axes[0, 0].bar(x - width/2, binary_results_df['Test Accuracy'], width, label='Test Accuracy', color='steelblue')
axes[0, 0].bar(x + width/2, binary_results_df['CV Mean'], width, label='CV Mean', color='coral')
axes[0, 0].set_ylabel('Accuracy', fontsize=12)
axes[0, 0].set_title('Binary Classification Performance', fontsize=14, fontweight='bold')
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(binary_results_df['Model'], rotation=45, ha='right')
axes[0, 0].legend()
axes[0, 0].grid(axis='y', alpha=0.3)
axes[0, 0].set_ylim([0.5, 1.0])

# 1b. Confusion matrix for best binary model
cm_binary = confusion_matrix(y_test_bin, best_binary_model[1]['y_pred'])
sns.heatmap(cm_binary, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
            xticklabels=['Never', 'Ever'], yticklabels=['Never', 'Ever'])
axes[0, 1].set_ylabel('True Label', fontsize=12)
axes[0, 1].set_xlabel('Predicted Label', fontsize=12)
axes[0, 1].set_title(f'Confusion Matrix - {best_binary_model[0]}', fontsize=14, fontweight='bold')

# 1c. Feature importance
axes[1, 0].barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='mediumseagreen')
axes[1, 0].set_xlabel('Importance', fontsize=12)
axes[1, 0].set_title('Feature Importance for Cannabis Prediction', fontsize=14, fontweight='bold')
axes[1, 0].grid(axis='x', alpha=0.3)

# 1d. Multi-class confusion matrix
cm_mc = confusion_matrix(y_test_mc, best_mc_model[1]['y_pred'])
sns.heatmap(cm_mc, annot=True, fmt='d', cmap='Greens', ax=axes[1, 1],
            xticklabels=['Never', 'Past', 'Recent'], 
            yticklabels=['Never', 'Past', 'Recent'])
axes[1, 1].set_ylabel('True Label', fontsize=12)
axes[1, 1].set_xlabel('Predicted Label', fontsize=12)
axes[1, 1].set_title(f'Multi-class Confusion Matrix - {best_mc_model[0]}', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/prediction_models.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: prediction_models.png")

# Figure 2: Detailed classification report for best model
fig, ax = plt.subplots(figsize=(10, 6))
report_dict = classification_report(y_test_bin, best_binary_model[1]['y_pred'], 
                                   target_names=['Never Used', 'Ever Used'],
                                   output_dict=True)

metrics_df = pd.DataFrame(report_dict).T.iloc[:-3, :3]  # Exclude support and averages
sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0, vmax=1, 
            center=0.8, ax=ax, cbar_kws={'label': 'Score'})
ax.set_title(f'Detailed Classification Report - {best_binary_model[0]}', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_ylabel('Class', fontsize=12)
ax.set_xlabel('Metric', fontsize=12)

plt.tight_layout()
plt.savefig('outputs/classification_report.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: classification_report.png")

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print(f"\n7. SUMMARY")
print("   " + "="*75)
print(f"\n   Binary Classification (User vs Non-User):")
print(f"   • Best Model: {best_binary_model[0]}")
print(f"   • Test Accuracy: {best_binary_model[1]['accuracy']:.4f}")
print(f"   • Cross-validation: {best_binary_model[1]['cv_mean']:.4f} (+/- {best_binary_model[1]['cv_std']:.4f})")

print(f"\n   Multi-class Classification (Never/Past/Recent):")
print(f"   • Best Model: {best_mc_model[0]}")
print(f"   • Test Accuracy: {best_mc_model[1]['accuracy']:.4f}")
print(f"   • Cross-validation: {best_mc_model[1]['cv_mean']:.4f} (+/- {best_mc_model[1]['cv_std']:.4f})")

print(f"\n   Top 3 Predictive Features:")
for i, (idx, row) in enumerate(feature_importance_df.head(3).iterrows(), 1):
    print(f"   {i}. {row['Feature']}: {row['Importance']:.4f}")

print("\n" + "="*80)
print("Machine learning analysis complete! Generated 2 visualization files.")
print("="*80)