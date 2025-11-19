import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

import os
output_dir = 'outputs'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Define column names based on UCI Drug Consumption dataset
feature_names = ['ID', 'Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                'Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore', 
                'Impulsive', 'SS']

drug_names = ['Alcohol', 'Amphet', 'Amyl', 'Benzos', 'Caff', 'Cannabis',
             'Choc', 'Coke', 'Crack', 'Ecstasy', 'Heroin', 'Ketamine',
             'Legalh', 'LSD', 'Meth', 'Mushrooms', 'Nicotine', 'Semer', 'VSA']

all_columns = feature_names + drug_names

# Read the data
print("="*80)
print("DRUG CONSUMPTION DATASET ANALYSIS")
print("="*80)

data = pd.read_csv('drug_consumption.data', header=None, names=all_columns)

print(f"\n1. DATASET OVERVIEW")
print(f"   Number of records: {len(data)}")
print(f"   Number of features: {len(feature_names) - 1}")  # Excluding ID
print(f"   Number of drugs: {len(drug_names)}")

# Basic statistics
print(f"\n2. FEATURE STATISTICS (Personality Traits & Demographics)")
print(data[feature_names[1:]].describe())

# Drug consumption class distribution
print(f"\n3. DRUG CONSUMPTION CLASS DEFINITIONS:")
print("   CL0: Never Used")
print("   CL1: Used over a Decade Ago")
print("   CL2: Used in Last Decade")
print("   CL3: Used in Last Year")
print("   CL4: Used in Last Month")
print("   CL5: Used in Last Week")
print("   CL6: Used in Last Day")

# Analyze drug usage patterns
print(f"\n4. DRUG USAGE STATISTICS:")
for drug in drug_names:
    usage_counts = data[drug].value_counts().sort_index()
    never_used = usage_counts.get('CL0', 0)
    ever_used = len(data) - never_used
    usage_rate = (ever_used / len(data)) * 100
    print(f"   {drug:12s}: {usage_rate:5.1f}% ever used | Distribution: {dict(usage_counts)}")

# Create visualizations
print("\n5. GENERATING VISUALIZATIONS...")

# Figure 1: Drug usage rates
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1a. Overall drug usage rates
usage_rates = []
for drug in drug_names:
    ever_used = len(data[data[drug] != 'CL0'])
    usage_rates.append((drug, (ever_used / len(data)) * 100))

usage_df = pd.DataFrame(usage_rates, columns=['Drug', 'Usage_Rate']).sort_values('Usage_Rate', ascending=True)

axes[0, 0].barh(usage_df['Drug'], usage_df['Usage_Rate'], color='steelblue')
axes[0, 0].set_xlabel('Usage Rate (%)', fontsize=12)
axes[0, 0].set_title('Drug Usage Rates (Ever Used)', fontsize=14, fontweight='bold')
axes[0, 0].grid(axis='x', alpha=0.3)

# 1b. Recent usage (last month)
recent_usage = []
for drug in drug_names:
    recent = len(data[data[drug].isin(['CL4', 'CL5', 'CL6'])])
    recent_usage.append((drug, (recent / len(data)) * 100))

recent_df = pd.DataFrame(recent_usage, columns=['Drug', 'Recent_Rate']).sort_values('Recent_Rate', ascending=True)

axes[0, 1].barh(recent_df['Drug'], recent_df['Recent_Rate'], color='coral')
axes[0, 1].set_xlabel('Recent Usage Rate (%)', fontsize=12)
axes[0, 1].set_title('Recent Drug Usage (Last Month or More)', fontsize=14, fontweight='bold')
axes[0, 1].grid(axis='x', alpha=0.3)

# 1c. Age distribution
age_counts = data['Age'].value_counts().sort_index()
axes[1, 0].bar(range(len(age_counts)), age_counts.values, color='mediumseagreen')
axes[1, 0].set_xlabel('Age Groups (encoded)', fontsize=12)
axes[1, 0].set_ylabel('Count', fontsize=12)
axes[1, 0].set_title('Age Distribution', fontsize=14, fontweight='bold')
axes[1, 0].grid(axis='y', alpha=0.3)

# 1d. Personality traits distribution
personality_traits = ['Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore']
trait_data = data[personality_traits].melt(var_name='Trait', value_name='Score')
axes[1, 1].violinplot([data[trait] for trait in personality_traits], 
                       positions=range(len(personality_traits)),
                       showmeans=True)
axes[1, 1].set_xticks(range(len(personality_traits)))
axes[1, 1].set_xticklabels(personality_traits, rotation=45)
axes[1, 1].set_ylabel('Score', fontsize=12)
axes[1, 1].set_title('Personality Trait Distributions', fontsize=14, fontweight='bold')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/drug_usage_overview.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: drug_usage_overview.png")

# Figure 2: Correlation heatmap for personality traits and demographics
fig, ax = plt.subplots(figsize=(10, 8))
numeric_features = ['Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                   'Nscore', 'Escore', 'Oscore', 'Ascore', 'Cscore', 
                   'Impulsive', 'SS']
corr_matrix = data[numeric_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(f'{output_dir}/feature_correlations.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: feature_correlations.png")

# Figure 3: Cannabis usage analysis (most common drug)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Cannabis usage by class
cannabis_dist = data['Cannabis'].value_counts().sort_index()
axes[0].bar(cannabis_dist.index, cannabis_dist.values, color='green', alpha=0.7)
axes[0].set_xlabel('Usage Class', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].set_title('Cannabis Usage Distribution', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# Comparison of top 5 drugs
top_drugs = ['Cannabis', 'Alcohol', 'Nicotine', 'Caff', 'Choc']
top_usage = []
for drug in top_drugs:
    for cls in ['CL0', 'CL1', 'CL2', 'CL3', 'CL4', 'CL5', 'CL6']:
        count = len(data[data[drug] == cls])
        top_usage.append({'Drug': drug, 'Class': cls, 'Count': count})

top_df = pd.DataFrame(top_usage)
pivot_df = top_df.pivot(index='Drug', columns='Class', values='Count')
pivot_df.plot(kind='bar', stacked=True, ax=axes[1], colormap='viridis')
axes[1].set_xlabel('Drug', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Usage Patterns: Top 5 Drugs', fontsize=14, fontweight='bold')
axes[1].legend(title='Usage Class', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/cannabis_analysis.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: cannabis_analysis.png")

# Summary statistics
print("\n6. KEY INSIGHTS:")
print(f"   • Most commonly used drugs: {', '.join(usage_df.tail(3)['Drug'].values[::-1])}")
print(f"   • Least commonly used drugs: {', '.join(usage_df.head(3)['Drug'].values)}")
recent_top = recent_df.tail(3)['Drug'].values[::-1]
print(f"   • Most recent usage (last month): {', '.join(recent_top)}")

# Calculate some interesting correlations
print("\n7. PERSONALITY TRAIT ANALYSIS:")
for trait in personality_traits:
    mean_val = data[trait].mean()
    std_val = data[trait].std()
    print(f"   {trait:8s}: Mean = {mean_val:6.3f}, Std = {std_val:6.3f}")

print("\n" + "="*80)
print("Analysis complete! Generated 3 visualization files.")
print("="*80)