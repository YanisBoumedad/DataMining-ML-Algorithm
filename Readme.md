# Drug Consumption Dataset - Analysis Index

## Quick Start Guide

This folder contains a complete analysis of the drug consumption dataset including exploratory data analysis, visualizations, and machine learning predictions.

---

## 📊 Main Report

**[drug_consumption_analysis_report.md](computer:///mnt/user-data/outputs/drug_consumption_analysis_report.md)**
- Comprehensive written report with all findings
- Statistical summaries and interpretations
- Model performance metrics
- Conclusions and recommendations

---

## 📈 Visualizations

### 1. Overall Drug Usage Analysis
**[drug_usage_overview.png](computer:///mnt/user-data/outputs/drug_usage_overview.png)**
- Drug usage rates (ever used vs. never used)
- Recent usage patterns (last month)
- Age distribution of participants
- Personality trait distributions (violin plots)

### 2. Feature Correlations
**[feature_correlations.png](computer:///mnt/user-data/outputs/feature_correlations.png)**
- Correlation heatmap of all demographic and personality features
- Shows relationships between traits
- Useful for understanding feature independence

### 3. Cannabis-Specific Analysis
**[cannabis_analysis.png](computer:///mnt/user-data/outputs/cannabis_analysis.png)**
- Cannabis usage distribution by class (CL0-CL6)
- Comparison with top 5 most-used drugs
- Stacked bar charts showing usage patterns

### 4. Prediction Model Performance
**[prediction_models.png](computer:///mnt/user-data/outputs/prediction_models.png)**
- Binary classification model comparison (4 algorithms)
- Confusion matrices for best models
- Feature importance rankings
- Multi-class prediction confusion matrix

### 5. Detailed Classification Metrics
**[classification_report.png](computer:///mnt/user-data/outputs/classification_report.png)**
- Precision, recall, and F1-scores
- Heatmap visualization of model performance
- Class-wise performance breakdown

---

## 🔑 Key Findings Summary

### Drug Usage Statistics
- **Most Used**: Caffeine (98.6%), Chocolate (98.3%), Alcohol (98.2%)
- **Most Common Illicit**: Cannabis (78.1% ever used)
- **Least Used**: Semeron (0.4%), Crack (13.7%), Heroin (14.9%)

### Machine Learning Results
- **Binary Classification Accuracy**: 82.76% (Random Forest)
- **Multi-class Classification Accuracy**: 70.82% (Logistic Regression)
- **Top Predictive Feature**: Openness to Experience (14.96% importance)

### Personality Insights
1. **Openness** is the strongest predictor of cannabis use
2. **Sensation Seeking** shows strong association with drug experimentation
3. **Conscientiousness** (low) correlates with higher usage rates
4. Personality traits outperform demographics in predictions

---

## 📁 Dataset Information

**Source File**: `drug_consumption.data`

**Dataset Structure**:
- 1,885 individuals
- 12 demographic/personality features
- 19 drug substances tracked
- 7 usage frequency classes (CL0-CL6)

**Features**:
- Demographics: Age, Gender, Education, Country, Ethnicity
- Big Five Personality: Neuroticism, Extraversion, Openness, Agreeableness, Conscientiousness
- Behavior: Impulsiveness, Sensation Seeking

**Drugs Analyzed**:
Alcohol, Amphetamines, Amyl Nitrite, Benzodiazepines, Caffeine, Cannabis, Chocolate, Cocaine, Crack, Ecstasy, Heroin, Ketamine, Legal Highs, LSD, Methamphetamine, Mushrooms, Nicotine, Semeron, VSA

---

## 🎯 Use Cases

### For Researchers
- Use visualizations to understand drug usage patterns
- Reference the correlation matrix for feature relationships
- Cite machine learning results for prediction benchmarks

### For Healthcare Professionals
- Identify high-risk personality profiles
- Use feature importance for screening priorities
- Apply model insights to prevention strategies

### For Students
- Example of complete data science workflow
- Learn classification techniques on real data
- Study feature engineering and model comparison

### For Policy Makers
- Understand prevalence rates across substances
- Identify demographic patterns in usage
- Use predictions for resource allocation

---

## 💻 Technical Details

**Analysis Tools**:
- Python 3.x
- pandas, numpy (data processing)
- scikit-learn (machine learning)
- matplotlib, seaborn (visualization)

**Machine Learning Models**:
- Random Forest Classifier
- Gradient Boosting Classifier
- Logistic Regression
- Support Vector Machine

**Validation Method**:
- 80/20 train-test split
- 5-fold cross-validation
- Stratified sampling

---

## 📚 How to Read the Results

1. **Start with the main report** (`drug_consumption_analysis_report.md`) for context
2. **Review usage overview** (`drug_usage_overview.png`) to understand the data
3. **Check feature correlations** to see relationships between variables
4. **Examine cannabis analysis** for detailed look at the most common illicit drug
5. **Study model performance** to understand prediction capabilities
6. **Review classification metrics** for detailed performance breakdown

---

## 🎓 Key Takeaways

1. **Legal substances are nearly universal** - but patterns vary significantly for illicit drugs

2. **Personality matters more than demographics** - Openness and Sensation Seeking are stronger predictors than age or gender

3. **Machine learning is effective** - 83% accuracy shows promise for risk assessment tools

4. **Cannabis dominates illicit usage** - Nearly 4 in 5 participants have used it

5. **Prevention should be personalized** - High-risk profiles can be identified through personality assessment

---

## 📞 Questions?

For questions about:
- **Dataset**: Refer to UCI Machine Learning Repository
- **Methodology**: See main report section 6
- **Results interpretation**: Check conclusions in section 5
- **Visualizations**: Each chart includes descriptive titles and labels

---

*Analysis completed: November 16, 2025*
*All files generated programmatically using Python*