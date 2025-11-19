# Drug Consumption Dataset Analysis Report

## Executive Summary

This report presents a comprehensive analysis of the Drug Consumption dataset containing 1,885 individuals with personality measurements and their drug usage patterns across 19 different substances. The analysis includes exploratory data analysis, visualization, and predictive modeling.

---

## 1. Dataset Overview

### 1.1 Structure
- **Total Records**: 1,885 individuals
- **Features**: 12 demographic and personality traits
- **Target Variables**: 19 different drug substances
- **Classification Levels**: 7 usage classes (CL0-CL6)

### 1.2 Features Description

#### Demographic Features:
- **Age**: Age group (encoded)
- **Gender**: Binary gender classification
- **Education**: Education level
- **Country**: Country of residence
- **Ethnicity**: Ethnic background

#### Personality Traits (NEO-FFI-R):
- **Nscore**: Neuroticism - tendency toward anxiety, depression, vulnerability
- **Escore**: Extraversion - sociability, assertiveness, activity level
- **Oscore**: Openness to Experience - imagination, curiosity, creativity
- **Ascore**: Agreeableness - trust, altruism, cooperation
- **Cscore**: Conscientiousness - self-discipline, achievement striving, dutifulness

#### Behavioral Measures:
- **Impulsive**: Impulsiveness score
- **SS**: Sensation Seeking score

### 1.3 Drug Usage Classification

| Class | Definition |
|-------|-----------|
| CL0 | Never Used |
| CL1 | Used over a Decade Ago |
| CL2 | Used in Last Decade |
| CL3 | Used in Last Year |
| CL4 | Used in Last Month |
| CL5 | Used in Last Week |
| CL6 | Used in Last Day |

---

## 2. Drug Usage Statistics

### 2.1 Overall Usage Rates (Ever Used)

| Rank | Drug | Ever Used % | Recent Use* |
|------|------|-------------|-------------|
| 1 | Caffeine (Caff) | 98.6% | Very High |
| 2 | Chocolate (Choc) | 98.3% | Very High |
| 3 | Alcohol | 98.2% | Very High |
| 4 | Cannabis | 78.1% | High |
| 5 | Nicotine | 77.3% | High |
| 6 | Amphetamines (Amphet) | 48.2% | Moderate |
| 7 | Mushrooms | 47.9% | Low |
| 8 | Benzodiazepines (Benzos) | 46.9% | Moderate |
| 9 | Ecstasy | 45.8% | Moderate |
| 10 | Cocaine (Coke) | 44.9% | Low |
| 11 | LSD | 43.3% | Low |
| 12 | Legal Highs (Legalh) | 42.0% | Moderate |
| 13 | Amyl Nitrite (Amyl) | 30.8% | Very Low |
| 14 | Methamphetamine (Meth) | 24.2% | Moderate |
| 15 | VSA (Volatile Substances) | 22.8% | Very Low |
| 16 | Ketamine | 21.0% | Low |
| 17 | Heroin | 14.9% | Very Low |
| 18 | Crack | 13.7% | Very Low |
| 19 | Semeron (Semer) | 0.4% | Very Low |

*Recent Use = Usage in last month (CL4-CL6)

### 2.2 Key Observations

1. **Legal Substances Dominate**: Caffeine, chocolate, and alcohol are nearly universal
2. **Cannabis Most Popular Illicit Drug**: 78.1% ever used, with 41.7% using in the last month
3. **Hard Drug Usage Relatively Low**: Crack (13.7%), heroin (14.9%), and methamphetamine (24.2%)
4. **Semeron Extremely Rare**: Only 8 individuals reported use (0.4%)

---

## 3. Personality Trait Analysis

### 3.1 Trait Distributions

All personality traits are normalized with:
- Mean ≈ 0.000
- Standard Deviation ≈ 1.000

This indicates proper standardization of the NEO-FFI-R personality scales.

### 3.2 Feature Correlations

Key correlation insights:
- Personality traits show minimal intercorrelation (independent dimensions)
- Demographic features show some expected correlations
- Sensation Seeking (SS) and Impulsiveness show moderate positive correlation

---

## 4. Predictive Modeling: Cannabis Usage

### 4.1 Model Performance

#### Binary Classification (User vs. Non-User)

| Model | Test Accuracy | CV Accuracy | CV Std |
|-------|--------------|-------------|---------|
| **Random Forest** | **82.76%** | 80.84% | ±0.81% |
| SVM | 82.49% | 81.43% | ±2.44% |
| Logistic Regression | 82.23% | 80.97% | ±2.15% |
| Gradient Boosting | 81.96% | 79.71% | ±1.66% |

**Best Model**: Random Forest achieved 82.76% accuracy in predicting whether an individual has ever used cannabis.

#### Multi-class Classification (Never/Past/Recent)

| Model | Test Accuracy | CV Accuracy | CV Std |
|-------|--------------|-------------|---------|
| **Logistic Regression** | **70.82%** | 67.70% | ±1.86% |
| Random Forest | 68.44% | 66.97% | ±1.95% |
| Gradient Boosting | 67.90% | 65.38% | ±2.38% |

**Best Model**: Logistic Regression achieved 70.82% accuracy in predicting usage timing categories.

### 4.2 Feature Importance

Top predictive features for cannabis usage (Random Forest):

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | Oscore (Openness) | 14.96% | Openness to new experiences is the strongest predictor |
| 2 | SS (Sensation Seeking) | 12.15% | Higher sensation seeking associated with usage |
| 3 | Cscore (Conscientiousness) | 11.25% | Lower conscientiousness may predict usage |
| 4 | Country | 9.86% | Geographic/cultural factors matter |
| 5 | Nscore (Neuroticism) | 8.79% | Emotional stability relates to usage patterns |
| 6 | Escore (Extraversion) | 8.76% | Social tendencies influence drug use |
| 7 | Ascore (Agreeableness) | 8.72% | Interpersonal traits play a role |
| 8 | Age | 7.11% | Age affects likelihood of cannabis use |

### 4.3 Model Insights

1. **Personality Over Demographics**: Personality traits (especially Openness and Sensation Seeking) are more predictive than demographic factors

2. **Openness as Key Predictor**: Individuals high in Openness to Experience show significantly higher likelihood of cannabis use

3. **Sensation Seeking Important**: The second most important feature, confirming the link between thrill-seeking behavior and substance use

4. **Conscientiousness Matters**: Lower conscientiousness (less self-discipline and rule-following) associated with cannabis use

---

## 5. Conclusions

### 5.1 Main Findings

1. **Legal substances are nearly universal** - Caffeine, chocolate, and alcohol have >98% usage rates

2. **Cannabis is the most common illicit drug** - Used by 78% of the sample, with 42% reporting recent use

3. **Personality traits are strong predictors** - Psychological factors outperform demographics in predicting drug use

4. **Openness drives experimentation** - The strongest predictor across all models

5. **Machine learning achieves good accuracy** - 83% accuracy for binary classification suggests reliable prediction

### 5.2 Practical Implications

**For Prevention Programs**:
- Target high-risk personality profiles (high openness + sensation seeking + low conscientiousness)
- Consider personality-tailored intervention strategies
- Focus resources on individuals showing multiple risk factors

**For Research**:
- Personality assessment can help identify at-risk individuals
- Longitudinal studies needed to establish causal relationships
- Consider interaction effects between personality traits

**For Healthcare**:
- Screen patients using validated personality assessments
- Personalize treatment approaches based on trait profiles
- Monitor individuals with high-risk combinations

### 5.3 Limitations

1. **Cross-sectional data** - Cannot establish causality
2. **Self-reported usage** - Potential for underreporting
3. **Sample characteristics** - May not generalize to all populations
4. **Temporal dynamics** - Snapshot in time, not longitudinal trends

---

## 6. Technical Details

### 6.1 Methodology

- **Data Source**: UCI Machine Learning Repository Drug Consumption Dataset
- **Sample Size**: 1,885 individuals
- **Feature Engineering**: Binary and multi-class target variables created
- **Train/Test Split**: 80/20 split with stratification
- **Cross-Validation**: 5-fold CV for model selection
- **Algorithms**: Random Forest, Gradient Boosting, Logistic Regression, SVM

### 6.2 Software & Libraries

- Python 3.x
- pandas (data manipulation)
- scikit-learn (machine learning)
- matplotlib & seaborn (visualization)
- numpy (numerical computing)

---

## 7. Visualizations Generated

1. **drug_usage_overview.png** - Comprehensive overview of usage rates and patterns
2. **feature_correlations.png** - Correlation matrix of personality and demographic features
3. **cannabis_analysis.png** - Detailed cannabis usage patterns and comparisons
4. **prediction_models.png** - Model performance comparison and confusion matrices
5. **classification_report.png** - Detailed metrics for best-performing model

---

## 8. Recommendations for Future Work

1. **Deep Learning Models**: Explore neural networks for potentially better performance
2. **Ensemble Methods**: Combine multiple models for improved predictions
3. **Feature Engineering**: Create interaction terms and polynomial features
4. **Additional Data**: Include temporal patterns, social network data
5. **Explainable AI**: Use SHAP values for better model interpretability
6. **Multi-drug Prediction**: Predict polydrug use patterns
7. **Risk Stratification**: Develop risk scores for clinical use

---

*Report Generated: November 16, 2025*
*Analysis conducted using Python machine learning stack*