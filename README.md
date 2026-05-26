# Bank Customer Churn Prediction

Decision Tree classification model to predict customer churn using demographic and financial attributes of 10,000 bank customers.

## Dataset
- **Source:** Kaggle — Bank Customer Churn Dataset
- **Size:** 10,000 customers | 12 variables
- **Target Variable:** `churn` (0 = Stay, 1 = Exit)
- **Predictors:** Age, Credit Score, Country, Gender, Tenure, Balance, Products Number, Credit Card, Active Member, Estimated Salary

## Tools & Libraries
- **Language:** R
- **Packages:** rpart, rpart.plot, caret, rattle

## Methodology
1. Exploratory data analysis and NA check
2. Converted categorical variables to factors
3. 70/30 train-test split using `createDataPartition`
4. Decision Tree trained with cross-validation (`method = "cv"`)
5. Model evaluated on held-out test set

## Results
- **Test Accuracy:** 85%
- **Top Predictors:** Age, Number of Products, Active Membership
- **High-Risk Segments:**
  - Younger customers (Age < 43) with exactly 3 products → **69% churn rate**
  - Older customers (Age ≥ 43) who are inactive → **72% churn rate**

## Key Findings
- Age is the strongest churn predictor (primary split)
- Higher product usage does NOT guarantee loyalty
- Active engagement reduces churn from 72% to 38% in older customers
- Inactivity is the final churn trigger for older customer segments

## Recommendations
- Re-engage older inactive customers with personalized outreach
- Conduct satisfaction surveys for multi-product customers
- Promote digital banking engagement through rewards and reminders
- Use decision tree rules to proactively identify high-risk customers

## Limitations
- Missing behavioral variables (complaints, competitor offers)
- Single time-point dataset — no longitudinal trends
- Class imbalance (more non-churners than churners)
