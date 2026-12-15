# Model Card

## 1. What the Model Does

This project predicts whether a telecom customer is likely to leave the service. It uses machine learning classification models to identify customers who may churn. The prediction can help the company plan customer retention activities.

## 2. Data

The dataset contains 600 cleaned customer records. It includes customer tenure, monthly fee, internet speed, service outages, support calls, late payments, plan, and payment mode. The target variable is churned. Customer ID and other unsuitable columns are excluded from the normal model features.

## 3. Results

Four models were trained and evaluated: Dummy Classifier, Logistic Regression, Balanced Logistic Regression, and Decision Tree. A separate leakage experiment was also performed using final_bill_raised.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

## 4. Fairness Check

The model was evaluated separately for rural and urban customers. The actual churn rates were similar, but recall differed between the groups. Rural recall was 0.500 and urban recall was 0.682. This difference should be investigated and monitored.

## 5. Limitations and Safe Use

The model is only a prediction tool and cannot guarantee that a customer will leave. Predictions should be reviewed before taking action. The model must not be used to deny services, increase prices, or unfairly discriminate against customers. The leakage experiment is not suitable for real predictions because final_bill_raised may reveal information available only after the churn outcome.