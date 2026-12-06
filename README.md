# Telco Customer Churn Prediction & Retention Analysis

An end-to-end, leak-free binary classification pipeline predicting telecommunications customer churn (`Yes` / `No`) and uncovering actionable retention drivers on the Telco Customer Churn dataset (`7,043` customers, `21` original features, `26.54%` churn rate).

---

## Key Results

### 5-Fold Stratified Cross-Validation (`X_train`, `n=5,634`)
| Model | CV ROC-AUC (mean ± std) | CV F1 | CV Accuracy |
| :--- | :---: | :---: | :---: |
| **GradientBoosting** | **0.8471 ± 0.0114** | 0.5866 | **0.8037** |
| RandomForest | 0.8461 ± 0.0094 | 0.5719 | 0.8010 |
| LogisticRegression | 0.8452 ± 0.0129 | **0.5943** | 0.8023 |

### Unseen Holdout Test Performance (`X_test`, `n=1,409`)
* **Test ROC-AUC:** **`0.8427`** | **Test Log-Loss:** **`0.4197`**
* **OOF Threshold Optimization:** Tuning the classification threshold strictly on CV out-of-fold probabilities (`threshold = 0.32`, OOF F1 = `0.6330`) boosted unseen test **Churn F1** from **`0.5881`** (at default `0.50`) to **`0.6281`** (**+0.0400 gain**), lifting churn recall from **53%** to **74%** (`precision = 55%`, `accuracy = 77%`).

---

## Pipeline Highlights

1. **Data Audit & Domain Cleaning**
   * Verified zero duplicate rows and zero duplicate `customerID`s.
   * Identified `TotalCharges` stored as string due to whitespace on 11 new `tenure = 0` customers, coerced safely to numeric, and imputed structurally using domain logic (`0.0`).
2. **EDA Findings**
   * **Contract length** is the strongest churn separator: **Month-to-month** customers churn at **42.71%** (`n=3,875`) vs. **11.27%** for **One year** and **2.83%** for **Two year** contracts.
   * Customers without protection add-ons (`HasProtectionBundle = 0`) churn at **33.42%** vs. **17.07%** with protection; non-autopay customers churn at **34.67%**.
3. **Feature Engineering & Leak-Free Preprocessing (`26 -> 45` processed features)**
   * Created behavioral and billing features (`AvgMonthlySpend`, `ChargesDrift`, `HasProtectionBundle`, `IsAutoPay`, `HighRiskCombo`, service stickiness counts).
   * Fit scaling and encoding strictly on the 80% stratified training split (`5,634` rows) before evaluating on the 20% unseen holdout (`1,409` rows).
4. **Interpretability (Split & Unseen Permutation Importance)**
   * Both Gradient Boosting split importance and holdout ROC-AUC permutation importance identified **`Contract`** (`0.0640` AUC drop), **`tenure`** (`0.0384`), **`InternetService`** (`0.0068`), **`TotalCharges`** (`0.0056`), **`OnlineSecurity`** (`0.0053`), **`MonthlyCharges`**, **`TechSupport`**, and **`HighRiskCombo`** as the primary churn drivers.

---

## Repository Structure

```text
.
├── churn_solution.ipynb                     # End-to-end EDA, FE, modeling, tuning & interpretability
├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # Dataset (7,043 rows × 21 columns)
├── submission.csv                           # Final churn predictions on test split (1,409 rows)
├── Probelm-statement.txt                    # Problem statement & task checklist
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook churn_solution.ipynb
```

Run **Kernel → Restart & Run All** to reproduce all analysis, cross-validation scores, interpretability tables, and `submission.csv`.
