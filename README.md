# Customer Churn Prediction

Predicting which telecom customers are about to leave, and — more usefully —
deciding **who to actually call**, given that a retention offer is cheap and a lost
customer is not.

**Test ROC-AUC 0.847 · PR-AUC 0.660 · 96% of churners caught at the cost-optimal
threshold · 31% lower retention cost than the default 0.5 cutoff.**

---

## Why the threshold is the interesting part

Most churn write-ups stop at "AUC 0.85, here's a confusion matrix at 0.5". But 0.5
is an assumption, not a result — it says a false negative and a false positive cost
the same. In retention they never do:

| Mistake | What it costs |
|---|---|
| Missing a churner (FN) | ~$500 — the customer's remaining lifetime value |
| Needless retention offer (FP) | ~$50 — the discount, given to someone who'd have stayed |

At 10:1, the cost-minimising cutoff is **0.195**, not 0.5. Sweeping the threshold
against expected cost on the test set:

| Threshold | Recall | Precision | Expected cost |
|---|---|---|---|
| 0.50 (default) | 0.807 | 0.511 | $50,450 |
| **0.195 (optimal)** | **0.963** | 0.394 | **$34,650** |

Same model, same predictions — **$15,800 saved on 1,409 customers (31%)** purely by
choosing the cutoff deliberately. Precision falls, and that is the correct trade:
wasting a $50 offer 6 times over is still cheaper than losing one $500 customer.

![Threshold sweep](reports/figures/threshold_sweep.png)

---

## Results

Four models, 5-fold stratified CV on the training split, selected on ROC-AUC
(threshold-free, so model choice isn't contaminated by an arbitrary cutoff).

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall @0.5 |
|---|---|---|---|---|
| **XGBoost** (deployed) | **0.8493 ± 0.0113** | 0.8466 | 0.6603 | 0.807 |
| LightGBM | 0.8474 ± 0.0111 | 0.8490 | 0.6673 | 0.807 |
| Logistic Regression | 0.8472 ± 0.0117 | 0.8462 | 0.6535 | 0.805 |
| Random Forest | 0.8441 ± 0.0106 | 0.8438 | 0.6475 | 0.719 |

**Everything is within ~0.005 AUC of everything else.** Before tuning, logistic
regression actually beat all three tree ensembles. That is worth stating plainly:
the churn signal in this dataset is close to linear, and a 60-config randomised
search over XGBoost bought about **+0.007 AUC** over a model that fits in one line.
On a real project that is the difference between shipping the interpretable model
and not.

![ROC and PR curves](reports/figures/roc_pr_curves.png)

PR-AUC (0.660) is the honest headline rather than ROC-AUC, because only 26.5% of
customers churn — a random classifier scores 0.265 here, not 0.5.

---

## What drives churn

![SHAP summary](reports/figures/shap_summary.png)

Ranked by mean |SHAP| (full table in `reports/shap_importance.csv`):

| # | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | `Contract_Month-to-month` | 0.106 |
| 2 | `tenure` | 0.052 |
| 3 | `InternetService_Fiber optic` | 0.049 |
| 4 | `electronic_check` | 0.024 |
| 5 | `InternetService_No` | 0.023 |
| 6 | `Contract_Two year` | 0.023 |

1. **Month-to-month contract** dominates — twice the next feature. Nothing stops
   these customers leaving in any given month.
2. **Tenure** — risk is concentrated in the first year and decays sharply after.
3. **Fibre optic internet** churns more than DSL *despite costing more*, which points
   at a price/expectation problem rather than a product one.
4. **Electronic cheque payment** — a proxy for low commitment; auto-pay customers stay.

Add-on features (`OnlineSecurity`, `TechSupport`) do appear, but lower than expected
— around rank 12. The engineered `has_no_addons` flag added less than the raw service
columns already did.

The actionable version: *a month-to-month fibre customer inside their first year,
paying by electronic cheque* is the profile to intervene on.

---

## Feature engineering

Twelve derived features on top of the 19 raw ones, each encoding a specific
hypothesis rather than a transformation for its own sake:

| Feature | Idea |
|---|---|
| `num_services`, `num_sticky_addons`, `has_no_addons` | Bundled customers are harder to lose |
| `avg_monthly_spend`, `spend_trend` | Divergence from current charges = plan changed (upsell, or downgrade before leaving) |
| `charge_per_service` | Paying a lot for little is a flight risk |
| `tenure_band`, `is_new_customer` | The first-year non-linearity |
| `month_to_month_and_new` | The two strongest risk factors, interacted |
| `electronic_check` | Payment method as a commitment proxy |

Three real data problems in the raw file, handled in `src/data.py`:

- `TotalCharges` ships as **text** with a blank string for the 11 customers at
  tenure 0. They have not been billed yet, so 0 is the honest value — not an
  imputation target.
- Service columns encode "No" three ways (`No`, `No internet service`,
  `No phone service`). Collapsed, since `InternetService` already carries that.
- `SeniorCitizen` is a 0/1 int while every other binary is Yes/No. Normalised.

Class imbalance (73.5 / 26.5) is handled explicitly in every model via
`class_weight="balanced"` or `scale_pos_weight`. Left alone, all four collapse
toward the majority class and score 73% accuracy while being useless.

---

## Running it

```bash
pip install -r requirements.txt

python -m src.data --download   # fetch the CSV into data/raw/
python -m src.tune              # 60-config randomised search  (~2 min)
python -m src.train             # train + compare, save best   (~15 s)
python -m src.evaluate          # figures, threshold, SHAP     (~40 s)
python -m src.predict --demo    # score 8 sample customers
```

Scoring your own file:

```bash
python -m src.predict --csv customers.csv --out scored.csv
```

Output is per-customer probability, a churn flag at the cost-optimal threshold, and
a `LOW`/`MEDIUM`/`HIGH` band a retention team can work from directly.

---

## Layout

```
src/
  config.py     paths, constants, the FN/FP cost assumptions
  data.py       download, clean, stratified split
  features.py   engineered features + the shared preprocessing pipeline
  tune.py       randomised hyperparameter search -> models/best_params.json
  train.py      CV comparison of 4 models, saves the winner
  evaluate.py   ROC/PR, threshold sweep, confusion matrices, SHAP
  predict.py    inference on new customers
reports/
  figures/      all plots below
  *.csv/json    model comparison, threshold sweep, SHAP importances
```

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) —
7,043 customers, 19 features, 26.5% churn rate. Downloaded automatically; not
committed.

## Honest limitations

- **AUC ~0.85 is this dataset's ceiling**, and published results cluster in the
  0.84–0.86 range. The remaining error is not a modelling failure — the dataset has
  no competitor pricing, no support-ticket history, and no usage trend, which is
  where the rest of the signal lives.
- **The $500/$50 costs are illustrative.** The framework is the contribution; real
  numbers would come from finance. `src/config.py` has them as two constants, so
  the optimal threshold moves the moment they're corrected.
- **It's a static snapshot.** There's no time dimension, so this cannot say *when*
  a customer will churn — only whether they look like someone who does.
- **SHAP uses the permutation explainer**, not TreeSHAP: `shap` 0.49 can't parse
  the `base_score` format xgboost 3.x serialises. The fallback explains the model
  that actually ships rather than swapping in a more convenient one.
