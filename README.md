# Cost-of-Inflation-and-Household-Expenditure-Burden
# Inflation and the purchasing power of transfers in Kenya

An analysis of how inflation affects the value of money transfers (remittances) received by Kenyan households, built on an individual-level transfers survey and the official Kenya CPI. It includes exploratory analysis, an inflation stress test, and a model that predicts which recipient households are most exposed.

## Files

| File | What it is |
|---|---|
| `Untitled0_inflation_completed.ipynb` | The completed notebook, with all outputs saved |
| `inflation_exposure_model.joblib` | Trained exposure model (Section 9 of the notebook) |
| `individual_level_data.csv` | **Input data, not included here.** Must be supplied (2,669 rows, 5,091 columns) |

## The question

The survey has **no price or inflation variable**, so inflation is brought in from outside: the headline national Consumer Price Index (CPI) from the Kenya National Bureau of Statistics (KNBS). The survey records monthly transfer amounts for **June 2024 to May 2025**, which makes it possible to ask:

1. How much purchasing power did transfers lose to inflation over the survey year?
2. How large is the inflation exposure relative to household spending?
3. Which groups are most exposed?
4. What would faster inflation (5%, 10%, 15%) do to households that rely on transfers?
5. Can we predict which recipient households are inflation-exposed from their characteristics?

## Notebook structure

1. **Setup, loading and cleaning**: original cells, with small fixes (see below)
2. **Variables used**: the columns the analysis relies on
3. **Exploratory data analysis**: respondent profile, distributions and outliers, why columns are empty, transfer patterns, relationships
4. **CPI data**: monthly KNBS CPI (base Feb 2019 = 100) and the deflator
5. **Monthly transfers panel**: one row per person per month, nominal and real (constant June 2024 KSh)
6. **Nominal vs real transfers**: purchasing power lost on each person's year of transfers
7. **Inflation stress test**: extra cost of living under observed, 5%, 10% and 15% inflation
8. **Who is most exposed**: by urban/rural, sex, main activity and form of transfer
9. **Predictive model**: training, comparison, test evaluation, feature importance, saved model
10. **Conclusions and limitations**

## Key findings

- **Prices rose 3.3%** between June 2024 and May 2025, so KSh 1,000 received in May 2025 bought about KSh 968 worth of June 2024 goods.
- **Erosion on a year of transfers was modest**: the median recipient lost about 1.1% of the value of their transfers, depending mostly on when money arrived.
- **Transfers are a thin buffer**: for the median recipient they equal about 8% of household spending, and 54% of recipients receive less than 10%.
- **Stress test**: the extra annual cost of keeping consumption steady exceeds *all* transfers for 32% of recipients at the observed inflation, 41% at 5%, 54% at 10% and 62% at 15%.
- **Who depends on transfers most**: retired people, home makers and the self-employed get the largest transfers relative to spending. Students and people not looking for work have the thinnest buffer.
- **Data quirks**: the sample is 59% urban but only about 20% urban once survey weights are applied. Transfers are heavily skewed (the mean is about 5 times the median; the top 1% of recipients hold 44% of total value) and 52% of sender records are irregular.

## The model

**Target.** A recipient household is *inflation-exposed* if its annual cash transfers are less than 5% of household spending, meaning a 5% price rise would cost more than all its transfers. About 33% of recipients are exposed.

**Features (17).** Characteristics that are known without the transfer or spending amounts, which are excluded because the target is computed from them.

| Type | Features |
|---|---|
| Numeric | `age_years`, `No_HH` (household size), `L03`, `L04` (housing variables), `n_senders` |
| Categorical | `urban_rural`, `sex`, `education`, `main_activity`, `marital_status`, `dwelling_type`, `tenure`, `county_group`, `form_of_transfer`, `sender1_relationship`, `sender1_country` (top 8 plus "Other"), `sender1_frequency` |

**Training.** 80/20 train/test split by household. A base-rate baseline, logistic regression, random forest and gradient boosting were each tuned with 5-fold cross-validation grouped by household. The decision threshold (0.33) was chosen from out-of-fold training predictions, and the test set was used once at the end.

| Model | Cross-validated ROC-AUC |
|---|---|
| Baseline | 0.50 |
| Logistic regression | 0.80 |
| Random forest | 0.81 |
| Gradient boosting (selected) | 0.81 |

**Test set (404 recipients):** ROC-AUC 0.74 (0.70 survey-weighted), average precision 0.53 against a no-skill 0.29, recall 72% and precision 44% at the chosen threshold.

**Read this before using it.**
- The three real models are within 0.007 AUC of each other, so the choice is close to a tie.
- Most of the signal comes from **how transfers arrive**. How often the first sender sends is the top feature and is partly mechanical (a monthly sender gives more non-zero months to add up). Using household characteristics alone, test ROC-AUC drops to 0.61.
- It is suitable for screening and prioritising, not for deciding individual cases.

### Using the saved model

```python
import joblib

bundle = joblib.load("inflation_exposure_model.joblib")
# bundle["model"]     fitted scikit-learn pipeline (preprocessing + classifier)
# bundle["features"]  the 17 input column names, in order
# bundle["threshold"] decision threshold (0.33)
# bundle["target"]    plain-language description of the target

proba = bundle["model"].predict_proba(new_df[bundle["features"]])[:, 1]
exposed = proba >= bundle["threshold"]
```

`new_df` must have the 17 columns above, built the same way as in Section 9 of the notebook (for example `county_group` as a string of the integer code, and sender country grouped into the top 8 plus "Other"). Categories the model has not seen are ignored.

## Running the notebook

- **Environment**: Python 3 with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` and `joblib`. The first cell installs them in Colab.
- **Data path**: the notebook reads `/content/individual_level_data.csv` (the Colab location). Change the path in the load cells if you run it elsewhere.
- **Output**: Section 9 writes `inflation_exposure_model.joblib` to the working directory.
- **Reproducibility**: random seed 42 throughout.

## Changes made to the original cells

- Removed `!pip install sqlite3` (it is part of Python and the install fails) and added `scikit-learn`.
- The whitespace-stripping cell now touches only real text values, so numbers stored in mixed-type columns are not turned into missing values.
- Added a row count after `drop_duplicates()`.
- Kept the ">50% missing" column drop for `df` as written. It removes most monthly-transfer columns, so the analysis reads from `households`, which keeps every column. `prices` is an unused second copy of the CSV.

## Assumptions and limitations

- **CPI**: the national headline index is applied to everyone. Food, fuel and regional prices can differ. The values come from KNBS's *Kenya Consumer Price Indices and Inflation Rates, June 2025* report; check them against the latest release before relying on them.
- **Cash only**: the monthly panel covers cash transfers. People who receive only in-kind transfers (about 44% of weighted respondents who answered `E01`) are outside it.
- **Units and periods**: `total_expenses` is assumed to be an annual household figure and amounts are assumed to be in KSh. The questionnaire wording is not in the file, so spending shares are indicative.
- **Noise**: twelve months of recalled data, round-number reporting and a few very large transfers make month-to-month movements noisy. Averages cap values at the 99th percentile.
- **Weights**: survey weights vary enormously, so weighted figures can be sensitive to a small number of respondents. The model is trained unweighted and describes this sample, not the Kenyan population.
- **Target**: exposure is a stress-test construct (transfers versus an assumed 5% price rise), not an observed hardship outcome.
