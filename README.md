# Medical Insurance Cost Regression
Predicting yearly medical charges with linear regression. Interaction features cut the test MAE from \$4,177 to \$2,269.

![Residuals after adding the interaction](reports/figures/residual_bmi_interaction.png)


## Results
| Model | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Mean baseline | – | -0.008 | \$9,862 | \$13,612 |
| Linear regression | 0.723 | 0.807 | \$4,177 | \$5,956 |
| **+ engineered features** | **0.851** | **0.909** | **\$2,269** | **\$4,081** |
| Ridge, polynomial features | 0.849 | – | – | – |
| Lasso, polynomial features | 0.850 | – | – | – |

The test R² is higher than the cross-validated one, so this split is probably a favourable one. The CV score (0.851 ± 0.023) is the safer estimate.

## Data
[Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance): 1,338 rows, 7 columns. One duplicate row is removed.

## Approach
1. Exploratory analysis and a mean baseline
2. Linear regression from scratch in NumPy (normal equation and gradient descent), checked against scikit-learn
3. Residual analysis, which revealed a missing smoker × obesity interaction
4. Feature engineering: `obese_smoker`, `smoker_bmi`, `age2`
5. Ridge and Lasso on polynomial features
6. Cross-validation, then a single final test evaluation

## Key findings
- Smoking adds about \$13k at BMI 25 and about \$33k at BMI 35.
- One interaction feature raised CV R² from 0.72 to 0.84.
- One more year of age adds about \$100 at 20 and \$430 at 60.

## How to run
Download `insurance.csv` from Kaggle into `data/`, then:

```bash
python -m venv .venv
.venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
jupyter lab
```
