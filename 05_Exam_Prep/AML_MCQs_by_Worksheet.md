# AML practice MCQs by worksheet

[Original paper](AML_Practice_MCQs.pdf) · [Complete solutions](AML_Practice_MCQs_Solutions.md)

Each of the 50 questions appears once under its main topic. Related questions are listed separately for revision. Use natural logarithms unless stated otherwise and round only final results.

| Worksheet | Topic | Main questions | Related questions |
|---|---|---|---|
| [00](#worksheet-00) | Foundations and learning paradigms | — | Q1 |
| [01](#worksheet-01) | Problem framing, EDA and preprocessing | Q2, Q3 | Q1, Q6, Q22 |
| [02](#worksheet-02) | Splits, feature engineering and deployment | Q1, Q4 | Q2, Q5, Q16, Q19, Q34 |
| [03](#worksheet-03) | Simple linear regression and OLS | Q6, Q20 | — |
| [04](#worksheet-04) | Multiple regression and collinearity | Q7 | Q3, Q8 |
| [05](#worksheet-05) | Batch gradient descent | Q9, Q12 | Q13, Q20, Q37 |
| [06](#worksheet-06) | SGD and mini-batches | Q10, Q11 | — |
| [07](#worksheet-07) | Regression and classification metrics | Q5, Q8, Q14, Q15, Q16, Q38 | Q4, Q20, Q36 |
| [08](#worksheet-08) | Polynomial regression and assumptions | Q18, Q19 | Q20, Q39 |
| [09](#worksheet-09) | Bias and variance | Q17 | Q19 |
| [10](#worksheet-10) | Feature selection and wrappers | Q21, Q22 | Q23, Q26 |
| [11](#worksheet-11) | PCA | Q24, Q25, Q26, Q27 | — |
| [12](#worksheet-12) | Ridge and Lasso | Q13, Q23, Q28, Q29 | Q7 |
| [13](#worksheet-13) | Time series, AR, MA and ARIMA | Q30, Q31, Q32, Q33, Q34 | — |
| [14](#worksheet-14) | Likelihood and logistic regression | Q35, Q36, Q40 | Q37, Q38, Q39 |
| [15](#worksheet-15) | Logistic gradients, odds and multiclass models | Q37, Q39, Q41 | Q38, Q40 |
| [16](#worksheet-16) | CART, Gini and regression trees | Q42, Q43 | Q46, Q50 |
| [17](#worksheet-17) | ID3, entropy and pruning | Q44, Q45, Q46, Q47, Q48, Q49, Q50 | — |
| [18](#worksheet-18) | Bagging, voting and Random Forest | — | — |
| [19](#worksheet-19) | Gradient boosting | — | — |
| [20](#worksheet-20) | K-Means and silhouette | — | — |
| [21](#worksheet-21) | DBSCAN and soft clustering | — | — |

## Worksheet 00

**Foundations and learning paradigms** · [Worksheet](../02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_00_Foundations_From_Code_to_Learning_Filled.pdf)

No dedicated MCQ in this paper.


## Worksheet 01

**Problem framing, EDA and preprocessing** · [Worksheet](../02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing_Filled.pdf)

### Q2 — Imputation and scaling

[Paper page 1](AML_Practice_MCQs.pdf#page=1)

![Q2 — Imputation and scaling](assets/mcq_questions/Q2.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Training medians are `(2, 5)`. After filling missing entries, the columns are `[0,2,2,4]` and `[1,5,5,9]`.

- Training means: `(2,5)`.
- Population standard deviations: `(√2, √8)`.
- Filled test rows: `(6,5)` and `(2,13)`.
- Scaled rows: `(2√2,0)` and `(0,2√2)`.

Apply `1 + z1 − 2z2`: **[3.828, −4.657]**. Reuse training statistics on test data.

</details>

### Q3 — Unknown category

[Paper page 2](AML_Practice_MCQs.pdf#page=2)

![Q3 — Unknown category](assets/mcq_questions/Q3.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

With all category columns, let the intercept be `a`. Exact fitting requires category coefficients `(1−a,2−a,3−a)`. The squared coefficient norm is `a²+(1−a)²+(2−a)²+(3−a)²`. Its derivative is `8a−12`, so the minimum-norm intercept is **1.5**.

An unknown category has all zeros, hence predicts the intercept. Dropping blue instead gives intercept **1**, green coefficient 1 and red coefficient 2. Thus **full: 1.5; dropped: 1.0; both training SSE = 0**.

</details>


## Worksheet 02

**Splits, feature engineering and deployment** · [Worksheet](../02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation_Filled.pdf)

### Q1 — Fair testing

[Paper page 1](AML_Practice_MCQs.pdf#page=1)

![Q1 — Fair testing](assets/mcq_questions/Q1.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Keep every visit and scan copy of the same patient in one fold. Otherwise the model may recognise the patient instead of generalising to a new patient. Make augmented copies only inside training. Fit imputation on training only. A discharge note is unavailable at diagnosis time, so it leaks future information even if patients are separated.

</details>

### Q4 — Changing population mix

[Paper page 2](AML_Practice_MCQs.pdf#page=2)

![Q4 — Changing population mix](assets/mcq_questions/Q4.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

`Accuracy_A = 0.95q + 0.55(1−q) = 0.55 + 0.40q`.

A beats B when `0.55+0.40q > 0.75`, giving **q > 1/2**. Now q = 0.2, so accuracies are **(0.63, 0.75)**. Good within-group results do not guarantee good results under a different group mix.

</details>


## Worksheet 03

**Simple linear regression and OLS** · [Worksheet](../02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_03_Simple_Linear_Regression_OLS_Filled.pdf)

### Q6 — Reusing the training mean

[Paper page 3](AML_Practice_MCQs.pdf#page=3)

![Q6 — Reusing the training mean](assets/mcq_questions/Q6.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Training means: μ = 2 and a = 4. Slope `b = 6/2 = 3`.

Bad function uses new-batch mean 5: `4+3([4,6]−5) = [1,7]`.

Correct function uses training mean 2: `4+3([4,6]−2) = [10,16]`.

A row's prediction should not change merely because another test row enters its batch.

</details>

### Q20 — What zero gradients establish

[Paper page 9](AML_Practice_MCQs.pdf#page=9)

![Q20 — What zero gradients establish](assets/mcq_questions/Q20.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

Residuals are `[1,−1,−1,1]`. Their sum is 0; `Σx_i e_i = −2+1−1+2 = 0`.

SSE derivatives are `−2Σe_i` and `−2Σx_i e_i`, both zero. This does not rule out curvature or prove independence. Only **I and II** hold.

</details>


## Worksheet 04

**Multiple regression and collinearity** · [Worksheet](../02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_04_Multiple_Linear_Regression_OLS_Filled.pdf)

### Q7 — Non-unique coefficients

[Paper page 4](AML_Practice_MCQs.pdf#page=4)

![Q7 — Non-unique coefficients](assets/mcq_questions/Q7.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

In training, the third column is twice the second. All best fits satisfy `β0 = 1` and `β1+2β2 = 1`.

For u: `1+4β1+8β2 = 1+4(β1+2β2) = 5`, always.

For v: `1+4β1+7β2 = 5−β2`, which varies. **u predicts 5 uniquely; v can vary.**

</details>


## Worksheet 05

**Batch gradient descent** · [Worksheet](../02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_05_Batch_Gradient_Descent_MLR_Filled.pdf)

### Q9 — Sequential versus simultaneous updates

[Paper page 5](AML_Practice_MCQs.pdf#page=5)

![Q9 — Sequential versus simultaneous updates](assets/mcq_questions/Q9.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Initial residuals are `[−1,−1]`, so the full gradient is `(−1,−1.5)`.

Simultaneous update: `(1,−1)−0.2(−1,−1.5) = (1.20,−0.70)`.

The loop first changes the intercept to 1.2. Residuals become `[−0.8,−0.8]`; the slope gradient is now −1.2. Loop result: **(1.20,−0.76)**.

</details>

### Q12 — Learning-rate stability

[Paper page 6](AML_Practice_MCQs.pdf#page=6)

![Q12 — Learning-rate stability](assets/mcq_questions/Q12.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

`J = (θ1²+9θ2²)/2`; gradient `(θ1,9θ2)`. Each update multiplies coordinates by `(1−α,1−9α)`.

- α = 0.20: after two updates θ = `(0.64,0.64)`. Loss = `10(0.64²)/2 = 2.048`.
- α = 0.25: after two updates θ = `(0.5625,1.5625)`. Loss = `(0.5625²+9×1.5625²)/2 = 11.145`.

Convergence from every starting vector requires both factors to have absolute value below 1. Thus `0<α<2/9`. **Only 0.20 converges**; at 0.25 the second coordinate grows in magnitude.

</details>


## Worksheet 06

**SGD and mini-batches** · [Worksheet](../02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent_Filled.pdf)

### Q10 — Fixed-rate SGD depends on order

[Paper page 5](AML_Practice_MCQs.pdf#page=5)

![Q10 — Fixed-rate SGD depends on order](assets/mcq_questions/Q10.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Each row update is `θ_new = 0.75θ + 0.25y`.

- Run 1, [3,−1]: epoch map `θ_new = 9θ/16 + 5/16`. Fixed point: **5/7**.
- Run 2, [−1,3]: epoch map `θ_new = 9θ/16 + 9/16`. Fixed point: **9/7**.
- Mean-gradient run: target mean is 1, and θ starts at 1, so it stays **1**.

The SGD values are epoch-end limits; there is still movement within each epoch.

</details>

### Q11 — Short last batch

[Paper page 6](AML_Practice_MCQs.pdf#page=6)

![Q11 — Short last batch](assets/mcq_questions/Q11.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

After the first two batches, θ is `0 → 0.5 → 1.25`.

Shown code: last gradient `(1.25−10)/2 = −4.375`; final θ = **3.4375**.

Correct code: last batch contains one row, so gradient `1.25−10 = −8.75`; final θ = **5.6250**.

</details>


## Worksheet 07

**Regression and classification metrics** · [Worksheet](../02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_07_Regression_and_Classification_Evaluation_Metrics_Filled.pdf)

### Q5 — Cost under a flagging limit

[Paper page 3](AML_Practice_MCQs.pdf#page=3)

![Q5 — Cost under a flagging limit](assets/mcq_questions/Q5.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

| Policy | Flagged = detected + false alarms | Cost = 8 × missed + false alarms |
|---|---:|---:|
| A | 190 | 8(10)+100 = 180 |
| B | 80 | 8(40)+20 = 340 |
| C | 120 | 8(25)+45 = 245 |

The A/B mixture flags `80+110q ≤ 150`, so `q ≤ 7/11`. Cost is `340−160q`, which falls as q rises. Choose **q = 7/11**, giving **238.18**, below C's 245. A alone violates the limit.

</details>

### Q8 — Broadcasting trap

[Paper page 4](AML_Practice_MCQs.pdf#page=4)

![Q8 — Broadcasting trap](assets/mcq_questions/Q8.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Predictions have shape `(3,)`, but y has shape `(3,1)`. Subtraction broadcasts to:

```text
r = [[ 0, 1, 2],
     [-1, 0, 1],
     [-3,-2,-1]]
```

Squared entries sum to 21, so the shown mean is **21/9 = 7/3**. Correct aligned residuals are `[0,0,−1]`, giving **MSE = 1/3**. Shape of r: **(3,3)**.

</details>

### Q14 — Comparing MAE, RMSE and MAPE

[Paper page 7](AML_Practice_MCQs.pdf#page=7)

![Q14 — Comparing MAE, RMSE and MAPE](assets/mcq_questions/Q14.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

For A: `MAE=k/4`, `RMSE=k/2`, `MAPE=100k/32`.

For B: every absolute error is 3, so MAE = RMSE = 3. MAPE = `100×3(1+1/2+1/4+1/8)/4 = 140.625%`.

A has lower MAE if k<12; lower MAPE if k<45. B has lower RMSE if k>6. Intersection: **6<k<12**.

</details>

### Q15 — R² versus adjusted R²

[Paper page 7](AML_Practice_MCQs.pdf#page=7)

![Q15 — R² versus adjusted R²](assets/mcq_questions/Q15.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Training R²: A = `1−18/60 = 0.700`; B = `1−16/60 = 0.7333`.

Adjusted R² = `1−[SSE/(n−p−1)]/[SST/(n−1)]`.

- A: `1−(18/9)/(60/11) = 0.6333`.
- B: `1−(16/8)/(60/11) = 0.6333`.

Adjusted values tie, so II and IV are false. Validation R²: A = **0.50**, B = **0.40**.

</details>

### Q16 — Fold average versus pooled metric

[Paper page 8](AML_Practice_MCQs.pdf#page=8)

![Q16 — Fold average versus pooled metric](assets/mcq_questions/Q16.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Fold RMSEs are 1 and 2, so their equal-weight mean is **1.500**.

Pooled SSE = `2×1 + 8×4 = 34`; RMSE = `√(34/10) = 1.844`.

Pooled target mean = 8. Pooled SST = `81+49+4×0+4×16 = 194`. R² = `1−34/194 = 0.825`.

</details>

### Q38 — Threshold chosen by cost

[Paper page 16](AML_Practice_MCQs.pdf#page=16)

![Q38 — Threshold chosen by cost](assets/mcq_questions/Q38.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

| Threshold | FP | FN | Cost = 2FP+5FN | Correct |
|---|---:|---:|---:|---:|
| 0.25 | 2 | 0 | **4** | **4** |
| 0.50 | 1 | 1 | 7 | 4 |
| 0.75 | 0 | 2 | 10 | 4 |

Choose **0.25**, even though all three thresholds have the same accuracy.

</details>


## Worksheet 08

**Polynomial regression and assumptions** · [Worksheet](../02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_08_Polynomial_Regression_and_Assumptions_Filled.pdf)

### Q18 — Squares cannot represent XOR

[Paper page 8](AML_Practice_MCQs.pdf#page=8)

![Q18 — Squares cannot represent XOR](assets/mcq_questions/Q18.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

For binary inputs, a²=a and b²=b. A therefore has only three independent columns: intercept, a, b. **Rank = 3**.

Best additive fit predicts 0.5 everywhere, giving SSE `4×0.5²=1`. Adding ab allows exact XOR: `y=a+b−2ab`. Thus **SSE A = 1; SSE B = 0**.

</details>

### Q19 — One-standard-error rule

[Paper page 9](AML_Practice_MCQs.pdf#page=9)

![Q19 — One-standard-error rule](assets/mcq_questions/Q19.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Means for degrees 1,2,5,10 are 4.30,4.10,4.00,4.05. Degree 5 has the best mean.

Its sample SD = `√(0.40/3)=0.365148`; SE = SD/√4 = **0.182574**.

Correct cutoff = **4.183**; smallest qualifying degree = **2**. Bug cutoff = 4.365, so it chooses **degree 1**.

</details>


## Worksheet 09

**Bias and variance** · [Worksheet](../02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_09_Bias_Variance_and_Tradeoff_Filled.pdf)

### Q17 — Bias, variance and noise

[Paper page 8](AML_Practice_MCQs.pdf#page=8)

![Q17 — Bias, variance and noise](assets/mcq_questions/Q17.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Expected test squared error = bias² + model variance + noise variance.

A: mean prediction 3, bias 0, variance `(4+0+4)/3=8/3`. Total **14/3**.

B: prediction 2, bias −1, variance 0. Total **1+2=3**. Prefer **B**.

</details>


## Worksheet 10

**Feature selection and wrappers** · [Worksheet](../02_Worksheets/Worksheet_10_Feature_Selection.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_10_Feature_Selection_Filled.pdf)

### Q21 — Greedy feature selection

[Paper page 10](AML_Practice_MCQs.pdf#page=10)

![Q21 — Greedy feature selection](assets/mcq_questions/Q21.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Forward selection first picks C (0.60). Adding A or B gives 0.60 again, so it stops at **{C}**.

Exhaustive search sees score 1.00 for {A,B} and {A,B,C}; the fewer-feature tie rule chooses **{A,B}**.

</details>

### Q22 — Variance depends on units

[Paper page 10](AML_Practice_MCQs.pdf#page=10)

![Q22 — Variance depends on units](assets/mcq_questions/Q22.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Feature variances are 2, 2.8 and 0.16. F3 fails the original variance threshold. F1 has zero correlation with y; F2 is y itself. Original selection: **{F2}**.

Multiplying F3 by 10 raises its variance to 16, while its correlation with y stays `1/√2.8 ≈ 0.598`. Rescaled selection: **{F2,F3}**.

</details>


## Worksheet 11

**PCA** · [Worksheet](../02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_11_Dimensionality_Reduction_and_PCA_Filled.pdf)

### Q24 — Keeping the wrong eigenvector

[Paper page 11](AML_Practice_MCQs.pdf#page=11)

![Q24 — Keeping the wrong eigenvector](assets/mcq_questions/Q24.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

`eigh` sorts eigenvalues in ascending order. `V[:,:1]` selects the zero-variance direction `(1,−1)/√2`, perpendicular to all rows.

All scores and reconstructions are zero. Variance retained = **0%**. SSE = `8+2+2+8 = 20`.

</details>

### Q25 — Centre before projection

[Paper page 11](AML_Practice_MCQs.pdf#page=11)

![Q25 — Centre before projection](assets/mcq_questions/Q25.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

Covariance `[[3,1],[1,3]]` has largest eigenvalue 4 and PC1 `(1,1)/√2`. Mean μ=(1,2).

Centred x = `(3,2)−(1,2)=(2,0)`. Score = **√2**.

Reconstruction = `μ + √2(1,1)/√2 = (2,3)`. Squared error = `1²+(−1)² = 2`.

</details>

### Q26 — High input variance is not enough

[Paper page 11](AML_Practice_MCQs.pdf#page=11)

![Q26 — High input variance is not enough](assets/mcq_questions/Q26.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

PCA keeps X1, retaining **100/101** of input variance. Best prediction from X1 is X1. The lost target term is 10X2, whose variance is `10²×1 = 100`. Minimum prediction MSE = **100**.

</details>

### Q27 — Equal eigenvalues

[Paper page 12](AML_Practice_MCQs.pdf#page=12)

![Q27 — Equal eigenvalues](assets/mcq_questions/Q27.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

The covariance is proportional to the identity, so every unit direction retains the same maximum one-component variance. PC1 is not unique.

Total squared distance from the origin is 16. Either projection retains 8 and loses 8, giving **SSE=8**. Pairwise projected distances need not match: (2,0) and (−2,0) are distance 4 under u and 2√2 under v.

</details>


## Worksheet 12

**Ridge and Lasso** · [Worksheet](../02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_12_Regularization_Ridge_and_Lasso_Filled.pdf)

### Q13 — Ridge step with an unpenalised intercept

[Paper page 6](AML_Practice_MCQs.pdf#page=6)

![Q13 — Ridge step with an unpenalised intercept](assets/mcq_questions/Q13.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

`J = ||Xβ−y||²/(2n) + (λ/2)β1²`, n = 2, λ = 0.5.

At β = (1,1), predictions `[1,3]`, residuals `[−1,−1]`.

Data gradient = `(−1,−1)`; penalty gradient = `(0,0.5)`. Total = `(−1,−0.5)`.

New β = **(1.2,1.1)**. New residuals `[−0.8,−0.6]`.

`J = (0.64+0.36)/4 + 0.25(1.1²) = 0.25+0.3025 = 0.5525`.

</details>

### Q23 — L1 need not have a unique sparse solution

[Paper page 10](AML_Practice_MCQs.pdf#page=10)

![Q23 — L1 need not have a unique sparse solution](assets/mcq_questions/Q23.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Under β1+β2=2, L2 is `β1²+(2−β1)²`, uniquely minimised at **(1,1)**.

L1 satisfies `|β1|+|β2|≥|β1+β2|=2`. Equality holds for **every (t,2−t), 0≤t≤2**. Thus L1 has multiple minimisers, including sparse endpoints and non-sparse interior points.

</details>

### Q28 — Soft thresholding

[Paper page 12](AML_Practice_MCQs.pdf#page=12)

![Q28 — Soft thresholding](assets/mcq_questions/Q28.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Data loss = `(5/2)(w−2)²`.

L1 optimum = `max(10−λ,0)/5`: λ=6 gives **4/5**; λ=12 gives **0**.

L2 uses penalty `(λ/2)w²`. Derivative `5(w−2)+λw=0`, so w=`10/(5+λ)`. At λ=6: **10/11**.

</details>

### Q29 — Rescaling the penalty

[Paper page 12](AML_Practice_MCQs.pdf#page=12)

![Q29 — Rescaling the penalty](assets/mcq_questions/Q29.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

Since w′=w/10, its square is w²/100 and its absolute value is |w|/10. To preserve the objective for every w, use **L2 λ′=100λ; L1 λ′=10λ**.

</details>


## Worksheet 13

**Time series, AR, MA and ARIMA** · [Worksheet](../02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_13_Time_Series_Analysis_Filled.pdf)

### Q30 — Undo lag-two differencing

[Paper page 13](AML_Practice_MCQs.pdf#page=13)

![Q30 — Undo lag-two differencing](assets/mcq_questions/Q30.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Differences d2,d3,d4,d5 are **3,4,5,3**. AR fitting pairs are (3,4),(4,5),(5,3).

Both means are 4. Slope `φ=−1/2`; intercept `c=4−(−1/2)4=6`.

`d6=6−0.5(3)=4.5`. Undo differencing with y4, not y5: **y6=y4+d6=18+4.5=22.5**.

</details>

### Q31 — MA forecasts

[Paper page 13](AML_Practice_MCQs.pdf#page=13)

![Q31 — MA forecasts](assets/mcq_questions/Q31.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

`y_t=20+ε_t+0.5ε_(t−1)`. Unknown future shocks have conditional mean zero.

Forecast t+1: `20+0.5(4)=22`; t+2: **20**.

Errors are ε_(t+1) and `ε_(t+2)+0.5ε_(t+1)`. MSEs = **4** and **4+0.25×4=5**.

</details>

### Q32 — AR(2) forecast uncertainty

[Paper page 13](AML_Practice_MCQs.pdf#page=13)

![Q32 — AR(2) forecast uncertainty](assets/mcq_questions/Q32.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

`y_s=5+0.5y_(s−1)+0.25y_(s−2)+ε_s`.

Forecasts: `5+0.5(20)+0.25(12)=18`; next `5+0.5(18)+0.25(20)=19`; next `5+0.5(19)+0.25(18)=19`.

Three-step forecast error = `ε_(t+3)+0.5ε_(t+2)+0.5ε_(t+1)`. Independence gives MSE = **4(1+0.25+0.25)=6**.

</details>

### Q33 — Second lag adds no information

[Paper page 14](AML_Practice_MCQs.pdf#page=14)

![Q33 — Second lag adds no information](assets/mcq_questions/Q33.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

Solve `[[1,0.8],[0.8,1]]β=[0.8,0.64]`. Solution: **β=(0.8,0)**; intercept 0.

Minimum MSE = `Var(Y)−Cov(Y,L)β = 1−0.8² = 0.36`. Lag 1 alone already achieves this, so **no improvement**.

</details>

### Q34 — Causal time features

[Paper page 14](AML_Practice_MCQs.pdf#page=14)

![Q34 — Causal time features](assets/mcq_questions/Q34.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

The shown rolling slice includes y[t] and y[t+1], unavailable at prediction time. `y[t−3:t]` uses only the three previous days. Thus **I and II** hold.

Earlier validation actuals are allowed by this explicitly stated one-day-ahead protocol. Computing causal lags before splitting does not itself cause leakage.

</details>


## Worksheet 14

**Likelihood and logistic regression** · [Worksheet](../02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_14_MLE_and_Logistic_Regression_Filled.pdf)

### Q35 — Normal MLE

[Paper page 15](AML_Practice_MCQs.pdf#page=15)

![Q35 — Normal MLE](assets/mcq_questions/Q35.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Mean = **6**. Squared deviations sum to `16+4+4+0+64=88`. MLE variance divides by n, giving **88/5=17.6**, not the unbiased sample variance 22.

`J(6,22)−J(6,17.6) = (5/2)log(22/17.6)+(88/2)(1/22−1/17.6) = 0.058`.

</details>

### Q36 — Likelihood versus accuracy

[Paper page 15](AML_Practice_MCQs.pdf#page=15)

![Q36 — Likelihood versus accuracy](assets/mcq_questions/Q36.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Likelihood A = `0.9×0.6×0.6=0.324`; B = `0.8×0.8×0.6=0.384`. **B has higher likelihood**.

Both classify all three correctly, so accuracies tie at 100%. B's intercept gradient = `[(0.8−1)+(0.2−0)+(0.6−1)]/3 = −0.4/3`. Gradient descent subtracts it, so the **intercept increases**.

</details>

### Q40 — Stable BCE

[Paper page 17](AML_Practice_MCQs.pdf#page=17)

![Q40 — Stable BCE](assets/mcq_questions/Q40.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Clipping gives `−log(10⁻⁶)=13.816` per row. Stable score-based BCE gives **1000** per row. The original-loss gradient is mean `(p−y)x = mean(1000,1000)=1000`.

Printed result: **13.816; 1000.000; 1000.000**. The requested gradient is for the original loss, not differentiation through clipping.

</details>


## Worksheet 15

**Logistic gradients, odds and multiclass models** · [Worksheet](../02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_15_Gradient_Descent_and_Multiclass_Classification_Filled.pdf)

### Q37 — Logistic gradient update

[Paper page 16](AML_Practice_MCQs.pdf#page=16)

![Q37 — Logistic gradient update](assets/mcq_questions/Q37.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

`p−y=[−1/3,1/2,−2/3]`. Mean gradient `Xᵀ(p−y)/3 = (−1/6,1/9,1/6)`.

Change in β = `−0.6g = (0.1,−1/15,−0.1)`, printed as **[0.100, −0.067, −0.100]**.

</details>

### Q39 — Nonlinear score and odds

[Paper page 16](AML_Practice_MCQs.pdf#page=16)

![Q39 — Nonlinear score and odds](assets/mcq_questions/Q39.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

`z(x)=−log3+(log2)x+(log2)x²`.

At x=1, z=log(4/3), odds=4/3 and **p=4/7**.

`z(2)−z(1)=(6−2)log2=log16`, so odds multiply by **16**. A coefficient alone is not a constant per-unit odds ratio when x also appears squared.

</details>

### Q41 — Stable softmax

[Paper page 17](AML_Practice_MCQs.pdf#page=17)

![Q41 — Stable softmax](assets/mcq_questions/Q41.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Subtracting 1002 gives scores [−2,−1,0]. Exponentiate and normalise:

**p=[0.090,0.245,0.665]**. True class is 0, so loss = `−log(p0) = 2.408`.

</details>


## Worksheet 16

**CART, Gini and regression trees** · [Worksheet](../02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_16_Decision_Trees_Part_I_CART_Filled.pdf)

### Q42 — Classification-tree tie

[Paper page 18](AML_Practice_MCQs.pdf#page=18)

![Q42 — Classification-tree tie](assets/mcq_questions/Q42.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Weighted Ginis at thresholds 1.5,2.5,3.5,4.5,5.5 are **0.400,0.250,0.444,0.250,0.400**.

The tie rule chooses **2.5**. Left leaf predicts 0; right leaf predicts 1. Only **x=4** is wrong.

</details>

### Q43 — Regression-tree second split

[Paper page 18](AML_Practice_MCQs.pdf#page=18)

![Q43 — Regression-tree second split](assets/mcq_questions/Q43.png)

<details>
<summary>Show answer and explanation</summary>

**Answer D**

Root child SSEs for thresholds 1.5,2.5,3.5,4.5,5.5 are **100.8,72,24,45,43.2**. Choose **3.5**.

Right targets [6,6,12] have mean 8 and SSE 24. A further split at 5.5 separates [6,6] from [12], reducing SSE to zero. **Prediction at x=4.8 is 6**.

</details>


## Worksheet 17

**ID3, entropy and pruning** · [Worksheet](../02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning_Filled.pdf)

### Q44 — Weight child entropy correctly

[Paper page 18](AML_Practice_MCQs.pdf#page=18)

![Q44 — Weight child entropy correctly](assets/mcq_questions/Q44.png)

<details>
<summary>Show answer and explanation</summary>

**Answer C**

Correct gain A = `1−(2/12×0+10/12×0.970951)=0.191`.

Correct gain B = `1−0.650022=0.350`. Thus **B wins**.

Bug gain A = `1−(0+0.970951)/2=0.515`; B remains 0.350. Thus the **bug picks A**.

</details>

### Q45 — Pruning ties favour fewer leaves

[Paper page 19](AML_Practice_MCQs.pdf#page=19)

![Q45 — Pruning ties favour fewer leaves](assets/mcq_questions/Q45.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

B beats or ties A if `0.08+5α ≤ 0.04+9α`, giving α≥0.01; B wins that tie because it is smaller.

B must strictly beat C: `0.08+5α < 0.14+2α`, giving α<0.02. At equality C wins because it has fewer leaves.

**B wins for 0.01≤α<0.02. At α=0.02 choose C.**

</details>

### Q46 — Minimum leaf size

[Paper page 19](AML_Practice_MCQs.pdf#page=19)

![Q46 — Minimum leaf size](assets/mcq_questions/Q46.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

A is invalid: one child has only 2 rows, below 3. B weighted Gini = `3/8×4/9+5/8×12/25=0.4667`. C weighted Gini = **0.375**.

Choose **C**, giving **2 leaves** and **2 wrong predictions**. Neither four-row child can split again under min_samples_split=8.

</details>

### Q47 — Gain screen before gain ratio

[Paper page 20](AML_Practice_MCQs.pdf#page=20)

![Q47 — Gain screen before gain ratio](assets/mcq_questions/Q47.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Average gain = `(0.90+0.60+0.06)/3=0.52`. Keep A and B. Ratios: A=0.30, B=**0.40**, C=0.60.

With screening choose **B**; without screening choose **C**.

</details>

### Q48 — Recalculate weakest-link alpha

[Paper page 20](AML_Practice_MCQs.pdf#page=20)

![Q48 — Recalculate weakest-link alpha](assets/mcq_questions/Q48.png)

<details>
<summary>Show answer and explanation</summary>

**Answer A**

Initial effective α values:

- A: `(0.14−0.06)/(3−1)=0.04`.
- B: `(0.17−0.14)/(2−1)=0.03`.
- Root: `(0.50−0.20)/(5−1)=0.075`.

Prune **B first**. Total risk becomes 0.23 with 4 leaves, so root α becomes 0.09; A is still 0.04. Prune **A next**. Total risk becomes 0.31 with 2 leaves. Root α now = **(0.50−0.31)/(2−1)=0.19**.

</details>

### Q49 — Reduced-error pruning

[Paper page 21](AML_Practice_MCQs.pdf#page=21)

![Q49 — Reduced-error pruning](assets/mcq_questions/Q49.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

Original accuracy is 5/7. In L, current predictions get 2/4 correct. Replacing L by class 0 also gets 2/4: prune on the tie.

R currently gets 3/3; replacing it by class 1 gets 2/3, so keep R. Replacing the whole root by class 1 gets 4/7, below 5/7, so keep the root.

**Prune L only; final 3 leaves; accuracy 5/7.**

</details>

### Q50 — Whole-dataset impurity decrease

[Paper page 21](AML_Practice_MCQs.pdf#page=21)

![Q50 — Whole-dataset impurity decrease](assets/mcq_questions/Q50.png)

<details>
<summary>Show answer and explanation</summary>

**Answer B**

A fails min_samples_leaf because its left child has 8 rows. B's child Gini is 0.18; C's is 0.375. Parent Gini is 0.5 and n/N=40/200=0.2.

- B decrease: `0.2(0.5−0.18)=0.064` ≥ 0.05.
- C decrease: `0.2(0.5−0.375)=0.025` < 0.05.

**Only B passes; largest allowed threshold for B is 0.064**, including equality.

</details>


## Worksheet 18

**Bagging, voting and Random Forest** · [Worksheet](../02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest_Filled.pdf)

No dedicated MCQ in this paper.


## Worksheet 19

**Gradient boosting** · [Worksheet](../02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_19_Ensemble_Learning_Part_2_Boosting_Filled.pdf)

No dedicated MCQ in this paper.


## Worksheet 20

**K-Means and silhouette** · [Worksheet](../02_Worksheets/Worksheet_20_KMeans_Clustering.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_20_KMeans_Clustering_Filled.pdf)

No dedicated MCQ in this paper.


## Worksheet 21

**DBSCAN and soft clustering** · [Worksheet](../02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf) · [Filled copy](../02_Worksheets/Filled/Worksheet_21_DBSCAN_and_Introduction_to_GMM_Filled.pdf)

No dedicated MCQ in this paper.
