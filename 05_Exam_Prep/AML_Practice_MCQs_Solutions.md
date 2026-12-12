# AML Practice MCQs — Easy Solutions

Companion to `AML_Practice_MCQs.pdf`. All 50 questions are answered in the original order. Log means natural log. SSE means sum of squared errors. Read the reasoning, not just the option.

## Quick answer key

| Questions | Answers in order |
|---|---|
| 1–10 | A, A, D, D, A, A, B, D, D, D |
| 11–20 | C, B, D, C, C, D, C, C, D, B |
| 21–30 | A, C, D, B, B, A, D, A, B, A |
| 31–40 | C, C, B, B, C, C, B, B, A, D |
| 41–50 | A, C, D, C, A, B, A, A, B, B |

## Q1 — Fair testing: A (I and IV)

Keep every visit and scan copy of the same patient in one fold. Otherwise the model may recognise the patient instead of generalising to a new patient. Make augmented copies only inside training. Fit imputation on training only. A discharge note is unavailable at diagnosis time, so it leaks future information even if patients are separated.

## Q2 — Imputation and scaling: A

Training medians are `(2, 5)`. After filling missing entries, the columns are `[0,2,2,4]` and `[1,5,5,9]`.

- Training means: `(2,5)`.
- Population standard deviations: `(√2, √8)`.
- Filled test rows: `(6,5)` and `(2,13)`.
- Scaled rows: `(2√2,0)` and `(0,2√2)`.

Apply `1 + z1 − 2z2`: **[3.828, −4.657]**. Reuse training statistics on test data.

## Q3 — Unknown category: D

With all category columns, let the intercept be `a`. Exact fitting requires category coefficients `(1−a,2−a,3−a)`. The squared coefficient norm is `a²+(1−a)²+(2−a)²+(3−a)²`. Its derivative is `8a−12`, so the minimum-norm intercept is **1.5**.

An unknown category has all zeros, hence predicts the intercept. Dropping blue instead gives intercept **1**, green coefficient 1 and red coefficient 2. Thus **full: 1.5; dropped: 1.0; both training SSE = 0**.

## Q4 — Changing population mix: D

`Accuracy_A = 0.95q + 0.55(1−q) = 0.55 + 0.40q`.

A beats B when `0.55+0.40q > 0.75`, giving **q > 1/2**. Now q = 0.2, so accuracies are **(0.63, 0.75)**. Good within-group results do not guarantee good results under a different group mix.

## Q5 — Cost under a flagging limit: A

| Policy | Flagged = detected + false alarms | Cost = 8 × missed + false alarms |
|---|---:|---:|
| A | 190 | 8(10)+100 = 180 |
| B | 80 | 8(40)+20 = 340 |
| C | 120 | 8(25)+45 = 245 |

The A/B mixture flags `80+110q ≤ 150`, so `q ≤ 7/11`. Cost is `340−160q`, which falls as q rises. Choose **q = 7/11**, giving **238.18**, below C's 245. A alone violates the limit.

## Q6 — Reusing the training mean: A

Training means: μ = 2 and a = 4. Slope `b = 6/2 = 3`.

Bad function uses new-batch mean 5: `4+3([4,6]−5) = [1,7]`.

Correct function uses training mean 2: `4+3([4,6]−2) = [10,16]`.

A row's prediction should not change merely because another test row enters its batch.

## Q7 — Non-unique coefficients: B

In training, the third column is twice the second. All best fits satisfy `β0 = 1` and `β1+2β2 = 1`.

For u: `1+4β1+8β2 = 1+4(β1+2β2) = 5`, always.

For v: `1+4β1+7β2 = 5−β2`, which varies. **u predicts 5 uniquely; v can vary.**

## Q8 — Broadcasting trap: D

Predictions have shape `(3,)`, but y has shape `(3,1)`. Subtraction broadcasts to:

```text
r = [[ 0, 1, 2],
     [-1, 0, 1],
     [-3,-2,-1]]
```

Squared entries sum to 21, so the shown mean is **21/9 = 7/3**. Correct aligned residuals are `[0,0,−1]`, giving **MSE = 1/3**. Shape of r: **(3,3)**.

## Q9 — Sequential versus simultaneous updates: D

Initial residuals are `[−1,−1]`, so the full gradient is `(−1,−1.5)`.

Simultaneous update: `(1,−1)−0.2(−1,−1.5) = (1.20,−0.70)`.

The loop first changes the intercept to 1.2. Residuals become `[−0.8,−0.8]`; the slope gradient is now −1.2. Loop result: **(1.20,−0.76)**.

## Q10 — Fixed-rate SGD depends on order: D

Each row update is `θ_new = 0.75θ + 0.25y`.

- Run 1, [3,−1]: epoch map `θ_new = 9θ/16 + 5/16`. Fixed point: **5/7**.
- Run 2, [−1,3]: epoch map `θ_new = 9θ/16 + 9/16`. Fixed point: **9/7**.
- Mean-gradient run: target mean is 1, and θ starts at 1, so it stays **1**.

The SGD values are epoch-end limits; there is still movement within each epoch.

## Q11 — Short last batch: C

After the first two batches, θ is `0 → 0.5 → 1.25`.

Shown code: last gradient `(1.25−10)/2 = −4.375`; final θ = **3.4375**.

Correct code: last batch contains one row, so gradient `1.25−10 = −8.75`; final θ = **5.6250**.

## Q12 — Learning-rate stability: B

`J = (θ1²+9θ2²)/2`; gradient `(θ1,9θ2)`. Each update multiplies coordinates by `(1−α,1−9α)`.

- α = 0.20: after two updates θ = `(0.64,0.64)`. Loss = `10(0.64²)/2 = 2.048`.
- α = 0.25: after two updates θ = `(0.5625,1.5625)`. Loss = `(0.5625²+9×1.5625²)/2 = 11.145`.

Convergence from every starting vector requires both factors to have absolute value below 1. Thus `0<α<2/9`. **Only 0.20 converges**; at 0.25 the second coordinate grows in magnitude.

## Q13 — Ridge step with an unpenalised intercept: D

`J = ||Xβ−y||²/(2n) + (λ/2)β1²`, n = 2, λ = 0.5.

At β = (1,1), predictions `[1,3]`, residuals `[−1,−1]`.

Data gradient = `(−1,−1)`; penalty gradient = `(0,0.5)`. Total = `(−1,−0.5)`.

New β = **(1.2,1.1)**. New residuals `[−0.8,−0.6]`.

`J = (0.64+0.36)/4 + 0.25(1.1²) = 0.25+0.3025 = 0.5525`.

## Q14 — Comparing MAE, RMSE and MAPE: C

For A: `MAE=k/4`, `RMSE=k/2`, `MAPE=100k/32`.

For B: every absolute error is 3, so MAE = RMSE = 3. MAPE = `100×3(1+1/2+1/4+1/8)/4 = 140.625%`.

A has lower MAE if k<12; lower MAPE if k<45. B has lower RMSE if k>6. Intersection: **6<k<12**.

## Q15 — R² versus adjusted R²: C (I and III)

Training R²: A = `1−18/60 = 0.700`; B = `1−16/60 = 0.7333`.

Adjusted R² = `1−[SSE/(n−p−1)]/[SST/(n−1)]`.

- A: `1−(18/9)/(60/11) = 0.6333`.
- B: `1−(16/8)/(60/11) = 0.6333`.

Adjusted values tie, so II and IV are false. Validation R²: A = **0.50**, B = **0.40**.

## Q16 — Fold average versus pooled metric: D

Fold RMSEs are 1 and 2, so their equal-weight mean is **1.500**.

Pooled SSE = `2×1 + 8×4 = 34`; RMSE = `√(34/10) = 1.844`.

Pooled target mean = 8. Pooled SST = `81+49+4×0+4×16 = 194`. R² = `1−34/194 = 0.825`.

## Q17 — Bias, variance and noise: C

Expected test squared error = bias² + model variance + noise variance.

A: mean prediction 3, bias 0, variance `(4+0+4)/3=8/3`. Total **14/3**.

B: prediction 2, bias −1, variance 0. Total **1+2=3**. Prefer **B**.

## Q18 — Squares cannot represent XOR: C

For binary inputs, a²=a and b²=b. A therefore has only three independent columns: intercept, a, b. **Rank = 3**.

Best additive fit predicts 0.5 everywhere, giving SSE `4×0.5²=1`. Adding ab allows exact XOR: `y=a+b−2ab`. Thus **SSE A = 1; SSE B = 0**.

## Q19 — One-standard-error rule: D

Means for degrees 1,2,5,10 are 4.30,4.10,4.00,4.05. Degree 5 has the best mean.

Its sample SD = `√(0.40/3)=0.365148`; SE = SD/√4 = **0.182574**.

Correct cutoff = **4.183**; smallest qualifying degree = **2**. Bug cutoff = 4.365, so it chooses **degree 1**.

## Q20 — What zero gradients establish: B

Residuals are `[1,−1,−1,1]`. Their sum is 0; `Σx_i e_i = −2+1−1+2 = 0`.

SSE derivatives are `−2Σe_i` and `−2Σx_i e_i`, both zero. This does not rule out curvature or prove independence. Only **I and II** hold.

## Q21 — Greedy feature selection: A

Forward selection first picks C (0.60). Adding A or B gives 0.60 again, so it stops at **{C}**.

Exhaustive search sees score 1.00 for {A,B} and {A,B,C}; the fewer-feature tie rule chooses **{A,B}**.

## Q22 — Variance depends on units: C

Feature variances are 2, 2.8 and 0.16. F3 fails the original variance threshold. F1 has zero correlation with y; F2 is y itself. Original selection: **{F2}**.

Multiplying F3 by 10 raises its variance to 16, while its correlation with y stays `1/√2.8 ≈ 0.598`. Rescaled selection: **{F2,F3}**.

## Q23 — L1 need not have a unique sparse solution: D

Under β1+β2=2, L2 is `β1²+(2−β1)²`, uniquely minimised at **(1,1)**.

L1 satisfies `|β1|+|β2|≥|β1+β2|=2`. Equality holds for **every (t,2−t), 0≤t≤2**. Thus L1 has multiple minimisers, including sparse endpoints and non-sparse interior points.

## Q24 — Keeping the wrong eigenvector: B

`eigh` sorts eigenvalues in ascending order. `V[:,:1]` selects the zero-variance direction `(1,−1)/√2`, perpendicular to all rows.

All scores and reconstructions are zero. Variance retained = **0%**. SSE = `8+2+2+8 = 20`.

## Q25 — Centre before projection: B

Covariance `[[3,1],[1,3]]` has largest eigenvalue 4 and PC1 `(1,1)/√2`. Mean μ=(1,2).

Centred x = `(3,2)−(1,2)=(2,0)`. Score = **√2**.

Reconstruction = `μ + √2(1,1)/√2 = (2,3)`. Squared error = `1²+(−1)² = 2`.

## Q26 — High input variance is not enough: A

PCA keeps X1, retaining **100/101** of input variance. Best prediction from X1 is X1. The lost target term is 10X2, whose variance is `10²×1 = 100`. Minimum prediction MSE = **100**.

## Q27 — Equal eigenvalues: D (I and III)

The covariance is proportional to the identity, so every unit direction retains the same maximum one-component variance. PC1 is not unique.

Total squared distance from the origin is 16. Either projection retains 8 and loses 8, giving **SSE=8**. Pairwise projected distances need not match: (2,0) and (−2,0) are distance 4 under u and 2√2 under v.

## Q28 — Soft thresholding: A

Data loss = `(5/2)(w−2)²`.

L1 optimum = `max(10−λ,0)/5`: λ=6 gives **4/5**; λ=12 gives **0**.

L2 uses penalty `(λ/2)w²`. Derivative `5(w−2)+λw=0`, so w=`10/(5+λ)`. At λ=6: **10/11**.

## Q29 — Rescaling the penalty: B

Since w′=w/10, its square is w²/100 and its absolute value is |w|/10. To preserve the objective for every w, use **L2 λ′=100λ; L1 λ′=10λ**.

## Q30 — Undo lag-two differencing: A

Differences d2,d3,d4,d5 are **3,4,5,3**. AR fitting pairs are (3,4),(4,5),(5,3).

Both means are 4. Slope `φ=−1/2`; intercept `c=4−(−1/2)4=6`.

`d6=6−0.5(3)=4.5`. Undo differencing with y4, not y5: **y6=y4+d6=18+4.5=22.5**.

## Q31 — MA forecasts: C

`y_t=20+ε_t+0.5ε_(t−1)`. Unknown future shocks have conditional mean zero.

Forecast t+1: `20+0.5(4)=22`; t+2: **20**.

Errors are ε_(t+1) and `ε_(t+2)+0.5ε_(t+1)`. MSEs = **4** and **4+0.25×4=5**.

## Q32 — AR(2) forecast uncertainty: C

`y_s=5+0.5y_(s−1)+0.25y_(s−2)+ε_s`.

Forecasts: `5+0.5(20)+0.25(12)=18`; next `5+0.5(18)+0.25(20)=19`; next `5+0.5(19)+0.25(18)=19`.

Three-step forecast error = `ε_(t+3)+0.5ε_(t+2)+0.5ε_(t+1)`. Independence gives MSE = **4(1+0.25+0.25)=6**.

## Q33 — Second lag adds no information: B

Solve `[[1,0.8],[0.8,1]]β=[0.8,0.64]`. Solution: **β=(0.8,0)**; intercept 0.

Minimum MSE = `Var(Y)−Cov(Y,L)β = 1−0.8² = 0.36`. Lag 1 alone already achieves this, so **no improvement**.

## Q34 — Causal time features: B

The shown rolling slice includes y[t] and y[t+1], unavailable at prediction time. `y[t−3:t]` uses only the three previous days. Thus **I and II** hold.

Earlier validation actuals are allowed by this explicitly stated one-day-ahead protocol. Computing causal lags before splitting does not itself cause leakage.

## Q35 — Normal MLE: C

Mean = **6**. Squared deviations sum to `16+4+4+0+64=88`. MLE variance divides by n, giving **88/5=17.6**, not the unbiased sample variance 22.

`J(6,22)−J(6,17.6) = (5/2)log(22/17.6)+(88/2)(1/22−1/17.6) = 0.058`.

## Q36 — Likelihood versus accuracy: C

Likelihood A = `0.9×0.6×0.6=0.324`; B = `0.8×0.8×0.6=0.384`. **B has higher likelihood**.

Both classify all three correctly, so accuracies tie at 100%. B's intercept gradient = `[(0.8−1)+(0.2−0)+(0.6−1)]/3 = −0.4/3`. Gradient descent subtracts it, so the **intercept increases**.

## Q37 — Logistic gradient update: B

`p−y=[−1/3,1/2,−2/3]`. Mean gradient `Xᵀ(p−y)/3 = (−1/6,1/9,1/6)`.

Change in β = `−0.6g = (0.1,−1/15,−0.1)`, printed as **[0.100, −0.067, −0.100]**.

## Q38 — Threshold chosen by cost: B

| Threshold | FP | FN | Cost = 2FP+5FN | Correct |
|---|---:|---:|---:|---:|
| 0.25 | 2 | 0 | **4** | **4** |
| 0.50 | 1 | 1 | 7 | 4 |
| 0.75 | 0 | 2 | 10 | 4 |

Choose **0.25**, even though all three thresholds have the same accuracy.

## Q39 — Nonlinear score and odds: A

`z(x)=−log3+(log2)x+(log2)x²`.

At x=1, z=log(4/3), odds=4/3 and **p=4/7**.

`z(2)−z(1)=(6−2)log2=log16`, so odds multiply by **16**. A coefficient alone is not a constant per-unit odds ratio when x also appears squared.

## Q40 — Stable BCE: D

Clipping gives `−log(10⁻⁶)=13.816` per row. Stable score-based BCE gives **1000** per row. The original-loss gradient is mean `(p−y)x = mean(1000,1000)=1000`.

Printed result: **13.816; 1000.000; 1000.000**. The requested gradient is for the original loss, not differentiation through clipping.

## Q41 — Stable softmax: A

Subtracting 1002 gives scores [−2,−1,0]. Exponentiate and normalise:

**p=[0.090,0.245,0.665]**. True class is 0, so loss = `−log(p0) = 2.408`.

## Q42 — Classification-tree tie: C

Weighted Ginis at thresholds 1.5,2.5,3.5,4.5,5.5 are **0.400,0.250,0.444,0.250,0.400**.

The tie rule chooses **2.5**. Left leaf predicts 0; right leaf predicts 1. Only **x=4** is wrong.

## Q43 — Regression-tree second split: D

Root child SSEs for thresholds 1.5,2.5,3.5,4.5,5.5 are **100.8,72,24,45,43.2**. Choose **3.5**.

Right targets [6,6,12] have mean 8 and SSE 24. A further split at 5.5 separates [6,6] from [12], reducing SSE to zero. **Prediction at x=4.8 is 6**.

## Q44 — Weight child entropy correctly: C

Correct gain A = `1−(2/12×0+10/12×0.970951)=0.191`.

Correct gain B = `1−0.650022=0.350`. Thus **B wins**.

Bug gain A = `1−(0+0.970951)/2=0.515`; B remains 0.350. Thus the **bug picks A**.

## Q45 — Pruning ties favour fewer leaves: A

B beats or ties A if `0.08+5α ≤ 0.04+9α`, giving α≥0.01; B wins that tie because it is smaller.

B must strictly beat C: `0.08+5α < 0.14+2α`, giving α<0.02. At equality C wins because it has fewer leaves.

**B wins for 0.01≤α<0.02. At α=0.02 choose C.**

## Q46 — Minimum leaf size: B

A is invalid: one child has only 2 rows, below 3. B weighted Gini = `3/8×4/9+5/8×12/25=0.4667`. C weighted Gini = **0.375**.

Choose **C**, giving **2 leaves** and **2 wrong predictions**. Neither four-row child can split again under min_samples_split=8.

## Q47 — Gain screen before gain ratio: A

Average gain = `(0.90+0.60+0.06)/3=0.52`. Keep A and B. Ratios: A=0.30, B=**0.40**, C=0.60.

With screening choose **B**; without screening choose **C**.

## Q48 — Recalculate weakest-link alpha: A

Initial effective α values:

- A: `(0.14−0.06)/(3−1)=0.04`.
- B: `(0.17−0.14)/(2−1)=0.03`.
- Root: `(0.50−0.20)/(5−1)=0.075`.

Prune **B first**. Total risk becomes 0.23 with 4 leaves, so root α becomes 0.09; A is still 0.04. Prune **A next**. Total risk becomes 0.31 with 2 leaves. Root α now = **(0.50−0.31)/(2−1)=0.19**.

## Q49 — Reduced-error pruning: B

Original accuracy is 5/7. In L, current predictions get 2/4 correct. Replacing L by class 0 also gets 2/4: prune on the tie.

R currently gets 3/3; replacing it by class 1 gets 2/3, so keep R. Replacing the whole root by class 1 gets 4/7, below 5/7, so keep the root.

**Prune L only; final 3 leaves; accuracy 5/7.**

## Q50 — Whole-dataset impurity decrease: B

A fails min_samples_leaf because its left child has 8 rows. B's child Gini is 0.18; C's is 0.375. Parent Gini is 0.5 and n/N=40/200=0.2.

- B decrease: `0.2(0.5−0.18)=0.064` ≥ 0.05.
- C decrease: `0.2(0.5−0.375)=0.025` < 0.05.

**Only B passes; largest allowed threshold for B is 0.064**, including equality.
