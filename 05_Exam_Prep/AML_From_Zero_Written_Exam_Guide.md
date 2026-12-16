# AML from zero — written exam study guide

Start with Lessons 00–02, then work through the topics in blocks. Read the explanation, cover the answers, and work the questions on paper. Use the existing banks for a second pass. **Q** and **N** references point to the [subjective and numerical solutions](AML_Practice_Subjective_Solutions.md). **Past** references point to the [Mid-Semester quiz](Past_Assessments/Mid_Sem_2026_Quiz_Solutions.md) or [Contest 1](Past_Assessments/Contest_01_2026_Quiz_Solutions.md). The drills below are new unless labeled Past. The [MCQ bank](AML_Practice_MCQs.pdf) and [answer explanations](AML_Practice_MCQs_Solutions.md) provide additional objective practice. Use the conceptual and mathematical items for this paper.

## The three-hour paper

| Section | Type | Offered | Attempt | Marks |
|---|---|---:|---:|---:|
| A | MCQ | 25 | 20 | 40 |
| B | True/False | 7 | 5 | 10 |
| C | Match the following | 3 | 2 | 10 |
| D | Very short answer | 7 | 5 | 15 |
| E | Numerical | 5 | 3 | 15 |
| F | Derivation | 3 | 2 | 10 |

The [official pattern and syllabus](AML_End_Sem_Pattern_and_Syllabus.pdf) specifies pen and paper, calculators allowed, and rough work on the back of the answer sheet. Only the first required number of answers in each section count. The six sections above are the published format. Fill-ins below are memory practice. The [course announcement](endsem.txt) gives more weight to post-mid-semester material. The [filled worksheets](../02_Worksheets/Filled/) cover 00–21, with 00 serving as background for the 21 listed syllabus topics.

For a three-mark answer, give a definition, explain the mechanism, and add an example or consequence. For a numerical, write the formula, substitute, and interpret the result. For a derivation, name your assumptions, write the starting expression, and show each transformation. A practice time split is 10 minutes to scan, 55 for A–C, 30 for D, 45 for E, 30 for F, and 10 to check.

## 00–02 · Foundations and the ML lifecycle

**00 · Foundations.** A feature is an input column, such as study hours. A target is the answer to predict, such as a score. A model learns a rule from examples. Supervised learning has targets, unsupervised learning looks for structure without supplied targets, and reinforcement learning learns actions from rewards. In supervised learning, predicting a number is regression and predicting a category is classification.

**Try.** Predict tomorrow's temperature, predict spam, and group unknown customer segments. Match each to regression, classification, or clustering.

**Answer.** Temperature → regression, spam → classification, customer groups → clustering. Past Mid-Semester Q3 also tests matching data types such as nominal, ordinal, discrete, and continuous. More practice Q1–Q2.

**01 · Problem framing, EDA, cleaning.** Define the prediction, the time it is made, the target, and how success will be measured. Exploratory data analysis (EDA) looks at distributions, relationships, and quality. A histogram shows a numeric distribution. A box plot summarizes quartiles and flags potential outliers. A scatter plot shows the relationship between two numeric features. Check missingness, duplicates, impossible values, and category imbalance. Median imputation is often useful when numeric data are skewed. Use one-hot encoding for unordered categories and preserve meaningful order for ordinal categories.

**Try.** Salaries are 20, 25, 30, 200, and missing. Fill the missing value with the median of the observed values. What plot helps you inspect the skew?

**Answer.** (25 + 30)/2 = 27.5. A histogram shows the long right tail. A box plot can also flag an unusually large value. More practice Q3–Q4 and N1.

**02 · Splits, features, training, deployment.**

```text
Available data → split first
                  ├─ Training   → fit preprocessing and model
                  ├─ Validation → compare candidates and tune settings
                  └─ Test       → estimate final performance
Deployment → monitor performance and data drift
```

Features must be available when the prediction is made. Fit imputation, scaling, PCA, and feature selection on training data, then apply the learned transformation to validation and test data. During cross-validation, fit these steps inside each training fold.

**Try.** True or false. Scaling on the whole dataset before splitting is safe if all three splits look similar.

**Answer.** False. Evaluation rows influence the learned scaling statistics. This is data leakage. Past Contest 1 Q11 asks the assertion–reason version and Q25 asks you to choose a complete preprocessing pipeline. More practice Q5–Q6.

## 03–07 · Regression, optimization, and measurement

**03 · Simple OLS.** A straight line predicts ŷ = b₀ + b₁x. A residual is actual minus predicted. Ordinary least squares minimizes the sum of squared residuals. The slope is Σ(x−x̄)(y−ȳ) / Σ(x−x̄)² and the intercept is ȳ−b₁x̄.

**Try.** Fit a line through (1, 2), (2, 4), (3, 6), then predict at x = 4.

**Answer.** x̄ = 2 and ȳ = 4, so b₁ = 4/2 = 2 and b₀ = 4−2(2) = 0. Prediction = 8. For the derivation, start with SSE = Σ(y−b₀−b₁x)². Differentiate in b₀ and set to zero to get b₀ = ȳ−b₁x̄. Differentiate in b₁ and substitute that intercept to get Σ(x−x̄)(y−ȳ) = b₁Σ(x−x̄)². Divide by the nonzero sum of squared deviations. More practice Q7 and N2.

**04 · Multiple OLS.** Predict using several features, ŷ = Xβ. Each coefficient gives the change in predicted y per unit of its feature with the other features held fixed. Include a column of ones for the intercept.

**Try.** Derive the normal equations. What happens if two feature columns are identical?

**Answer.** Expand SSE = (y−Xβ)ᵀ(y−Xβ). Its gradient is −2Xᵀy + 2XᵀXβ. Setting it to zero gives XᵀXβ = Xᵀy. With full column rank, β̂ = (XᵀX)⁻¹Xᵀy. Duplicate columns make XᵀX singular, so the inverse formula fails and the coefficient vector is no longer unique. More practice Q8 and N3.

**05 · Batch gradient descent.** A gradient points in the direction of fastest local increase. Subtract it to go downhill. For J = ‖Xβ−y‖²/(2n), the gradient is Xᵀ(Xβ−y)/n. Batch descent computes it using all training rows per update.

**Try.** For one point x = 2, y = 4, model ŷ = wx, w = 0, and step size 0.1, find the next weight using half squared loss.

**Answer.** Gradient = (wx−y)x = −8. New weight = 0−0.1(−8) = 0.8. The next prediction is 1.6. For a derivation, differentiate each half squared error by the chain rule, sum, and divide by n. More practice Q9 and N4.

**06 · SGD and mini-batches.** Batch uses the whole dataset per update. SGD uses one row. Mini-batch uses a small group. An epoch is one pass through the training dataset. Smaller groups typically give noisier gradient estimates and more frequent updates.

**Try.** With 100 rows and mini-batches of 20, match batch, SGD, and mini-batch to 1, 5, and 100 updates per epoch.

**Answer.** Batch → 1, SGD → 100, mini-batch → 5. More practice Q10 and N4.

**07 · Evaluation metrics.** For regression, MAE averages absolute errors, MSE averages squared errors, RMSE is √MSE, and R² = 1−SSE/SST. Adjusted R² accounts for the number of predictors. MAPE averages absolute percentage errors and has problems at zero actual values. For classification, precision = TP/(TP+FP) and recall = TP/(TP+FN). F1 is their harmonic mean. Macro averaging weights classes equally. Micro averaging pools counts first.

**Try.** An alarm system catches 8 real incidents, raises 2 false alarms, and misses 4 incidents. Find precision, recall and F1.

**Answer.** Precision = 8/10 = 0.80, recall = 8/12 ≈ 0.667, F1 = 2TP/(2TP+FP+FN) = 16/22 ≈ 0.727. If missed incidents are especially costly, prioritize recall while checking false alarms. More practice Q11, Q23 and N6.

## 08–13 · Generalization, features, time

**08 · Polynomial regression and OLS assumptions.** Add features like x² to fit curves. The model remains linear in its coefficients. Standard inference assumptions are linearity in parameters, independent errors, constant error variance, no perfect multicollinearity, and normal errors for usual exact small-sample tests. A funnel in residuals versus fitted values indicates nonconstant variance.

**Try.** True or false. ŷ = 3 + 2x² is nonlinear in its coefficients.

**Answer.** False. It is linear in coefficients of the transformed features 1 and x². More practice Q12–Q13.

**09 · Bias and variance.** High bias means the learner's average prediction misses the underlying pattern. High variance means the prediction changes a lot when trained on another sample. Expected test squared error at a fixed input is squared bias + variance + irreducible noise.

```text
Complexity   low             moderate           high
Bias²        high  ────────────────────────────► low
Variance     low   ────────────────────────────► high
Test error   underfit    often lowest here       overfit
```

**Try.** A model gets 99% training accuracy and 62% validation accuracy. What does that suggest? If bias is 2, variance 3 and noise variance 1, compute expected squared error.

**Answer.** The gap suggests overfitting. Error = 2²+3+1 = 8. Past Contest 1 Q3 asks you to choose the minimum of the error curve, and Q5 tests whether you square bias. More practice Q14 and N5.

**10 · Feature selection.** A filter screens features using statistics, a wrapper evaluates models on candidate subsets, and an embedded method selects features as part of training. Examples are correlation filtering, recursive feature elimination, and Lasso. Select within the training pipeline.

**Try.** Past Contest 1 Q1, paraphrased. For symmetric x values and y = x², Pearson correlation is zero. Can you conclude x is useless?

**Answer.** No. Positive and negative linear contributions cancel. x completely determines y through a nonlinear relationship. More practice Q15–Q16.

**11 · PCA.** PCA creates new perpendicular directions that capture decreasing amounts of variance. Center the data. Standardize when different scales would otherwise dominate. Compute covariance, take its eigenvectors, sort by descending eigenvalue, and project onto the leading directions.

```text
Feature 2                 •
                        •
                     •       PC1 points along the long axis ↗
                  •
               •
           └────────────────── Feature 1
```

**Try.** The covariance matrix is diagonal with entries 9 and 1. What is PC1 and how much variance does it explain?

**Answer.** The first feature axis, up to sign. It explains 9/(9+1) = 90%. Past Mid-Semester Q2 asks why unscaled salary can dominate years of experience. More practice Q17 and N7.

**12 · Regularization.** Penalize large coefficients by adding a term to the loss. Ridge uses λΣβ² and shrinks coefficients. Lasso uses λΣ|β| and can set coefficients exactly to zero. The intercept is usually left unpenalized. Compare features on compatible scales.

**Try.** For slopes 3 and −4, λ = 2, compute each penalty.

**Answer.** Ridge = 2(9+16) = 50, Lasso = 2(3+4) = 14. For a ridge derivation with objective SSE + λ‖β‖² and all listed coefficients penalized, add 2λβ to the OLS gradient, set it to zero, then obtain (XᵀX+λI)β = Xᵀy. If the intercept is present and unpenalized, replace I with a diagonal penalty matrix whose intercept entry is zero. More practice Q18 and N8.

**13 · Time series.** Order matters. Train on earlier times and evaluate on later ones. Weak stationarity means a constant mean and variance with covariance depending on lag. Differencing uses changes yₜ−yₜ₋₁. AR uses previous observations. MA in an ARIMA model uses past shocks. ACF measures correlation with lags. PACF isolates the relationship at a lag after controlling for intermediate lags.

**Try.** First-difference 10, 13, 17. If yₜ = 2 + 0.5yₜ₋₁ + εₜ and the latest y is 8, forecast the next value with expected shock zero.

**Answer.** Differences are 3 and 4. Forecast is 2+0.5(8) = 6. In ARIMA(p,d,q), p is AR order, d is differencing order, q is MA order. More practice Q19–Q20 and N9.

## 14–17 · Logistic regression and decision trees

**14 · MLE and logistic regression.** Likelihood compares parameter values for fixed observed data. For binary prediction, z = wᵀx+b and p = 1/(1+e⁻ᶻ). At z = 0, p = 0.5. Threshold the probability to get a class. A Bernoulli outcome contributes pʸ(1−p)¹⁻ʸ.

**Try.** Derive the binary cross-entropy objective and compute one example's loss for y = 1, p = 0.8.

**Answer.** Multiply the Bernoulli terms for independent observations, take logs to turn the product into a sum, then negate to turn maximization into minimization. Averaging gives −(1/n)Σ[y log p+(1−y)log(1−p)]. For the example, loss = −ln(0.8) ≈ 0.223. More practice Q21–Q22 and N10.

**15 · Logistic gradient and multiclass.** For one binary example, dL/dp = −y/p+(1−y)/(1−p), dp/dz = p(1−p), so dL/dz = p−y. Multiply by x for the weight gradient and by 1 for the bias. One-vs-rest trains a binary classifier per class. Softmax gives pᵢ = exp(zᵢ)/Σⱼ exp(zⱼ), and the loss for the observed class is −log p_true.

**Try.** For x = 2, y = 1, w = b = 0, learning rate 0.1, find both updated parameters. What does softmax give for three equal logits?

**Answer.** p = 0.5. Gradients are −1 for w and −0.5 for b. New w = 0.10, b = 0.05. Equal logits give (⅓, ⅓, ⅓). More practice Q22 and N10.

**16 · CART.** A decision tree asks a question at each internal node. CART makes binary splits. Classification commonly uses Gini = 1−Σpₖ², and regression can use squared error. Compare splits using child impurity weighted by child size.

```text
            Study hours ≥ 4?
              /         \
           yes           no
        predict pass   predict fail
```

**Try.** A node has 3 pass and 1 fail. One split produces two passes on the left and one pass/one fail on the right. Find its Gini gain.

**Answer.** Parent Gini = 1−(¾)²−(¼)² = 0.375. Left Gini = 0, right Gini = 0.5. Weighted Gini = 0.25, so the gain is 0.125. More practice Q24 and N11–N12.

**17 · ID3 and pruning.** Entropy H = −Σpₖlog₂pₖ measures class uncertainty, with 0 log 0 treated as zero. ID3 chooses the largest information gain, or parent entropy minus weighted child entropy. Classical ID3 can branch by category. Pre-pruning stops growth early. Post-pruning removes branches from a grown tree.

**Try.** A node with two pass and two fail splits into two pure children. Find information gain. Give one pre-pruning rule.

**Answer.** Parent entropy is 1 bit and weighted child entropy is 0, so gain is 1 bit. Setting a maximum depth is pre-pruning. More practice Q25 and N11–N12.

## 18–21 · Ensembles and clustering

**18 · Voting, stacking, bagging, forests.** Hard voting uses majority labels. Soft voting averages probabilities. Stacking learns a combining model, typically using out-of-fold predictions for its training inputs. Bagging trains models on bootstrap samples and aggregates. Random Forest adds random feature subsets at split time. Extra Trees also randomizes candidate split thresholds.

**Try.** Three models output positive-class probabilities 0.51, 0.52, and 0.01. Predict with hard voting and soft voting at threshold 0.5.

**Answer.** Hard voting gives positive by 2–1. Soft voting gives (0.51+0.52+0.01)/3 ≈ 0.347, so negative. More practice Q26 and N13.

**19 · Gradient boosting.** Build a prediction in stages. At each stage, fit a weak model to the negative gradient of the loss with respect to the current predictions. Under half squared loss this is the residual y−F(x). Update F_new(x) = F(x)+ηh(x). The learning rate η controls the contribution.

**Try.** True or false. Squared-loss gradient boosting trains all its trees independently. Then calculate the next prediction if F = 10, the new tree predicts a correction of 4, and η = 0.25.

**Answer.** False. Each stage uses the current ensemble. Next prediction = 10+0.25(4) = 11. More practice Q27 and N14.

**20 · K-Means and K-Means++.** Choose K, assign each point to the nearest centroid, then replace each centroid by its assigned points' mean. Repeat. It seeks a low within-cluster sum of squares. K-Means++ chooses a first seed randomly then samples later seeds with probability proportional to squared distance to the nearest chosen seed. Elbow and silhouette analysis can help choose K.

```text
  • • •              • • •
    ×                  ×        × marks a centroid
  •   •              •   •
      assign → average → repeat
```

**Try.** Points are 1, 2, 8, 9. Start with centroids 1 and 8. Give the first updated centroids and their total WCSS.

**Answer.** Assign {1,2} and {8,9}. New means are 1.5 and 8.5. WCSS = 4(0.5²) = 1. More practice Q28 and N15.

**21 · DBSCAN and GMM.** DBSCAN builds clusters from dense neighborhoods. A core point has at least MinPts points in its ε-neighborhood, counting itself under the standard convention. A border point is reachable directly from a core point but has too few neighbors to be core. An unassigned point is noise. A GMM models data as a mixture of Gaussian components and can give each point a membership probability for every component.

**Try.** If MinPts = 4 and a point has only three total points in its ε-neighborhood but lies within ε of a core point, what is it? What do GMM memberships (0.7, 0.3) mean?

**Answer.** It is a border point. The GMM assigns posterior membership probabilities of 70% and 30% to the two components. More practice Q29 and N15.

## Mixed written rehearsal

1. **MCQ.** Which change directly makes a K-Means run choose its initial centers differently? A. Gini B. K-Means++ C. Lasso D. ID3
2. **True/False.** A model with zero training error always generalizes well.
3. **Match.** PCA, Ridge, ID3, DBSCAN, gradient boosting → information gain, dense neighborhoods, L2, staged negative gradients, orthogonal components.
4. **Very short answer.** Why fit a scaler on training rows alone? Give an example of a second transformation subject to the same rule.
5. **Numerical.** At a tree node containing 6 positives and 2 negatives, a split produces children (4 positives, 0 negatives) and (2 positives, 2 negatives). Compute Gini gain.
6. **Derivation.** Start with binary cross-entropy for one example and show why the derivative with respect to the logit is p−y.

**Answers**

1. B.
2. False. A flexible model can memorize training examples and perform poorly on unseen cases.
3. PCA → orthogonal components. Ridge → L2. ID3 → information gain. DBSCAN → dense neighborhoods. Gradient boosting → staged negative gradients.
4. Fitting on all rows lets evaluation data affect the feature transformation and compromises evaluation independence. Fit imputation on training rows as well and reuse its learned statistics.
5. Parent Gini is 1−(6/8)²−(2/8)² = 0.375. The equally sized children's impurities are 0 and 0.5, giving weighted impurity 0.25 and gain 0.125.
6. From L = −y ln p−(1−y)ln(1−p), compute dL/dp = −y/p+(1−y)/(1−p). Multiply by dp/dz = p(1−p). This gives −y(1−p)+(1−y)p = p−y.
