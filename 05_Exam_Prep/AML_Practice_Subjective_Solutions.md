# AML Subjective Practice — Easy Answers and Worked Numericals

Companion to `AML_Practice_Subjective.pdf`. Covers **Q1–Q29, every subpart, and N1–N15**. Each original question, including its tables and figures, appears first, followed by its answer. Numbering matches the original paper. Answers are written so you can understand them and then reproduce the main points in a written exam.

**Notation:** n = rows, p = input features, ŷ = prediction, e = y−ŷ, SSE/RSS = sum of squared residuals. Use natural logs except entropy/information gain, which use log₂. Unless stated otherwise, the intercept is not penalised. Different loss normalisations change the numerical meaning of λ; the convention is stated where needed.

## Q1 — What machine learning means

### Question

![Q1 original question](assets/subjective_questions/Q1_1.png)

### Answer

**(a)** Traditional programming uses rules written by a programmer to transform inputs into outputs. A spam rule such as “contains FREE” misses “FR33” unless someone adds another rule. Spammers can keep inventing variations. ML learns patterns from examples, though it can also fail on unfamiliar patterns.

**(b)** Traditional: **Data + Rules → Outputs**. ML training: **Data + Known outputs → Learned model/rules**. At prediction time: new data + learned model → predictions.

**(c)** The relationship is **AI ⊃ ML ⊃ DL**. A rule-based chess/search system can be AI without ML. Every DL model is an ML model.

**(d)** “Deep” means many successive representation-learning layers. Early image layers can learn edges, later ones shapes and objects; audio layers can learn sound patterns. This reduces the need to hand-design all features, but usually needs more data and computation.

**(e)** Labelled data has inputs and correct targets, such as an X-ray plus a diagnosis. Unlabelled data has inputs only. Labels cost expert time, money and quality checks.

**(f)** Search: route finding; LLMs: a writing assistant; robotics: a warehouse robot; NLP: translating a message; computer vision: face unlock. These areas overlap.

## Q2 — Learning paradigms

### Question

![Q2 original question](assets/subjective_questions/Q2_1.png)

### Answer

**(a)** Supervised: learn input-to-target relationships from labelled examples. Unsupervised: discover structure without supplied target labels. Semi-supervised: combine a small labelled set with a larger unlabelled set. Reinforcement learning (RL): learn actions through interaction and rewards.

**(b)** Grouping similar faces without names is unsupervised clustering. Once you name a person, spreading that name to matching photos is label propagation/semi-supervised use of the grouping.

**(c)** Agent = drone; environment = warehouse; actions = move, turn, pick or deliver; reward = successful safe delivery, with penalties for collisions/delay.

**(d)**

| Scenario | Paradigm | Core task |
|---|---|---|
| Tomorrow's temperature | Supervised | Regression |
| Cat/dog/fox image | Supervised | Classification |
| Untagged customer groups | Unsupervised | Clustering |
| 500 labelled out of 1 million X-rays | Semi-supervised | Usually classification, depending on the labels |
| Self-play chess bot | Reinforcement | None of the three; sequential action selection |
| Surge-price multiplier | Supervised if learning historical target multipliers | Regression |

Surge pricing can instead be an RL/control problem if prices are actions optimised using demand/revenue rewards. The scenario alone does not uniquely specify its learning setup.

**(e)** Regression: linear regression, regression tree. Classification: logistic regression, classification tree. Clustering: K-Means, DBSCAN.

## Q3 — Problem framing and EDA

### Question

![Q3 original question](assets/subjective_questions/Q3_1.png)

### Answer

**(a)** Example: “At the start of each month, predict whether an active customer will cancel within 30 days, using only information already available.” Blueprint: define the problem; set measurable goals (e.g. recall at an affordable contact budget); check data/technical feasibility; identify constraints (latency, privacy, cost); identify stakeholders (customers, retention team, engineering).

**(b)** Structured: customer SQL table. Unstructured: image or free text. Semi-structured: JSON event. Time series: daily sales. Sources: internal data warehouse; public dataset repository; weather API; permitted website scraping; expert manual image labels.

**(c)** ZIP code: nominal, even if written as digits. Items bought: discrete count. Stars 1–5: ordinal. Purchase amount: usually treated as continuous in modelling, although currency has discrete smallest units.

**(d)** Six EDA goals: understand distributions; find missing values; identify outliers; detect errors/duplicates; explore feature/target relationships; discover class imbalance and correlated features. Univariate = one variable (histogram, box plot, category bar chart). Bivariate = two (scatter plot or grouped box plot). Multivariate = several (correlation heatmap or pair plots).

**(e)** Right skew has a long right tail, typically **mode < median < mean**. Left skew has a long left tail, typically **mean < median < mode**. These are common shapes, not universal mathematical rules. Positive correlation: variables tend to rise together; negative: one tends to fall as the other rises; zero Pearson correlation: no linear association, though a nonlinear relationship may remain.

```text
Right skew:  peak /\____→ long tail
Left skew:   long tail ←____/\ peak
```

## Q4 — Cleaning, scaling and encoding

### Question

![Q4 original question](assets/subjective_questions/Q4_1.png)

### Answer

**(a)** Delete missing rows when few are affected and deletion is unlikely to introduce bias or remove important groups. Danger: lost information and biased representation. For a skewed numeric column use the training median; for categories use the training mode or an explicit Missing category.

**(b)** Convert kg/lb to one unit; map spelling variants to one validated location code; remove genuine duplicate records while keeping legitimate repeated events; map Yes/Y/True/1 to one consistent label.

**(c)** KNN and K-Means use distances, so large-scale features can dominate. Scaling improves gradient-descent conditioning and convergence. Ordinary axis-aligned trees compare one feature to a threshold, so positive unit changes preserve possible splits.

**(d)**

| Scaler | Formula | Range | Outliers | Suitable use |
|---|---|---|---|---|
| Min-Max | (x−min)/(max−min) | Training values [0,1] | Sensitive | Bounded features, no major outliers |
| Z-score | (x−μ)/σ | No fixed bounds | Sensitive mean/SD | Features needing comparable scale |
| Max-Abs | x/max\|x\| | Training values [−1,1] | Sensitive | Sparse data; zero remains zero |
| Robust | (x−median)/IQR | No fixed bounds | More resistant | Outlier-heavy numeric data |

Fit statistics only on training. New values can exceed the Min-Max or Max-Abs training range. Constant columns require special handling because a denominator can be zero.

**(e)** Arbitrary codes create a false order and distance: a linear model treats Blue=2 as “twice” Green=1. Use ordinal encoding for genuinely ordered categories, integer codes for class labels, or categorical-aware algorithms that do not treat codes as ordered numeric quantities.

**(f)** With one-hot columns [Blue,Red,Green]: Red=(0,1,0), Blue=(1,0,0), Green=(0,0,1), Red=(0,1,0). With binary codes Blue=1, Red=2, Green=3: Red=10, Blue=01, Green=11, Red=10. For 1,000 categories: **1,000 one-hot columns** (999 if dropping a reference); **10 binary columns**, since 2¹⁰≥1000. Ordinal encoding suits Low<Medium<High.

## Q5 — Splits and modelling choices

### Question

![Q5 original question](assets/subjective_questions/Q5_1.png)

### Answer

**(a)** Training = homework; validation = practice exam; test = final exam. Repeated test-driven choices turn the test set into another validation set, making its score optimistic. Keep it locked for final evaluation.

**(b)** Full-data scaling lets test/validation distributions affect training preprocessing. Correct order: split → fit preprocessing on training → transform validation/test using those fitted statistics → train/tune → final test. In cross-validation, fit preprocessing separately inside each training fold.

**(c)** Feature creation makes useful new inputs. An interaction is a combination such as Rainfall×Sunlight_Hours. **The paper does not supply a formula or inputs for its land-price Water_Availability_Index, and the local notes instead name Water_Sun_Index = Rainfall×Sunlight_Hours.** An illustrative water-availability feature is Rainfall/(Distance_to_water+ε), but this is an example, not a recoverable official formula. Filter selection uses statistics independently of a fitted predictor; embedded selection happens during fitting, e.g. Lasso.

**(d)** A baseline is a simple reference to beat. Regression: predict the training mean. Classification: predict the training majority class.

**(e)** Compare relevant errors, explanation needs, calibration, clinical usefulness, training/inference cost and scalability. An 85% explainable model may be preferable when explanations are essential, but 92% may be valuable if it reduces critical errors and can be safely validated. Accuracy alone cannot settle the choice.

**(f)** Parameters: regression weights, intercept, learned tree thresholds. Hyperparameters: learning rate, max_depth, n_estimators, k in KNN.

## Q6 — Training to deployment

### Question

![Q6 original question](assets/subjective_questions/Q6_1.png)

### Answer

**(a)** Parameters are w0,w1,w2. `MSE=(1/n)Σ(y_i−ŷ_i)²`. In the foggy-mountain picture, the gradient indicates the steepest local rise; move in the opposite direction. Convergence means updates/loss improvements become small near an optimum; it does not always guarantee the global optimum.

**(b)** MAE=5.2 means predictions are wrong by 5.2 target units on average. RMSE squares errors before averaging, so large misses matter more. R² compares SSE with the mean-only baseline SST. Translate metrics to business effects, such as cost per missed cancellation, before deciding whether a model is useful.

**(c)** Serialization saves a model's state for later reuse. `.pkl` commonly stores Python objects and is Python/library dependent; `.h5` is a hierarchical numeric format often used for model weights or older Keras models. Loading an untrusted pickle can execute arbitrary code.

**(d)** API deployment exposes predictions through requests; cloud describes where computation runs; edge runs on the device. They can overlap: a cloud-hosted API is common. Batch inference: nightly risk scores for all customers. Real-time: score one card transaction immediately.

**(e)** A pre-2020 airline model can fail after pandemic restrictions change demand. Drift means the input distribution and/or input-target relationship changes. Periodic retraining uses a timetable; triggered retraining responds to measured drift/performance changes. Prometheus can monitor operational metrics, and MLflow can track model runs/versions and logged performance; appropriate data/label pipelines are still needed.

**(f)** Frame problem → collect/label → EDA/clean → split → fit training preprocessing/features → train → validate/tune → final test → deploy → monitor/retrain. The sequence in the paper contains **more than two issues**: scaling before splitting leaks data; validation is reported as final evaluation without a held-out test; “deploy and stop” omits monitoring/retraining.

## Q7 — Simple OLS derivation

### Question

![Q7 original question](assets/subjective_questions/Q7_1.png)

### Answer

**(a)** `ŷ=mx+c`, residual `e_i=y_i−(mx_i+c)`. Any real pair (m,c) defines a candidate line, giving infinitely many lines.

**(b)** Sum = 10+5+4−10−3−6 = **0**. Positive and negative mistakes cancel even when predictions are poor.

**(c)**

| e | \|e\| | e² | d(e²)/de |
|---|---:|---:|---:|
| 1 | 1 | 1 | 2 |
| 2 | 2 | 4 | 4 |
| 10 | 10 | 100 | 20 |

Absolute loss grows linearly; squared loss grows quadratically. Therefore a very large error influences squared loss much more.

**(d)** Absolute loss is not differentiable at zero and does not give the usual smooth normal-equation derivation. It can still be optimised using other methods. Closed-form: a direct formula; iterative: repeatedly improve an estimate.

**(e)** Minimise `S=Σ(y_i−mx_i−c)²`.

1. `∂S/∂c=−2Σ(y_i−mx_i−c)=0` ⇒ **c=ȳ−m x̄**.
2. `∂S/∂m=−2Σx_i(y_i−mx_i−c)=0`.
3. Substitute c, centre the variables, and rearrange: `mΣ(x_i−x̄)²=Σ(x_i−x̄)(y_i−ȳ)`.
4. Hence **m=Sxy/Sxx**.

The Hessian is 2XᵀX, positive semidefinite because `vᵀXᵀXv=||Xv||²≥0`. Therefore the loss is convex. Slope is not identifiable if Sxx=0, meaning every x is equal.

## Q8 — Multiple linear regression

### Question

![Q8 original question](assets/subjective_questions/Q8_1.png)

### Answer

**(a)** X has shape n×(p+1), θ has shape (p+1)×1, and ŷ has shape n×1. The ones column multiplies the intercept. With 200 rows and 5 features: **X 200×6; θ 6×1; ŷ 200×1**.

**(b)** A vector dot product sums matching entry products, so `eᵀe=Σe_i²`. Expand:

`(y−Xθ)ᵀ(y−Xθ)=yᵀy−yᵀXθ−θᵀXᵀy+θᵀXᵀXθ`.

The two middle terms are equal scalars, giving `yᵀy−2θᵀXᵀy+θᵀXᵀXθ`.

**(c)** Componentwise: a constant has derivative 0; `∂Σa_iθ_i/∂θ_j=a_j`; differentiating `Σ_iΣ_j θ_i A_ij θ_j` gives `(A+Aᵀ)θ`, equal to 2Aθ for symmetric A. Also `(XᵀX)ᵀ=XᵀX`.

**(d)** Set gradient `−2Xᵀy+2XᵀXθ=0`. Thus `XᵀXθ=Xᵀy`, and **θ̂=(XᵀX)⁻¹Xᵀy** when columns are independent. Perfect collinearity or more columns than independent rows makes the inverse fail. Use QR/SVD/pseudoinverse or regularisation as appropriate.

**(e)** Gauss–Jordan has k pivot stages, each updating roughly k² entries, so O(k³). At k≈10,000 this is about 10¹²-scale arithmetic and O(k²) memory; forming XᵀX adds cost and can worsen conditioning. Iterative or numerically stable specialised solvers are often preferable.

## Q9 — Batch gradient descent

### Question

![Q9 original question](assets/subjective_questions/Q9_1.png)

### Answer

**(a)** For a small move δ, `J(θ+δ)≈J(θ)+∇Jᵀδ`. Taking δ=−α∇J changes it by approximately `−α||∇J||²`. Update **θ←θ−α∇J**. Simultaneous means all new coordinates use the same old θ.

**(b)** `J=(1/m)(Xθ−y)ᵀ(Xθ−y)` gives **∇J=(2/m)Xᵀ(Xθ−y)**. “Batch” uses every training row per update.

**(c)** At zero weights, residuals are [−35,−55,−70].

`Σr=−160; Σ(hours×r)=−710; Σ(attendance×r)=−12800`.

Gradient = **(−106.6667,−473.3333,−8533.3333)**. With α=0.0001, new **θ=(0.010667,0.047333,0.853333)**. Attendance's large units create the largest gradient component. This is not proof it is the most important feature.

**(d)** Small α: slow descent. Large α: overshooting, oscillation or divergence. Suitable α: stable, faster decrease. For f=θ², `θ_next=(1−2α)θ`. At α=1.1 the factor is −1.2: 1,−1.2,1.44,−1.728,…, so magnitudes grow.

**(e)** Advantages: exact full-data gradient, smooth/reproducible updates. Disadvantages: costly updates on large data, learning-rate/conditioning sensitivity. The normal equation has no learning rate but can be expensive in feature dimension and singular; BGD needs repeated passes but avoids a matrix inverse.

## Q10 — SGD and mini-batches

### Question

![Q10 original question](assets/subjective_questions/Q10_1.png)

### Answer

**(a)** SGD updates after one example; mini-batch GD updates after a small group. For ordinary independent training data, shuffle to avoid persistent order effects and improve representative batches. Do not blindly shuffle time-series forecasting rows.

**(b)** With p features:

| Property | Batch GD | SGD | Mini-batch |
|---|---|---|---|
| Rows per update | m | 1 | b, or fewer in last batch |
| Updates per epoch | 1 | m | ceil(m/b) |
| Typical update cost | O(mp) | O(p) | O(bp) |
| Gradient noise | None from sampling | High | Intermediate |
| Use | Small/moderate data | Online streams | GPU/large datasets |

**(c)** Noisy gradients can move nonconvex training away from shallow local minima/saddles; this is not needed to escape local minima of convex OLS. With fixed α, randomness can keep parameters fluctuating around the optimum. Decaying α can reduce this fluctuation.

**(d)**

```text
SGD: for each epoch, shuffle the training examples
       for each example (x,y):
         g = gradient of that example at current θ
         θ = θ − αg                 # update here
Mini-batch: for each epoch, shuffle the training examples
              for each batch B:
                g = mean of row gradients at current θ
                θ = θ − αg          # one update per batch
```

**(e)** Going 16→256 generally reduces gradient noise and gives fewer updates per epoch, uses more memory and can improve GPU throughput. It may require learning-rate tuning. b=m gives BGD; b=1 gives SGD.

**(f)** Use mini-batch updates fed by streaming chunks on the GPU. Full-batch updates over 50 million rows are slow and unwieldy; single-row SGD underuses GPU parallelism. If samples cannot be revisited, process them as a one-pass stream rather than assuming ordinary shuffled epochs.

## Q11 — Regression metrics

### Question

![Q11 original question](assets/subjective_questions/Q11_1.png)

![Q11 original question - continued](assets/subjective_questions/Q11_2.png)

### Answer

**(a)** Let e_i=y_i−ŷ_i.

| Metric | Formula | Advantage | Weakness |
|---|---|---|---|
| MAE | Σ\|e_i\|/n | Target units, less outlier-sensitive | Penalises severe errors only linearly |
| MAPE | (100/n)Σ\|e_i/y_i\| | Percentage comparison | Undefined at zero; unstable near zero |
| MSE | Σe_i²/n | Smooth; emphasises big errors | Squared units; outlier-sensitive |
| RMSE | √MSE | Target units; emphasises big errors | Outlier-sensitive |

**(b)** Small denominators make MAPE huge. Cauchy–Schwarz gives `(Σ|e|)²≤nΣe²`; dividing by n² and taking a square root gives **MAE≤RMSE**.

**(c)** `TSS=Σ(y−ȳ)²`: mean-only baseline error. `RSS=Σ(y−ŷ)²`: model error. With training OLS and an intercept, `TSS=ESS+RSS`, where `ESS=Σ(ŷ−ȳ)²`. Thus **R²=1−RSS/TSS**. R² is negative when predictions are worse than the evaluation set's mean-only baseline. Constant targets make the ordinary denominator zero.

**(d)** On the same training rows, adding a feature expands the available OLS fits: setting its coefficient to zero recovers the old model, so minimum SSE cannot rise. This guarantee does not apply to validation R². **Adjusted R² = 1−(1−R²)(n−1)/(n−p−1)**. It charges for extra predictors through degrees of freedom.

**(e)** Average marks wrong: MAE. Costly large errors: RMSE (or direct cost). Different-size stores: MAPE if actuals stay safely away from zero. Different predictor counts: adjusted R² as a training summary; also compare held-out performance.

## Q12 — Polynomial regression

### Question

![Q12 original question](assets/subjective_questions/Q12_1.png)

### Answer

**(a)** `y≈β0+β1x+β2x²`; create z=x², then `y≈β0+β1x+β2z`, a plane in the expanded coordinates. It remains a curve when viewed only against x.

**(b)** Yes, the given model is linear regression because it is linear in β, even though its inputs contain squares/products.

**(c)** Three original features give 3 linear, 3 square and 3 pairwise interaction terms: **9 nonconstant terms, 10 including intercept**. Degree d with all terms through d gives `choose(p+d,d)` including the constant. Larger degree increases flexibility, feature count, computational cost and overfitting risk.

**(d)** x and x² are often strongly correlated on a positive/skewed range, but **not always**: a symmetric zero-centred distribution can give zero correlation. Replacing x by x−x̄ often reduces unnecessary correlation between linear and squared terms.

## Q13 — Regression assumptions

### Question

![Q13 original question](assets/subjective_questions/Q13_1.png)

### Answer

**(a)** Linear conditional mean; normally distributed errors for usual exact small-sample inference; constant error variance; uncorrelated errors; no perfect multicollinearity, with severe collinearity avoided for stable estimation. OLS also needs zero conditional mean errors, `E[ε|X]=0`. Normality is not needed just to compute an OLS fit.

**(b)** Plot A: random roughly constant-width scatter around zero; supports linearity and equal variance. Plot B: U-shape; violates linearity; add appropriate nonlinear terms/transformations. Plot C: fan-shaped spread; heteroscedasticity; consider a target transform, weighted least squares or robust standard errors. These plots alone do not prove normality or independence.

**(c)** Durbin–Watson≈2 suggests no lag-one correlation; **0.5 suggests strong positive autocorrelation**. Common with time series such as monthly sales and with ordered repeated measurements. Model the time dependence instead of ignoring it.

**(d)** If columns are dependent, there is v≠0 with Xv=0. Then XᵀXv=0, so XᵀX is singular and determinant zero. Here column3−column1−column2=0: choose v=(−1,−1,1).

**(e)** Nearly collinear inputs make estimates unstable, standard errors large and coefficient signs sensitive to small changes. Fixes: remove/combine redundant inputs; use Ridge; collect data with more independent feature variation. PCA is another option when interpretability permits.

## Q14 — Bias and variance

### Question

![Q14 original question](assets/subjective_questions/Q14_1.png)

### Answer

**(a)** `Y=f(X)+ε`, with `E[ε|X]=0`. At a fixed x, `Var(ε)=E[ε²]−E[ε]²=E[ε²]`. Noise is irreducible relative to the available inputs because training cannot predict its random part.

**(b)** Bias = `E[f̂(x)]−f(x)`; variance = `E[(f̂−E[f̂])²]`. In dartboard sketches, the bullseye is truth:

```text
                    Low variance          High variance
Low bias            Tight at bullseye     Spread around bullseye
High bias           Tight off-centre      Spread around an off-centre mean
```

**(c)** Write `Y−f̂ = ε+(f−E[f̂])+(E[f̂]−f̂)`. On squaring and averaging, cross terms vanish because the centred terms have mean zero and fresh noise is independent of training. Remaining terms are **σ² + Bias² + Variance**.

**(d)** Against model complexity, bias² generally falls, variance generally rises, and expected test error is often U-shaped. Low complexity: underfit. Middle minimum: useful trade-off. High complexity: overfit. This is a conceptual trend, not a universal curve for every model family.

**(e)** Assuming these accuracies are inadequate for the task: 70%/68% suggests high bias; add useful features, increase suitable model capacity, reduce excessive regularisation. 99%/82% suggests high variance; regularise, simplify, or collect more representative data. Extra data usually helps the high-variance model more.

**(f)** Plot error vertically and training-set size horizontally. High bias: training and validation errors approach a similar high level. High variance: very low training error and high validation error on small data; their gap often narrows as data increases. K-fold CV trains on k−1 folds and evaluates on the remaining fold, rotating and averaging. Use grouped or time-respecting folds when required.

**(g)** Similar predictions plus an overly simple model point to low variance/high bias. Ten times more data usually cannot repair missing model flexibility. Improve features or increase appropriate model complexity first, then validate.

## Q15 — Feature relevance

### Question

![Q15 original question](assets/subjective_questions/Q15_1.png)

### Answer

**(a)** Relevant: adds predictive information. Irrelevant: contributes no useful signal for the task. Redundant: duplicates information already available. Selection keeps original features; extraction creates transformed features such as PCs.

**(b)** Cells = 10^p: **100; 10,000; 1,000,000** for p=2,4,6. Data becomes sparse as dimensions grow.

**(c)** Variance measures feature spread, not relationship to the target. For a binary X, `E[X]=q` and `E[X²]=q`, so `Var(X)=q−q²=q(1−q)`.

**(d)** For symmetric x, `E[x]=0` and `E[x³]=0`, so covariance of x with x² is zero. Yet y=x² exactly. A linear correlation filter can miss perfect nonlinear signal.

**(e)** CGPA_copy: remove one duplicate. Student_ID: normally remove as an identifier; check legitimate grouping/time meaning first. Scholarship_flag: flag for investigation, not automatic deletion; rare events may be predictive. Random_number: remove if confirmed random; low Pearson correlation alone is insufficient proof. Project_depth²: flag/check validation and conditioning; correlation 0.97 suggests redundancy but it may add useful curvature.

## Q16 — Wrappers

### Question

![Q16 original question](assets/subjective_questions/Q16_1.png)

![Q16 original question - continued](assets/subjective_questions/Q16_2.png)

### Answer

**(a)** Filters can miss feature interactions and the needs of a particular predictor. Wrappers evaluate candidate subsets using a model and validation. There are 2^p total subsets and one empty set, hence **2^p−1 nonempty subsets**. At p=20: **1,048,575**.

**(b)** Use the left and right score columns as separate runs, as instructed.

- Backward: full set 0.89 → remove f3, obtaining **{f1,f2,f4}:0.91**. Its best two-feature subset is {f1,f2}:0.83, worse, so stop.
- Forward: empty → **{f1}:0.63** → **{f1,f4}:0.80** → **{f1,f3,f4}:0.85**. Adding f2 gives 0.83, so stop.

**(c)** Filters are cheap, usually model-independent and less exposed to repeated subset-search overfitting. Wrappers cost many fits, are model-specific and can overfit validation through extensive searching. Either can leak if performed outside folds.

**(d)** Full-data ranking uses each validation fold's targets before evaluation. Select features separately inside the training portion of each fold; use nested CV if tuning requires an unbiased outer performance estimate.

## Q17 — PCA

### Question

![Q17 original question](assets/subjective_questions/Q17_1.png)

### Answer

**(a)** Centre so PCA describes variation around the mean rather than distance from the origin. Standardise mixed units when equal feature scale is appropriate; otherwise rupee-valued income may dominate age merely through units.

**(b)** `S=[[s11,s12,s13],[s12,s22,s23],[s13,s23,s33]]`, with variances on the diagonal. For centred Xc and z=Xc u, sample variance is `zᵀz/(n−1)=uᵀ[XcᵀXc/(n−1)]u=uᵀSu`.

**(c)** Maximise uᵀSu subject to uᵀu=1. Lagrangian `uᵀSu−λ(uᵀu−1)` has derivative `2Su−2λu=0`, so **Su=λu**. At a unit eigenvector the variance is λ; choose the largest λ for PC1.

**(d)** For orthonormal eigenvectors u_i,u_j, `Cov(z_i,z_j)=u_iᵀSu_j=λ_j u_iᵀu_j=0` when i≠j. Direction = eigenvector; loadings commonly mean its feature coefficients (some conventions scale these by √λ); score = a row's projection onto it. With W_k holding retained directions, `Z=XcW_k` and **X̂=ZW_kᵀ+1μᵀ**.

**(e)** Total eigenvalue sum=9.92. First three retain 8.80/9.92=88.71%, below 90%; first four retain 9.50/9.92=95.77%. **Keep 4 PCs**. Limitations: only linear structure; sensitive to scales/outliers; components may be hard to interpret and high variance need not mean target relevance.

**(f)** 97% may reflect salary's units rather than useful information. Examine scales/outliers, standardise when appropriate, refit PCA on training only and validate downstream prediction. Explained input variance alone does not demonstrate predictive quality.

**(g)** Prefer meaningful original features if doctor interpretability is mandatory. PCA mixes features. Three PCs retain **95%** (62+25+8), justified if compression matters and explanations plus held-out performance are acceptable. Two retain 87%; the choice depends on the accuracy/compression requirement.

## Q18 — Ridge and Lasso

### Question

![Q18 original question](assets/subjective_questions/Q18_1.png)

![Q18 original question - continued](assets/subjective_questions/Q18_2.png)

### Answer

**(a)** For a consistent convention use `J_R=(1/2)SSE+(λ/2)Σβ_j²` and `J_L=(1/2)SSE+λΣ|β_j|`, summing j over slopes. The intercept sets the target baseline and should not be shrunk with a shift of the coordinate origin. Scale features so penalty strength is comparable across units.

**(b)** Centre x and y. Ridge derivative is `−Sxy+mSxx+λm=0`, giving **m=Sxy/(Sxx+λ)**. Matrix differentiation gives `(XᵀX+λI)β=Xᵀy`. For λ>0, `vᵀ(XᵀX+λI)v=||Xv||²+λ||v||²>0`, so it is invertible. This I formula applies to penalised coefficients; with an intercept use a penalty diagonal `(0,1,…,1)`. A nonempty dataset still identifies its unpenalised constant column.

**(c)** For m>0, derivative `−Sxy+mSxx+λ=0` gives **m=(Sxy−λ)/Sxx**. Full solution: `m=sign(Sxy)max(|Sxy|−λ,0)/Sxx`. Lasso can reach exactly zero. Ridge with nonzero Sxy shrinks towards zero but is not exactly zero at finite λ; if Sxy=0, its slope is zero already.

**(d)** L2 constraint regions are circles/spheres; L1 regions are diamonds with axis corners. Loss contours often first touch an L1 corner, giving zero coordinates. Lasso does not guarantee a unique or sparse solution in every degenerate case.

**(e)** Five relevant among fifty: Lasso. Many small correlated effects: Ridge. Correlated groups plus sparsity: Elastic Net, combining L1 and L2.

**(f)** Intended identification: **M1 OLS**, largest unshrunk coefficients; **M2 Ridge**, broadly shrunk without zeros; **M3 Lasso**, several exact zeros. This pattern is indicative, not a mathematical identification from vectors alone.

**(g)** Choose **λ=1**, with validation MSE 9.8. λ=0 may have high variance; λ=100 shrinks excessively and can underfit with high bias. Use validation/CV, not training error, to select λ.

## Q19 — Time-series basics

### Question

![Q19 original question](assets/subjective_questions/Q19_1.png)

### Answer

**(a)** Random splitting mixes future information into training for earlier predictions. Trend: long-run movement (growing sales). Seasonality: repeated calendar pattern (December peak). Noise: unpredictable fluctuation.

**(b)** Weak stationarity requires constant mean, finite constant variance, and covariance depending only on time gap, not calendar time. A steadily rising line with fluctuations has changing mean. A flat-centred series whose fluctuations widen has changing variance.

**(c)** First differences: **5,5,5,7**. Differencing can remove a changing level/trend. Second differencing may be needed if first differences still have a changing mean; seasonal differencing uses `y_t−y_(t−s)` for persistent seasonal levels. Avoid unnecessary differencing.

**(d)** Lag k is y_(t−k). Lag 1=yesterday, lag 2=two periods ago, lag 7=seven periods ago.

| Current y | Lag 1 | Lag 2 |
|---:|---:|---:|
| 10 | — | — |
| 12 | 10 | — |
| 13 | 12 | 10 |
| 15 | 13 | 12 |
| 18 | 15 | 13 |

No lag-7 entry is available in this five-row series.

**(e)** A basic stationary AR model should not be applied blindly to rising, seasonal raw sales. Check stabilising transformations if variance grows, detrend/difference, and use seasonal differencing (s=12) or explicit seasonal terms as appropriate. Diagnose the result before choosing AR/seasonal ARIMA.

## Q20 — AR, MA and ARIMA

### Question

![Q20 original question](assets/subjective_questions/Q20_1.png)

![Q20 original question - continued](assets/subjective_questions/Q20_2.png)

### Answer

**(a)** `y_t=c+Σ_(j=1)^p φ_j y_(t−j)+ε_t`. c is intercept, φ_j lag effects, ε_t a new mean-zero shock. p=365 creates many parameters, loses early usable rows and risks overfitting/collinearity; seasonal structure may be represented more economically.

**(b)** In AR models an old shock affects a later value, which affects the next, propagating its effect; hence the ACF can decay gradually. The supplied PACF has clear significant spikes at **lags 1 and 2**, then values within the confidence band: **p=2** is the intended choice for a stationary AR candidate.

**(c)** Innovations are new, unpredictable shocks given past information. `y_t=μ+ε_t+Σ_(j=1)^q θ_j ε_(t−j)`. An MA model combines past shocks; a rolling mean averages observed values and is a different operation.

**(d)** AR uses previous observations; MA uses previous innovations. ARIMA combines AR and MA after **I = integrated**, meaning d differences are applied to achieve a suitable stationary series.

**(e)** Train on earlier periods and test on later periods to imitate deployment. Use rolling/expanding validation; calculate features using only information available at each prediction time.

## Q21 — Logistic regression

### Question

![Q21 original question](assets/subjective_questions/Q21_1.png)

### Answer

**(a)** Linear regression can output values below 0 or above 1 and does not use a Bernoulli probability model. A 0.5 cut-off does not fix that. Logistic regression maps its score to [0,1] using a sigmoid and fits BCE.

**(b)** z(8,75)=−8+5.6+3=**0.6**. z(6,55)=−8+4.2+2.2=**−1.6**. Since sigmoid is increasing and σ(0)=0.5, the 0.5 boundary is **−8+0.7CGPA+0.04Aptitude=0**, a straight line. The examples give p≈0.646 (class 1) and p≈0.168 (class 0).

**(c)** A step has zero derivative away from its jump and is undefined at it, making ordinary gradient training unsuitable. `σ(z)=1/(1+e^(−z))`; `σ(−z)=1/(1+e^z)=1−σ(z)`. Choose thresholds based on error costs, capacity and the application's needs.

**(d)** Correct-label likelihoods: **A=0.8×0.7×0.7×0.8=0.3136**; **B=0.65×0.45×0.55×0.55=0.08848125**. A fits the observed labels better by likelihood.

**(e)** Bernoulli likelihood `L=Πp_i^y_i(1−p_i)^(1−y_i)`. Taking negative log and averaging gives `BCE=−(1/n)Σ[y logp+(1−y)log(1−p)]`. Individual losses: **0.10536; 2.30259; 2.30259** in the stated order. Confident wrong predictions are expensive.

**(f)** `dσ/dz=e^(−z)/(1+e^(−z))²=p(1−p)`. For BCE, `dℓ/dp=(p−y)/[p(1−p)]`. Chain rule with `dz/dβ_j=x_j` gives **∂ℓ/∂β_j=(p−y)x_j**. MSE composed with sigmoid has an extra p(1−p) factor, so saturated wrong outputs can learn slowly; it also loses BCE's convexity in linear logistic coefficients.

## Q22 — Likelihood and extensions

### Question

![Q22 original question](assets/subjective_questions/Q22_1.png)

### Answer

**(a)** Probability varies possible data with parameters fixed; likelihood varies parameters for the observed data. For a particular sequence with 7 heads, `L(p)=p⁷(1−p)³`: **L(0.5)=0.00097656; L(0.7)=0.00222357**. If the observation is an unordered count, multiply both by choose(10,7)=120: **0.11719 and 0.26683**; ranking/MLE are unchanged. `d logL/dp=k/p−(n−k)/(1−p)=0` gives **p̂=k/n=0.7**.

**(b)** Normal log-likelihood contains `−Σ(x−μ)²/(2σ²)`. Differentiating with respect to μ gives `Σ(x−μ)/σ²=0`, hence **μ̂=x̄**. Bernoulli negative log-likelihood is the BCE sum shown in Q21; dividing by n gives mean BCE.

**(c)** From p=1/(1+e^(−z)), `p/(1−p)=e^z`, so **log[p/(1−p)]=z**. Holding other inputs fixed, a one-unit rise in a purely linear x1 with β1=0.8 multiplies odds by **e^0.8≈2.226**, not probability by 2.226.

**(d)** Conditions: binary outcome for binary logistic; suitable independence; linearity of log-odds in the specified features; no severe collinearity; enough events for reliable estimation. Daily stock rows may be serially dependent; CGPA_copy creates perfect collinearity; 8 positives with 40 features is too sparse for a stable ordinary fit. Use time-aware modelling, remove the duplicate, and reduce/regularise features or collect more events respectively. Separation is another possible fitting problem.

**(e)** `x1²+x2²=4` is a circle of radius **2**, centred at (0,0). Increasing polynomial degree increases flexibility, often reducing bias but increasing variance.

**(f)** Here choose `J=mean BCE+λΣ_(j≥1)β_j²`. The extra slope gradient is **2λβ_j**; intercept has none. One-vs-Rest fits three binary class-versus-rest models and selects the largest score/probability. Softmax jointly normalises three scores: `p_k=e^z_k/Σe^z_l` and uses multiclass cross-entropy.

## Q23 — Classification metrics

### Question

![Q23 original question](assets/subjective_questions/Q23_1.png)

![Q23 original question - continued](assets/subjective_questions/Q23_2.png)

### Answer

**(a)** Predicting every email “not spam” gives 95% accuracy but detects no spam. With spam positive: TP=spam flagged; FP=real mail flagged; FN=spam missed; TN=real mail passed.

**(b)** Precision=TP/(TP+FP); recall=TP/(TP+FN); **F1=2PR/(P+R)=2TP/(2TP+FP+FN)**. The harmonic mean is low if either precision or recall is low; one strong value cannot hide the other weak one. Denominators of zero require a stated convention.

**(c)** For class k: TP=diagonal entry; FN=rest of its row; FP=rest of its column; TN=all other entries. Repeat with each class as positive.

**(d)** Macro F1 gives every class equal weight: mean of per-class F1s. Weighted F1 weights each by its actual class count. They differ especially when class sizes and class-specific performance differ strongly. Macro F1 is not generally the harmonic mean of macro precision and macro recall.

**(e)** Cancer screening: prioritise recall to miss fewer cases, with clinically acceptable false positives. Spam filtering that must preserve real mail: prioritise spam precision/low false-positive rate. Balanced three-class classification: macro F1 for equal class emphasis, plus accuracy and the confusion matrix.

**(f)** Lowering the threshold enlarges the positive set: recall cannot decrease on a fixed dataset. Precision often falls, but is **not guaranteed** to fall because it depends on labels of newly included examples.

## Q24 — Decision trees and Gini

### Question

![Q24 original question](assets/subjective_questions/Q24_1.png)

### Answer

**(a)** Root: Attendance≤74 at depth 0. Its Yes branch ends at Not Placed, depth 1. Its No branch leads to decision node Hours≤3.5 at depth 1; that node's Yes leaf is Not Placed and No leaf is Placed, both depth 2. A branch is an edge labelled Yes/No. Root and Hours node are a parent–child pair. S5: attendance68≤74 → **Not Placed**. S2: attendance80>74, hours4>3.5 → **Placed**. Depth counts edges from the root.

**(b)** `Gini=1−Σp_k²`. Two independent replacement draws match with probability Σp_k², so mismatch probability is the complement. Basket: p_apple=3/5, p_orange=2/5; **Gini=1−9/25−4/25=12/25=0.48**.

**(c)**

| Test | Gini Yes | Gini No | Weighted Gini |
|---|---:|---:|---:|
| Field=Science | 1−(4/5)²−(1/5)²=0.3200 | 1−(2/5)²−(3/5)²=0.4800 | 0.4000 |
| Education=UG | 0.3750 | 0.2778 | **0.3167** |
| Education=PG | 0.4444 | 0.4898 | 0.4762 |
| Education=PhD | 0 | 0.4898 | 0.3429 |

Weight by child size out of 10. Choose **UG versus rest**, the lowest weighted impurity among listed tests. CART uses binary partitions; for three education categories, these one-versus-rest tests cover the unique binary partitions up to swapping children.

**(d)** Sort distinct numeric values; candidate thresholds are midpoints of adjacent distinct values. A squared-error regression tree chooses the split reducing within-leaf SSE/MSE. Leaf prediction is the mean because `dΣ(y_i−c)²/dc=−2Σ(y_i−c)=0` gives c=ȳ.

**(e)** Each split compares one feature to one threshold, so regions have axis-aligned boundaries: intervals in 1D, rectangles in 2D and boxes in 3D. Advantages: interpretable when small; nonlinear interactions; little scaling needed; classification and regression support. Limitations: overfit easily; unstable to data changes; greedy splits can miss better trees; axis-aligned piecewise-constant predictions approximate some shapes poorly and regression trees extrapolate poorly.

**(f)** Classification: majority **Placed**, empirical probability 7/10=0.7. Regression: mean **(61+64+70)/3=65**.

## Q25 — Entropy and pruning

### Question

![Q25 original question](assets/subjective_questions/Q25_1.png)

![Q25 original question - continued](assets/subjective_questions/Q25_2.png)

### Answer

**(a)** `H=−Σp_k log₂p_k`; `IG=H(parent)−Σ(n_child/n_parent)H(child)`. Binary entropy is 0 at p=0 and 1, symmetric about 0.5, and has maximum **1 bit at p=0.5**: an upside-down bowl.

**(b)** A unique ID can create one pure child per training row, maximising training information gain while learning no reusable pattern. `SplitInfo=−Σq_j log₂q_j`, q_j=child-size fraction. **Gain ratio=IG/SplitInfo** penalises high-arity fragmentation; a gain screen is often used to avoid choosing a tiny-information split with an artificially high ratio.

**(c)**

| Method | Criterion | Arity | Features | Tasks |
|---|---|---|---|---|
| CART | Gini; squared error for regression | Binary | Numeric and categorical binary partitions in the algorithm | Classification/regression |
| ID3 | Information gain | Usually multiway for categories | Mainly categorical in original form | Classification |
| C4.5 | Gain ratio with gain safeguards | Multiway categorical; binary numeric thresholds | Categorical and numeric | Classification |

Library implementations may not support all categorical capabilities of the abstract algorithm.

**(d)** max_depth: longest path allowed. min_samples_split: minimum rows for a node to be eligible to split. min_samples_leaf: minimum rows in each resulting leaf. max_leaf_nodes: cap total leaves. min_impurity_decrease: minimum required weighted gain. Six rows pass min_samples_split=4, but **a 1/5 split fails min_samples_leaf=2**.

**(e)** `R_α(T)=R(T)+α|L(T)|`; larger α penalises size more. Weakest-link effective α is `[R(t)−R(T_t)]/(|L(T_t)|−1)`, the risk increase per removed leaf. Generate nested candidate trees, then choose α by validation/CV, often favouring simpler trees when performance is similar.

**(f)** Keep pruning **A** because 17/20 ties the original and the tree is smaller. Reject pruning **B** because it reduces validation accuracy to 16/20.

## Q26 — Ensembles and Random Forest

### Question

![Q26 original question](assets/subjective_questions/Q26_1.png)

### Answer

**(a)** Diverse errors can cancel: average(+4,−4)=0, whereas average(+4,+4)=+4. Identical mistakes cannot be removed by averaging.

**(b)** Hard voting: majority predicted class. Soft voting: average class probabilities, then choose maximum. Stacking: train a meta-model on base-model predictions. Use out-of-fold predictions to keep the meta-model's training inputs from being unrealistically good in-sample fits; reserve separate evaluation data.

**(c)** Each bootstrap draw misses a given row with probability 1−1/n. Across n independent replacement draws, omission probability is **(1−1/n)^n→e⁻¹≈0.368**. Averaging diverse high-variance fits smooths their fluctuations, so bagging mainly reduces variance.

**(d)** Random Forest randomises bootstrap rows for each tree and candidate features at each split. Temporarily excluding a dominant credit-score feature forces some trees to discover other signals, reducing correlation. n_estimators=tree count; max_features=candidate features per split; bootstrap=sample rows with replacement; max_samples=bootstrap sample size when enabled.

**(e)** OOB rows are omitted from a particular tree's bootstrap sample. For each training row, aggregate predictions only from trees for which it was OOB, then compare with its label. Extra Trees additionally randomise candidate split thresholds, often using the full sample by default rather than bootstrap sampling.

**(f)** Strengths: strong nonlinear performance; captures interactions; reduces single-tree variance; little feature scaling needed. Limitations: less interpretable than a small tree; larger storage/inference cost; regression extrapolation is weak; can still struggle with severe imbalance/noise and impurity importance can be biased.

**(g)** For M equal-variance trees with pairwise correlation ρ, `Var(mean)=σ²[ρ+(1−ρ)/M]`. A's factor is **0.9005**; B's is **0.403**. For similar individual variances, B has much lower ensemble variance. “Slightly weaker” may increase bias, so lower total test error is not guaranteed. More trees cannot remove A's large correlation floor 0.9σ².

## Q27 — Gradient boosting

### Question

![Q27 original question](assets/subjective_questions/Q27_1.png)

### Answer

**(a)** Bagging fits trees independently, usually on bootstrap samples, then averages/votes; its main effect is variance reduction. Boosting builds sequentially, fitting the loss's negative gradient left by the existing model; it can reduce bias strongly and also affects variance. Boosting is not guaranteed to reduce only one kind of error.

**(b)** A constant F0 minimising Σ(y_i−F0)² is the mean. For per-row half-squared loss, `−∂L/∂F=y−F`: the residual. Fitting a tree to these values chooses a useful new prediction function in a downhill direction, hence “gradient descent in function space”. With full squared loss the gradient has an extra factor 2.

**(c)** `F_m=F_(m−1)+αT_m`; `F_M=F0+αΣ_(m=1)^M T_m`. Small α usually needs more trees but allows gradual fitting; large α can overshoot/overfit. Tune both together using validation/early stopping.

**(d)** Initial positive probability is N1/(N0+N1). Its log-odds gives **F0=ln(N1/N0)** when both classes exist. Score-based BCE is `log(1+e^F)−yF`; derivative **p−y**. Fit next pseudo-residuals **y−p**.

**(e)** These targets are continuous, even for classification, so use a regression tree to fit them. A second-order Taylor approximation to BCE in a leaf gives derivative sum `Σ(p_i−y_i)+γΣp_i(1−p_i)=0`, so **γ=Σr_i/Σp_i(1−p_i)**. Multiply corrections by the learning rate in the model update.

**(f)** Shallow boosting trees make controlled incremental corrections. Random Forest often uses deeper trees to provide flexible, low-bias members whose variance is reduced by averaging. Excessive boosting depth/iterations can chase noise, outliers or leakage.

**(g)** α=1 with 500 trees: aggressive, risks overshooting/overfit. α=0.01 with 20 trees: often too little fitting, underfit. 2,000 deep squared-loss trees with extreme outliers: likely memorise outliers/noise; consider robust loss, shallower trees and early stopping. Actual validation error must be measured; these are expected risks, not guaranteed outcomes.

## Q28 — K-Means

### Question

![Q28 original question](assets/subjective_questions/Q28_1.png)

### Answer

**(a)** Customer groups: clustering. Items bought together: association-rule mining. Unusual transaction: anomaly detection. 100 features→2: dimensionality reduction. Next-word prediction: usually self-supervised sequence prediction, with labels derived from the text itself rather than a standard clustering task.

**(b)** A centroid is the arithmetic mean of a cluster's points. `WCSS=Σ_kΣ_(i∈C_k)||x_i−μ_k||²`. The optimal WCSS cannot increase when K increases because extra centroids can preserve or improve assignments. At K=n, singleton clusters give **0**. Actual imperfect local runs may not be monotone across K.

**(c)** Minimise the WCSS objective. A valid hard partition assigns every point to exactly one cluster, clusters do not overlap, and each required cluster is nonempty. Lloyd: initialise centroids → assign each point to nearest centroid → recompute means → repeat until stable. Each step does not increase WCSS; it reaches a local stable solution under usual tie/empty-cluster handling, not necessarily the global minimum.

**(d)** Plot WCSS against K and look for the bend where further improvements become small. The elbow is subjective and sometimes unclear; combine it with silhouette and the application's needs.

**(e)** a_i=mean distance to other members of the same cluster. b_i=smallest mean distance to a different cluster. `S_i=(b_i−a_i)/max(a_i,b_i)`. Near 1: well separated; near 0: on a boundary/overlap; negative: another cluster is closer on average. A singleton usually receives silhouette 0 by convention.

**(f)** K-Means prefers roughly compact, similarly spread clusters. Curved shapes and unequal spreads can be split badly; outliers pull means; unscaled dimensions dominate distance; poor starting centres lead to poor local optima. K-Means++ chooses spread-out starting centres probabilistically, improving typical initialisation, without guaranteeing the global optimum.

**(g)** **K=3** is a strong choice: highest silhouette 0.61 and large WCSS improvement from K=2. WCSS may suggest a bend near 3–4. WCSS measures compactness and always rewards extra optimal centres; silhouette balances within-cluster cohesion and between-cluster separation, so their suggestions can differ.

## Q29 — DBSCAN and soft clustering

### Question

![Q29 original question](assets/subjective_questions/Q29_1.png)

### Answer

**(a)** K-Means needs K beforehand, prefers compact shapes, is outlier-sensitive and assigns even isolated points to clusters. DBSCAN uses ε=neighbourhood radius and MinPts=minimum neighbourhood count **including the point itself**. Core: count≥MinPts. Border: non-core but inside a core's ε-neighbourhood. Noise: neither core nor border.

**(b)** With MinPts=4 and three other neighbours, count=4 including itself, so **core**. The common mistake is excluding the point itself.

**(c)** Visit a point; find ε-neighbours. If non-core, provisionally label noise. If core, start/expand a cluster, recursively visiting reachable core neighbourhoods and attaching border points. Continue with unvisited points. A previously marked noise point can later become a border point when reached from a core.

**(d)** q is directly density-reachable from p if p is core and q is within ε of p. Density-reachable means there is a directed chain of such steps. Neither is generally symmetric when border points are involved. Density-connected means both are density-reachable from some common point; this relation is symmetric.

**(e)**

| Property | K-Means | DBSCAN |
|---|---|---|
| Shape | Compact, roughly spherical | Arbitrary density-connected shapes |
| Number | Choose K | Emerges from ε and MinPts |
| Outliers | Assigned to a centre | Can be labelled noise |
| Unequal density | Often problematic | One global ε also struggles |
| New points | Assign nearest centroid | No universal native predict rule; a chosen core-neighbour rule/extension is needed |

**(f)** Hard clustering gives one cluster per point (or noise in DBSCAN). Soft clustering gives membership probabilities. A GMM models a weighted sum of Gaussian bell-shaped densities; posterior probabilities express relative membership. Winding GPS roads with glitches: **DBSCAN**. Two-genre viewer memberships: **GMM**. Five round groups and easy new-point assignment: **K-Means**.

**(g)** At ε=0.6, MinPts=3:

| Position | Neighbours including itself | Type |
|---:|---:|---|
| 0 | 2 | Border |
| 0.6 | 3 | Core |
| 1.1 | 3 | Core |
| 1.5 | 2 | Border |
| 4.0 | 1 | Noise |
| 7.0 | 2 | Border |
| 7.4 | 3 | Core |
| 7.9 | 2 | Border |

Clusters are {0,0.6,1.1,1.5} and {7.0,7.4,7.9}. With ε raised to 2.5, 4.0 neighbours only itself and 1.5, so it remains non-core but becomes **border**, attached to the left cluster because 1.5 is now core. It does not join the right cluster, whose nearest point is 3 units away.

# Worked Numericals

## N1 — Scaling salaries

### Question

![N1 original question](assets/subjective_questions/N1_1.png)

### Answer

Salaries: [20,25,30,35,40,200].

**(a)** Min=20, max=200, range=180. Mean `μ=350/6=58.3333`. Population variance `Σ(x−μ)²/6=4055.5556`, so **σ=63.6832**. Median=(30+35)/2=32.5. Lower half [20,25,30] gives Q1=25; upper half [35,40,200] gives Q3=40; IQR=15.

| Salary | Min-Max (x−20)/180 | Z-score (x−58.3333)/63.6832 | Robust (x−32.5)/15 |
|---:|---:|---:|---:|
| 20 | 0.0000 | −0.6019 | −0.8333 |
| 25 | 0.0278 | −0.5234 | −0.5000 |
| 30 | 0.0556 | −0.4449 | −0.1667 |
| 35 | 0.0833 | −0.3664 | 0.1667 |
| 40 | 0.1111 | −0.2879 | 0.5000 |
| 200 | 1.0000 | 2.2246 | 11.1667 |

**(b)** Robust scaling keeps the five ordinary salaries relatively spread out, from −0.8333 to 0.5. Min-Max compresses them to 0–0.1111 because 200 determines the range. Robust scaling does not remove the outlier; it stops the outlier from setting the scaling denominator.

**(c)** One-hot: **300** columns, or 299 with one reference dropped. Binary: **9** columns, since 2⁸<300≤2⁹.

## N2 — CGPA and stipend OLS

### Question

![N2 original question](assets/subjective_questions/N2_1.png)

### Answer

**(a)** x̄=37.5/5=**7.5**; ȳ=240/5=**48**.

Centred x=[0.5,1.5,−0.5,0,−1.5]; centred y=[2,27,−3,−8,−18].

`Sxx=0.25+2.25+0.25+0+2.25=5`.

`Sxy=1+40.5+1.5+0+27=70`.

Slope **m=70/5=14**; intercept **c=48−14(7.5)=−57**. Thus **ŷ=14x−57** and **ŷ(8.5)=62 thousand rupees**.

**(b)**

| Student | y | ŷ | Residual y−ŷ | Residual² |
|---|---:|---:|---:|---:|
| S1 | 50 | 55 | −5 | 25 |
| S2 | 75 | 69 | 6 | 36 |
| S3 | 45 | 41 | 4 | 16 |
| S4 | 40 | 48 | −8 | 64 |
| S5 | 30 | 27 | 3 | 9 |

Residual sum=−5+6+4−8+3=**0**, as expected for training OLS with an intercept.

**(c)** MAE=26/5=**5.2**. RSS=150; MSE=150/5=**30**; RMSE=√30=**5.4772**.

`MAPE=(100/5)(5/50+6/75+4/45+8/40+3/30)=11.3778%`.

`TSS=2²+27²+(−3)²+(−8)²+(−18)²=1130`.

`R²=1−150/1130=0.86726`.

`Adjusted R²=1−(150/3)/(1130/4)=0.82301`, using n=5,p=1.

## N3 — Multiple regression and collinearity

### Question

![N3 original question](assets/subjective_questions/N3_1.png)

### Answer

**(a)** Include the intercept:

```text
X = [[1,1,2],       XᵀX = [[4,10,10],       Xᵀy = [34,96,98]ᵀ
     [1,2,1],              [10,30,28],
     [1,3,4],              [10,28,30]]
     [1,4,3]]
```

**(b)** Solve:

`4θ0+10θ1+10θ2=34`

`10θ0+30θ1+28θ2=96`

`10θ0+28θ1+30θ2=98`.

Subtracting the second from third gives θ2−θ1=1. Substituting into the first two gives **θ0=1, θ1=1, θ2=2**. Predictions [6,5,12,11] equal y; residuals all **0**. At (5,5), **ŷ=1+5+10=16**.

**(c)** Adding x3=x1+x2 makes columns dependent, so XᵀX becomes singular and OLS coefficients are non-unique. Ridge adds positive curvature in slope directions; `(XᵀX+λI)` is positive definite for λ>0 if every coordinate is penalised. With an unpenalised intercept use diag(0,1,1,1) instead; the nonempty constant column remains identifiable.

## N4 — One epoch of three gradient methods

### Question

![N4 original question](assets/subjective_questions/N4_1.png)

### Answer

Per-sample gradient is **(r,rx)**, where r=θ0+θ1x−y. Average these within each batch; α=0.1.

**(a) BGD:** at θ=(0,0), r=[−3,−5,−7]. Mean gradient=`(−15/3,−34/3)=(−5,−11.3333)`. New **θ=(0.5,1.1333)**.

**(b) SGD:**

| Row | Current prediction | r | New θ after update |
|---|---:|---:|---|
| x=1,y=3 | 0 | −3 | (0.3,0.3) |
| x=2,y=5 | 0.3+0.3×2=0.9 | −4.1 | (0.71,1.12) |
| x=3,y=7 | 0.71+1.12×3=4.07 | −2.93 | **(1.003,1.999)** |

**(c) Mini-batch:** first batch {1,2} at zero gives mean gradient `(−4,−6.5)`, so θ=(0.4,0.65). Row 3 then predicts 2.35, residual −4.65, gradient `(−4.65,−13.95)`. Final **θ=(0.865,2.045)**.

**(d)** Distance from true coefficients (1,2): BGD≈0.9994, SGD≈0.00316, mini-batch≈0.1423. **SGD is closest in this example**. Update counts: **1,3,2**, respectively. More updates explain this result, but do not guarantee SGD is closest for every dataset/order/learning rate.

## N5 — Bias–variance arithmetic

### Question

![N5 original question](assets/subjective_questions/N5_1.png)

### Answer

Treat the five listed fitted predictions as equally likely training outcomes; divide variance by 5.

**(a)** A: mean=(8+9+10+11+12)/5=10; true value10; bias=0; bias²=0; variance=(4+1+0+1+4)/5=**2**.

B: mean=(6.5+7+7.5+7+7)/5=7; true value9; bias=−2; bias²=4; variance=(0.25+0+0.25+0+0)/5=**0.1**.

**(b)** Add noise variance1: **MSE_A=0+2+1=3**; **MSE_B=4+0.1+1=5.1**.

**(c)** A has higher variance: simplify/regularise or add representative data. B has high bias: add useful nonlinear features or increase appropriate model capacity. Each model uses its own stated true target value in this question.

## N6 — Three-class confusion matrix

### Question

![N6 original question](assets/subjective_questions/N6_1.png)

### Answer

**(a)** Correct=40+30+23=93. **Accuracy=93/120=0.775=77.5%**.

**(b–c)** For each class, TP=diagonal; FP=column total−TP; FN=row total−TP; TN=120−TP−FP−FN.

| Class | Support | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cat | 50 | 40 | 8 | 10 | 62 | 40/48=0.8333 | 40/50=0.8000 | 80/98=0.8163 |
| Dog | 40 | 30 | 10 | 10 | 70 | 30/40=0.7500 | 30/40=0.7500 | 60/80=0.7500 |
| Rabbit | 30 | 23 | 9 | 7 | 81 | 23/32=0.7188 | 23/30=0.7667 | 46/62=0.7419 |

Each binary matrix is `[[TP,FN],[FP,TN]]` when rows/columns are ordered positive,negative.

**(d)** Macro precision=(0.833333+0.75+0.71875)/3=**0.76736**. Macro recall=**0.77222**. Macro F1=**0.76942**. Weighted F1=`(50×0.8163265+40×0.75+30×0.7419355)/120=0.77562`.

**(e)** Rabbit has the lowest F1 (**0.7419**) and precision (**0.7188**), so it is weakest by those measures. Dog has the lowest recall (0.75); “worst” should name the metric being used.

## N7 — PCA by hand

### Question

![N7 original question](assets/subjective_questions/N7_1.png)

### Answer

**(a)** Mean **μ=(5,5)**. Centred rows:

```text
Xc = [[−3,−3],
      [−1, 0],
      [ 2, 0],
      [ 2, 3]]
```

**(b)** Sum of first-coordinate squares=18; second-coordinate squares=18; cross-products=15. Divide by n−1=3:

`S=[[6,5],[5,6]]`.

**(c)** `det(S−λI)=(6−λ)²−25=0`, giving **λ1=11, λ2=1**. For λ1, −5u1+5u2=0, so u1=u2. Unit PC1 is **v1=(1,1)/√2**. Its negative is equally valid.

**(d)** Scores are centred-coordinate sums divided by √2:

| Point | PC1 score |
|---|---:|
| P1 | −6/√2=−4.2426 |
| P2 | −1/√2=−0.7071 |
| P3 | 2/√2=1.4142 |
| P4 | 5/√2=3.5355 |

**(e)** EVR=11/(11+1)=**91.6667%**. Reconstruct P2: `μ+z2v1=(5,5)+(−0.5,−0.5)=(4.5,4.5)`. Its squared reconstruction error is 0.5.

## N8 — Ridge and Lasso slopes

### Question

![N8 original question](assets/subjective_questions/N8_1.png)

### Answer

**Source clarification:** N8(b) says “fill the table below”, but the question page omits that table. The numerical key supplies λ values **0,5,10,20,40**, used here. To reproduce it, use **half-SSE + (λ/2)m²** for Ridge and **half-SSE + λ|m|** for Lasso, with unpenalised intercept.

**(a)** x̄=3, ȳ=7. Centred x=[−2,−1,0,1,2]; centred y=[−4,−3,1,2,4].

`Sxx=4+1+0+1+4=10`; `Sxy=8+3+0+2+8=21`.

OLS slope=**2.1**; intercept=7−2.1×3=**0.7**. **ŷ=0.7+2.1x**.

**(b)** Ridge slope=21/(10+λ); Lasso slope=max(21−λ,0)/10. In either case intercept=7−3m.

| λ | Ridge slope | Ridge intercept | Lasso slope | Lasso intercept |
|---:|---:|---:|---:|---:|
| 0 | 2.10 | 0.70 | 2.10 | 0.70 |
| 5 | 1.40 | 2.80 | 1.60 | 2.20 |
| 10 | 1.05 | 3.85 | 1.10 | 3.70 |
| 20 | 0.70 | 4.90 | 0.10 | 6.70 |
| 40 | 0.42 | 5.74 | 0 | 7.00 |

**(c)** Lasso subtracts λ from the signal numerator and thresholds at zero when λ≥21. Ridge only increases the denominator, so here its nonzero numerator gives a nonzero slope for every finite λ.

## N9 — Time-series calculations

### Question

![N9 original question](assets/subjective_questions/N9_1.png)

![N9 original question - continued](assets/subjective_questions/N9_2.png)

### Answer

**(a)** First differences: **[3,4,3,6,4]**. Second differences: **[1,−1,3,−2]**.

**(b)** Month7 forecast=`4+0.6(70)+0.3(66)=65.8`. Month8 forecast uses the forecast for month7: `4+0.6(65.8)+0.3(70)=64.48`.

**(c)** For values [4,6,5,7,8], mean=6 and centred values=[−2,0,−1,1,2]. Standard sample ACF at lag1 is

`r1=Σ_(t=2)^5[(y_t−6)(y_(t−1)−6)] / Σ_(t=1)^5(y_t−6)² = (0+0−1+2)/(4+0+1+1+4)=0.1`.

This uses the whole-series-mean ACF convention, as in the supplied key. Pearson correlation between the two truncated lag vectors uses different means/denominators and is a different statistic.

**(d)** Observed MA value: `y_t=20+3+0.5(−4)=21`. This is a current-value calculation, not a future forecast.

## N10 — Logistic probabilities, loss and one update

### Question

![N10 original question](assets/subjective_questions/N10_1.png)

### Answer

**(a)** Score `z=−3+0.8x1+0.5x2`; `p=1/(1+e^(−z))`.

| Row | z | p | Predicted class at 0.5 | True y |
|---|---:|---:|---:|---:|
| 1 | −0.9 | 0.2890505 | 0 | 1 |
| 2 | 1.2 | 0.7685248 | 1 | 0 |

Both initial predictions are wrong.

**(b)** Loss1=−log(0.2890505)=**1.2411539**. Loss2=−log(1−0.7685248)=**1.4632825**. Mean BCE=**1.3522182**.

**(c)** Errors p−y=[−0.7109495,0.7685248]. Include x0=1:

`g0=(−0.7109495+0.7685248)/2=0.02878764`.

`g1=[2(−0.7109495)+4(0.7685248)]/2=0.82610006`.

`g2=[1(−0.7109495)+2(0.7685248)]/2=0.41305003`.

Update β_new=β−0.5g gives **(−3.0143938,0.3869500,0.2934750)**. Keep full precision until the end. In particular β2 rounds to **0.293 at 3 decimals**, rather than 0.294 in the supplied key, which appears to use intermediate rounding.

**(d)** Holding x2 fixed, one unit more x1 multiplies odds by **e^0.8=2.22554** for the original model.

**(e)** For the original β, set z=0 with x1=3: `−3+2.4+0.5x2=0`, giving **x2=1.2**. If the question means the model after the update, the new boundary is instead **x2≈6.31585** at x1=3.

## N11 — Entropy, gain ratio and CART

### Question

![N11 original question](assets/subjective_questions/N11_1.png)

### Answer

There are **6 Yes and 4 No**. Sunny has 1 Yes/3 No; Overcast 3 Yes/0 No; Rain 2 Yes/1 No. Windy=No has 5 Yes/1 No; Windy=Yes has 1 Yes/3 No.

**(a)** Root entropy=`−0.6log₂0.6−0.4log₂0.4=0.970951 bits`. Root Gini=`1−0.6²−0.4²=0.48`.

**(b)** Child entropies for Outlook: Sunny H(1/4)=0.811278; Overcast0; Rain H(2/3)=0.918296.

`IG_Outlook=0.970951−[0.4(0.811278)+0.3(0)+0.3(0.918296)]=0.370951`.

`IG_Windy=0.970951−[0.6H(5/6)+0.4H(1/4)]=0.256426`.

**ID3 chooses Outlook**.

**(c)** SplitInfo_Outlook=`−0.4log₂0.4−2(0.3log₂0.3)=1.570951`; ratio=**0.236131**. SplitInfo_Windy=H(0.6)=0.970951; ratio=**0.264098**. By the paper's direct gain-ratio comparison, choose **Windy**.

**Convention note:** full C4.5-style selection can screen below-average information gain before comparing ratios. With only these two candidates, mean IG≈0.313689, which would exclude Windy and retain Outlook. The supplied numerical key uses direct gain-ratio comparison; the MCQ paper's Q47 explicitly uses a gain screen. State the rule when answering.

**(d)**

| Binary test | Left Yes/No | Right Yes/No | Weighted Gini |
|---|---|---|---:|
| Sunny vs rest | 1/3 | 5/1 | **0.316667** |
| Overcast vs rest | 3/0 | 3/4 | 0.342857 |
| Rain vs rest | 2/1 | 4/3 | 0.476190 |
| Windy No vs Yes | 5/1 | 1/3 | **0.316667** |

Example for Sunny: `(4/10)(0.375)+(6/10)(10/36)=0.316667`. **CART ties Sunny-versus-rest and Windy**; no tie-break is given.

## N12 — Regression-tree splits and pruning

### Question

![N12 original question](assets/subjective_questions/N12_1.png)

### Answer

**(a)** Root mean=(40+42+47+70+72+77)/6=**58**. Root SSE=`324+256+121+144+196+361=1402`.

**(b)** At each threshold, predict the mean on each side and sum squared residuals.

| Threshold | Left mean | Right mean | Child SSE sum |
|---:|---:|---:|---:|
| 1.5 | 40 | 61.6 | 1013.2 |
| 2.5 | 41 | 66.5 | 535 |
| 3.5 | 43 | 73 | **52** |
| 4.5 | 49.75 | 74.5 | 585.25 |
| 5.5 | 54.2 | 77 | 968.8 |

For threshold3.5, left SSE=9+1+16=26; right SSE=9+1+16=26. Best split: **x≤3.5**, weighted child MSE=52/6=**8.6667**.

**(c)** Use the **provided risk scale**, not raw SSE, in `R_α=R+αL`.

| Tree | α=0.02 | α=0.05 |
|---|---:|---:|
| T4 | 0.05+4α=**0.13** | 0.25 |
| T3 | 0.08+3α=0.14 | 0.23 |
| T2 | 0.12+2α=0.16 | **0.22** |
| T1 | 0.30+α=0.32 | 0.35 |

Choose **T4 at 0.02**, **T2 at 0.05**.

**(d)** Optimal-tree transitions: T4=T3 at **0.03**, T3=T2 at **0.04**, T2=T1 at **0.18**. Thus optimal ranges are T4 below0.03, T3 between0.03–0.04, T2 between0.04–0.18, T1 above0.18. At a crossover both minimise; a smaller-tree tie rule selects the simpler one. Other pairwise intersections are T4/T2=0.035, T4/T1≈0.08333, T3/T1=0.11; these are not transitions of the optimal lower envelope.

## N13 — Voting and OOB

### Question

![N13 original question](assets/subjective_questions/N13_1.png)

### Answer

**(a)** Individual hard predictions at0.5: [1,0,0], so **hard vote=0**. Average probability=(0.90+0.40+0.45)/3=0.583333, so **soft vote=1**.

**(b)** For n=10 replacement draws, omission probability=(9/10)¹⁰=**0.348678**. Expected inclusion fraction is 1−that=65.1322%.

**(c)** OOB rows: **T1 {C,F}; T2 {A,E}; T3 {D}**.

| Row | OOB prediction | True label | Correct? |
|---|---:|---:|---|
| A | 1 | 1 | Yes |
| B | None | 0 | Exclude from OOB score |
| C | 1 | 1 | Yes |
| D | 0 | 0 | Yes |
| E | 0 | 1 | No |
| F | 1 | 0 | No |

**OOB accuracy=3/5=60%**. B appears in every bootstrap sample and has no OOB prediction.

## N14 — Two boosting trees

### Question

![N14 original question](assets/subjective_questions/N14_1.png)

### Answer

**(a)** Regression mean **F0=11**, with residuals **[−7,−5,−3,3,5,7]**. MSE0=(49+25+9+9+25+49)/6=**27.6667**.

Tree1 splits x≤3.5: left residual mean=−5, right=+5. With α=0.5, **F1=[8.5,8.5,8.5,13.5,13.5,13.5]**.

New residuals **[−4.5,−2.5,−0.5,0.5,2.5,4.5]**. MSE1=(20.25+6.25+0.25+0.25+6.25+20.25)/6=**8.9167**.

Tree2 leaf means=−2.5 and +2.5. Therefore **F2=[7.25,7.25,7.25,14.75,14.75,14.75]**.

Residuals **[−3.25,−1.25,0.75,−0.75,1.25,3.25]**. MSE2=**4.22917**.

**(b)** Classification labels [0,0,0,1] give N1=1,N0=3. **F0=ln(1/3)=−1.098612**, **p0=0.25** for all rows.

**(c)** Targets y−p=**[−0.25,−0.25,−0.25,0.75]**. Split at x≤3.5 puts three zeros left and the positive right. All p(1−p)=0.1875.

Left correction `γL=(−0.75)/(3×0.1875)=−4/3`. Right correction `γR=0.75/0.1875=4`.

Scores: left=`−1.098612+0.5(−4/3)=−1.765279`; right=`−1.098612+0.5(4)=0.901388`.

New probabilities: **left≈0.14613; right≈0.71123**. These corrections use the BCE Newton leaf formula supplied in Q27.

## N15 — K-Means, silhouette and DBSCAN

### Question

![N15 original question](assets/subjective_questions/N15_1.png)

### Answer

**(a)** Start μ1=A=(1,1), μ2=B=(2,1). Compare squared Euclidean distances for assignments.

| Iteration | Cluster1 | Cluster2 | Updated μ1 | Updated μ2 |
|---|---|---|---|---|
| 1 | A,C | B,D,E,F | (1,1.5) | (5.25,4.25) |
| 2 | A,B,C | D,E,F | (4/3,4/3) | (19/3,16/3) |
| 3 | A,B,C | D,E,F | Unchanged | Unchanged |

First iteration: A,C are closer to A; B,D,E,F are closer to B. On iteration2, B moves left (distance²1.25 versus12.25), while the other memberships stay. Iteration3 confirms convergence.

**(b)** For cluster1, squared distances are 2/9,5/9,5/9: total4/3. Cluster2 has the same pattern. **WCSS=8/3=2.6667**.

**(c)** For B=(2,1), same-cluster distances to A,C are 1 and √2. **a_B=(1+√2)/2=1.207107**.

Other-cluster distances to D,E,F are √32,√41,√41. **b_B=(√32+2√41)/3=6.154368**.

**s_B=(b_B−a_B)/b_B≈0.803862**: B is well clustered.

**(d)** DBSCAN ε=1.0, MinPts=3, including self and distance exactly ε:

| Point | Position | Neighbour count | Type | Cluster |
|---|---:|---:|---|---|
| P1 | 1 | 2 | Border | 1 |
| P2 | 2 | 3 | Core | 1 |
| P3 | 2.5 | 3 | Core | 1 |
| P4 | 3.2 | 2 | Border | 1 |
| P5 | 6 | 1 | Noise | — |
| P6 | 8 | 2 | Border | 2 |
| P7 | 8.6 | 4 | Core | 2 |
| P8 | 9.1 | 3 | Core | 2 |
| P9 | 9.5 | 3 | Core | 2 |
| P10 | 15 | 1 | Noise | — |

Cluster1={1,2,2.5,3.2}; cluster2={8,8.6,9.1,9.5}; noise={6,15}. Cluster numbers are arbitrary. A border point need not meet MinPts itself: it only needs to be within ε of a core point.
