# Advanced Machine Learning (AML) — Complete Worksheets Topic, Subtopic & Key Messages Index

A complete, structured syllabus compiled directly from all **21 lecture worksheets** in [`02_Worksheets/`](../02_Worksheets/) (Lectures **00–19** and **21**), plus the corresponding **Lab 20** topic module from [`04_Notebooks/`](../04_Notebooks/Lab_20_KMeans_Clustering/solved/Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb).

---

## Quick Topic Index

| Worksheet | Main Topic | Core Focus |
| :--- | :--- | :--- |
| [Worksheet 00](../02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf) | **Foundations: From Code to Learning** | Traditional Code vs. AI/ML/DL, Data Types, 4 Learning Paradigms, Core Tasks |
| [Worksheet 01](../02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf) | **ML Project Lifecycle (Part 1)** | Problem Definition, Data Collection, EDA, Missing Data, Scaling, Encoding |
| [Worksheet 02](../02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf) | **ML Project Lifecycle (Part 2)** | Data Splitting, Feature Engineering, Baselines, Training Loop, Deployment & Drift |
| [Worksheet 03](../02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf) | **Simple Linear Regression (OLS)** | Residuals, Loss Functions, Closed-Form Derivation ($m, c$), Hand Calculations |
| [Worksheet 04](../02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf) | **Multiple Linear Regression (OLS)** | Design Matrix, Vectorized Loss, Matrix Calculus Identities, Normal Equation, $O(k^3)$ |
| [Worksheet 05](../02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf) | **Batch Gradient Descent for MLR** | Why OLS Fails, Gradient Geometry, BGD Derivation, Epochs & Learning Rate Tuning |
| [Worksheet 06](../02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf) | **Stochastic & Mini-Batch GD** | SGD Mechanics, Shuffling, Mini-Batch Parallelism, BGD vs. SGD vs. MBGD |
| [Worksheet 07](../02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf) | **Regression & Classification Metrics** | MAE, MAPE, MSE, RMSE, $R^2$, Adjusted $R^2$, Confusion Matrix, Precision, Recall, F1, Averages |
| [Worksheet 08](../02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf) | **Polynomial Regression & OLS Assumptions** | Feature Space Mapping, Overfitting, 5 OLS Assumptions, Singularity Proof |
| [Worksheet 09](../02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf) | **Bias, Variance & Bias–Variance Tradeoff** | $Y=f(x)+\varepsilon$, Estimator Randomness, MSE Decomposition, Learning Curves & CV |
| [Worksheet 10](../02_Worksheets/Worksheet_10_Feature_Selection.pdf) | **Feature Selection** | Relevant/Redundant/Irrelevant Features, Filters, Wrappers (Forward/Backward), Leakage |
| [Worksheet 11](../02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf) | **Dimensionality Reduction & PCA** | Feature Extraction vs. Selection, Mean Centering, Covariance, Eigenvectors, Projections |
| [Worksheet 12](../02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf) | **Regularization ($L_1$ Lasso & $L_2$ Ridge)** | Overfitting Coefficients, Ridge Shrinkage & Circle Constraint, Lasso Sparsity & Diamond Geometry |
| [Worksheet 13](../02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf) | **Time Series Analysis** | Trend/Seasonality/Noise, Stationarity, Lags, Differencing, AR($p$), ACF/PACF, MA($q$) |
| [Worksheet 14](../02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf) | **MLE & Logistic Regression** | Probability vs. Likelihood, MLE, Linear Score, Sigmoid, Bernoulli Model, Binary Cross-Entropy |
| [Worksheet 15](../02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf) | **GD on Logistic Regression & Multiclass** | Chain Rule & $(\hat{p}-y)x$, Batch Updates, OvR, Softmax, Multiclass Cross-Entropy, Log-Odds |
| [Worksheet 16](../02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf) | **Decision Trees Part I (CART)** | Learned If-Else Rules, Gini Impurity, Categorical & Midpoint Splits, CART Regression (MSE) |
| [Worksheet 17](../02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf) | **Decision Trees Part II (ID3 & Pruning)** | Shannon Entropy, Information Gain, CART vs. ID3, Overfitting, Pre-Pruning & Post-Pruning ($\alpha$) |
| [Worksheet 18](../02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf) | **Ensemble Techniques Part 1** | Hard/Soft Voting, Stacking (OOF), Bagging, Random Forest, Out-of-Bag (OOB), Extra Trees |
| [Worksheet 19](../02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf) | **Ensemble Learning Part 2 (Boosting)** | Sequential Residual Corrections, Gradient Boosting (Regression & Classification), Log-Odds & Newton Step |
| *Module 20 (Lab Only)* | **K-Means Clustering** | *Covered in [Lab 20 Notebook](../04_Notebooks/Lab_20_KMeans_Clustering/solved/Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb) (no PDF worksheet in Drive)* |
| [Worksheet 21](../02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf) | **DBSCAN & Introduction to GMM** | Core/Border/Noise Points, $(\varepsilon, \text{MinPts})$, Density Reachability/Connectivity, Hard vs. Soft Clustering |

---

## Detailed Breakdown by Worksheet

### Worksheet 00: Setting the Foundation — From Code to Learning
**File:** [Worksheet_00_Foundations_From_Code_to_Learning.pdf](../02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf)

- **Topics & Subtopics:**
  - **Part 1 — The Starting Point: Traditional Programming**
    - Definition & mechanics (`Data + Rules -> Answers`)
    - Structural fragility of hard-coded rules when real-world inputs change (spam filter example)
  - **Part 2 — The Umbrella: Artificial Intelligence (AI)**
    - AI as the overarching aspiration of human-like adaptability
    - Sub-domains inside AI: ML, Search, NLP, Computer Vision, Robotics (including non-learning AI systems)
  - **Part 3 — The Engine: Machine Learning (ML)**
    - The Paradigm Flip (`Data + Answers -> Rules`)
    - Generalizing from historical labelled examples to unseen data
  - **Part 4 — The Deep Dive: Deep Learning (DL)**
    - Structured vs. unstructured data (pixels, raw audio, text)
    - Solving the feature-engineering bottleneck with sequential hidden layers ($DL \subset ML \subset AI$)
  - **Part 5 — The Fuel: Labelled vs. Unlabelled Data**
    - Ground-truth labels vs. raw unlabelled inputs; real-world cost of expert human labelling
  - **Part 6 — The Strategies: Four Types of Learning**
    - 1. Supervised Learning (teacher-guided mapping)
    - 2. Unsupervised Learning (self-organized structure discovery)
    - 3. Semi-Supervised Learning (practical hybrid: propagating sparse labels across large unlabelled sets, e.g., Google Photos)
    - 4. Reinforcement Learning (trial & error in an unknown environment via rewards and penalties)
  - **Part 7 — The Objectives: Core AI Tasks**
    - Task A: Regression (continuous numerical prediction: Linear Regression, SVR, Decision Tree Regression, Random Forest Regression)
    - Task B: Classification (discrete category/class boundaries)
- **Key Messages & Takeaways:**
  - Traditional programs cannot adapt dynamically without manual intervention; ML flips `Data + Rules -> Answers` into `Data + Answers -> Rules`.
  - Deep Learning solves the feature-engineering bottleneck for raw unstructured data via hierarchical representations ($DL \subset ML \subset AI$).
  - The presence or absence of ground-truth labels—and whether an agent must explore an unknown environment—determines which learning paradigm applies.

---

### Worksheet 01: The ML Project Lifecycle (Part 1)
**File:** [Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf](../02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf)

- **Topics & Subtopics:**
  - **Part 1 — Defining the Problem (The Foundation)**
    - Five-step blueprint: Understand the problem, Set quantifiable goals, Assess ML suitability, Identify constraints (e.g., GDPR), Align stakeholders
    - Converting vague business requests into rigorous ML objectives
  - **Part 2 — Data Collection (Sourcing the Fuel)**
    - Internal databases, APIs, scraping, and labelling
    - Data structure types (Structured, Unstructured, Semi-Structured, Time-Series) and feature types (Numerical, Categorical Nominal/Ordinal)
  - **Part 3 — Exploratory Data Analysis (EDA)**
    - 7 core checks: Dataset structure, Missing values (random vs. systematic), Outliers, Duplicates, Distributions (Normal vs. Skewed), Relationships/Redundancy, Class imbalance
    - Univariate analysis (histograms, box plots, mean, median, IQR) vs. multivariate checks
  - **Part 4 — Data Preprocessing (The Real Engineering Work)**
    - Step 1: Handling missing values
    - Step 2: Handling inconsistent data
    - Step 3: Feature scaling — Min-Max Scaling, Z-Score Standardization, Max-Abs Scaling, Robust Scaling (Median & IQR walkthrough)
    - Step 4: Categorical encoding — Ordinal, One-Hot, Binary, and Label encoding (avoiding false mathematical ordering)
- **Key Messages & Takeaways:**
  - *Garbage In = Garbage Out:* Never touch model code until you have a quantified target, confirmed data access, and stakeholder agreement.
  - Skip EDA and you risk training silently on missing values, outliers, duplicates, and imbalanced classes where accuracy lies.
  - Match the scaler to the data (Min-Max for bounded/clean, Z-Score for Gaussian, Robust for outliers, Max-Abs for sparse) and match the encoder to cardinality and algorithm type.

---

### Worksheet 02: The ML Project Lifecycle (Part 2)
**File:** [Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf](../02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf)

- **Topics & Subtopics:**
  - **Phase 5 — Data Splitting (The Golden Barrier)**
    - Train / Validation / Test partitioning; preventing data leakage
  - **Phase 6 — Feature Engineering (Crafting Perspective)**
    - 1. Feature Creation (domain knowledge, threshold binning, interaction terms)
    - 2. Feature Selection (Filter methods, Embedded methods)
  - **Phase 7 — Baseline Establishment (The Performance Floor)**
    - Technical vs. business benchmarks
  - **Phase 8 — The Modeling Loop (Select, Tune & Train)**
    - Hyperparameters (`max_depth`, `learning_rate`)
    - Iterative training loop: Initialize $\to$ Forward Pass $\to$ Compute Loss $\to$ Backward Pass (Gradient Descent) $\to$ Convergence Check
  - **Phase 9 — Offline Evaluation (The Final Exam)**
    - Technical regression metrics (MAE, RMSE, $R^2$) vs. business metric mapping
  - **Phase 10 — Model Deployment (Into the Wild)**
    - Model exporting & serialization; infrastructure pathways (API, Cloud, Edge); ingestion strategies (Batch vs. Real-Time)
  - **Phase 11 — Post-Deployment (The Living System)**
    - Live monitoring, data/concept drift, Periodic vs. Triggered retraining
  - **The Complete Macro Loop (Steps 1–10 synthesis)**
- **Key Messages & Takeaways:**
  - **Split FIRST, engineer SECOND:** The Test Set is sacred—touch it only once at the very end, or data leakage invalidates all metrics.
  - Quality features empower simple algorithms; if a complex model cannot beat a simple baseline, its cost and complexity are wasted.
  - A deployed model is a living mathematical system that degrades under drift and requires continuous monitoring and retraining.

---

### Worksheet 03: Simple Linear Regression Using the OLS Method
**File:** [Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf](../02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf)

- **Topics & Subtopics:**
  - **Section 1 — Storyline: From Data to a Prediction Question** ($\hat{y} = mx + c$ components)
  - **Section 2 — Infinite Candidate Models** (how changing $m$ and $c$ generates infinitely many lines)
  - **Section 3 — Extension to Two Input Variables** ($\hat{y} = m_1 x_1 + m_2 x_2 + c$)
  - **Section 4 — Formal Notation: Residuals and Errors** ($e_i = y_i - \hat{y}_i$)
  - **Section 5 — Building the Loss Function (Three Attempts)**
    - Signed error ($\sum e_i$, cancellation failure), Absolute error ($|e|$, sharp corner / non-differentiable at $0$, outlier robustness), Squared error ($e^2$, smooth & differentiable, outlier sensitivity)
  - **Section 6 — Closed-Form vs. Iterative Solutions**
  - **Section 7 — Visualizing the Error Surface** ($E(m,c)$ 3D bowl)
  - **Section 8 — Deriving the Intercept $c$ (Equation 1)** ($c = \bar{y} - m\bar{x}$)
  - **Section 9 — Deriving the Slope $m$ (Equation 2)** (Covariance of $x,y$ divided by Variance of $x$)
  - **Section 10 — The Final OLS Model**
  - **Section 11 — Numerical Practice: OLS by Hand**
  - **Section 12 — Conceptual Wrap-Up: Why OLS?**
- **Key Messages & Takeaways:**
  - Squared error wins for OLS because it is non-negative (no cancellation), smoothly differentiable everywhere, and strictly penalizes large errors (at the cost of outlier sensitivity).
  - The best-fit OLS line **always passes through $(\bar{x}, \bar{y})$**, the mean center of the data.
  - The OLS slope formula requires nonzero variance in $x$; if every input is identical, no meaningful slope exists.

---

### Worksheet 04: Multiple Linear Regression Using the OLS Method
**File:** [Worksheet_04_Multiple_Linear_Regression_OLS.pdf](../02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf)

- **Topics & Subtopics:**
  - **Section 1–2 — MLR Dataset & Per-Row Prediction Equations** (hyperplane in $m$ dimensions)
  - **Section 3 — Converting to Matrix Form** ($\hat{y} = X\beta$, design matrix $X$ with intercept column of $1$s)
  - **Section 4–5 — Residual Vector & Vectorized Loss** ($e = y - X\beta$, $L(\beta) = e^\top e$)
  - **Section 6 — Expanding the Loss Function** ($y^\top y - 2y^\top X\beta + \beta^\top X^\top X\beta$)
  - **Section 7–10 — Matrix Calculus Identities**
    - Identity 1: Derivative of a constant w.r.t. $\beta$ ($0$)
    - Identity 2: Derivative of a linear form $a^\top\beta$ ($a$)
    - Identity 3: Derivative of a quadratic form $\beta^\top A\beta$ ($2A\beta$)
  - **Section 11 — Differentiating the Expanded Loss & Normal Equation** ($X^\top X\beta = X^\top y \implies \beta^* = (X^\top X)^{-1}X^\top y$)
  - **Section 12 — When Does the Closed-Form Solution Work?** (invertibility & perfect multicollinearity)
  - **Section 13–14 — Computational Limitation & Proof of $O(k^3)$ Inverse Complexity** (Gauss–Jordan nested loops)
  - **Section 15 — Complete MLR-OLS Synthesis & Numerical Hand Practice**
- **Key Messages & Takeaways:**
  - Matrix notation compresses all $n$ equations into $\hat{y} = X\beta$ and yields a convex quadratic loss with a unique global minimum when $X^\top X$ is invertible.
  - Perfect multicollinearity (linearly dependent columns) makes $X^\top X$ singular so the inverse does not exist.
  - Matrix inversion scales as $O(k^3)$ (or $O(m^3)$ in feature count), motivating iterative optimization (Gradient Descent) for high-dimensional datasets.

---

### Worksheet 05: Batch Gradient Descent for Multiple Linear Regression
**File:** [Worksheet_05_Batch_Gradient_Descent_MLR.pdf](../02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf)

- **Topics & Subtopics:**
  - **Section 1 — Why OLS Is Not Enough** (computational cost for large $d$ and singular $X^\top X$ under collinearity)
  - **Section 2 — Introduction to Gradient Descent** (gradient vector $\nabla L$, steepest ascent vs. steepest descent, simultaneous vector updates)
  - **Section 3 — Deriving the Batch Gradient Descent Update for MSE** ($\nabla L = \frac{2}{n} X^\top (X\theta - y)$ and $\theta_{\text{new}} = \theta_{\text{old}} - \alpha \nabla L$)
  - **Section 4 — Worked Example on the NST Student Dataset** (impact of unscaled features on parameter updates)
  - **Section 5 — Epochs and the Full Training Loop** (convex zero-init vs. neural-network random-init)
  - **Section 6 — Learning Rate ($\alpha$), Hyperparameter Tuning & Trade-offs** ($\alpha$ too small, too large, well chosen; log-scale validation search)
- **Key Messages & Takeaways:**
  - The gradient points in the direction of steepest increase, so moving in $-\nabla L$ reduces loss; for convex MSE, any start converges to the global minimum if $\alpha$ is well chosen.
  - It is called **Batch** Gradient Descent because every single training example contributes to every parameter update step.
  - **Feature scaling is essential** before Gradient Descent so large-magnitude features do not dominate the gradient and slow or destabilize convergence.

---

### Worksheet 06: Stochastic & Mini-Batch Gradient Descent
**File:** [Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf](../02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf)

- **Topics & Subtopics:**
  - **Section 1 — Revision and Motivation** (slow feedback, memory/I/O pressure, redundant work in BGD)
  - **Section 2 — Stochastic Gradient Descent (SGD)** (1 sample per update, shuffling per epoch, constant vs. decaying learning rate $\alpha$)
  - **Section 3–4 — Mathematical & Visual Comparison: Batch GD vs. SGD** (smooth descent vs. noisy zig-zag convergence)
  - **Section 5–6 — Dry Run Example & Pseudocode** (avoiding the accidental gradient-accumulation bug)
  - **Section 7–8 — Advantages & Limitations of SGD** (fast first update, low memory, scalability, noisy exploration vs. variance/oscillation)
  - **Section 9–11 — Mini-Batch Gradient Descent** (batch size $b$, powers of 2, GPU parallel utilization, memory efficiency, dry run)
  - **Section 12 — Comprehensive Comparison (BGD vs. SGD vs. Mini-Batch)**
- **Key Messages & Takeaways:**
  - One SGD epoch over $m$ samples performs $m$ updates (vs. $1$ update in BGD); **shuffling at each epoch** is mandatory to prevent biased update cycles.
  - Batch GD is accurate but slow to update; SGD updates rapidly with noisy steps; **Mini-Batch GD** is the practical sweet spot maximizing GPU hardware parallelism.

---

### Worksheet 07: Regression and Classification Evaluation Metrics
**File:** [Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf](../02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf)

- **Topics & Subtopics:**
  - **Part 1 — Regression Evaluation Metrics**
    - Section 1: Training loss vs. evaluation metric (context determines role)
    - Section 2: Signed residuals ($e_i = y_i - \hat{y}_i$)
    - Section 3: MAE, MAPE, MSE, and RMSE
    - Section 4: $R^2$ derived from the Mean-Only Baseline (TSS vs. RSS)
    - Section 5: $R^2$ limitations and Adjusted $R^2$ (penalizing extra predictors via $(n-1)/(n-p-1)$)
  - **Part 2 — Classification Evaluation Metrics**
    - Section 6: Bridge from error size (regression) to error identity (classification)
    - Section 7: Multiclass accuracy & the Confusion Matrix (rows = actual, columns = predicted)
    - Section 8: Focused Binary View — TP, FP, FN, TN, Precision, Recall (TPR), and F1
    - Section 9: Macro, Weighted, and Micro Averages
    - Section 10: Metric Choice and Final Synthesis
- **Key Messages & Takeaways:**
  - **Regression errors have size; classification errors have identity.** Context determines whether MSE is a training loss or an evaluation metric.
  - Training $R^2$ never decreases when adding predictors—even noise—so **Adjusted $R^2$** is needed to penalize complexity.
  - Never pick the metric that looks highest; pick the metric aligned with the cost of errors for the real-world decision.

---

### Worksheet 08: Polynomial Regression & Assumptions of Linear Regression
**File:** [Worksheet_08_Polynomial_Regression_and_Assumptions.pdf](../02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf)

- **Topics & Subtopics:**
  - **Part I — Polynomial Regression**
    - Section 1: Why straight lines fail on curved relationships
    - Section 2: Creating polynomial features ($x^2, x^3, \dots, x^d$)
    - Section 3: 3D mental model (a 2D curve becomes a linear plane in higher-dimensional feature space)
    - Section 4: Generalizing to higher degrees & overfitting risk
  - **Part II — The Five Assumptions of Linear Regression**
    - Section 5: Assumption 1 — Linearity (residual plots, adding polynomial terms)
    - Section 6: Assumption 2 — Normality of Residuals
    - Section 7: Assumption 3 — Homoscedasticity (constant residual variance; log/sqrt transforms)
    - Section 8: Assumption 4 — No Autocorrelation of Errors
    - Section 9: Assumption 5 — No (or little) Multicollinearity (inference vs. prediction; perfect multicollinearity & proof that $X^\top X$ is singular)
    - Section 10: Closing Summary
- **Key Messages & Takeaways:**
  - Polynomial Regression is **not a new algorithm**—it is linear regression in a transformed coordinate system, still linear in parameters $\beta$.
  - For **prediction only**, multicollinearity is less harmful; for **inference** (interpreting feature weights), multicollinearity makes coefficients unreliable.
  - Linearly dependent columns guarantee $\det(X^\top X) = 0$, breaking the Normal Equation.

---

### Worksheet 09: Bias, Variance and the Bias–Variance Tradeoff
**File:** [Worksheet_09_Bias_Variance_and_Tradeoff.pdf](../02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf)

- **Topics & Subtopics:**
  - **Part I — Understanding Bias and Variance**
    - Section 1: True signal + noise ($Y = f(x) + \varepsilon$)
    - Section 2: The Estimator $\hat{f}(x)$ as a Random Variable across sample datasets
    - Section 3: "God's-Eye View" simulation (low-degree line vs. high-degree curve)
    - Section 4: The Bias–Variance Tradeoff (complexity U-curve)
    - Section 5: Mathematical definitions of Bias and Variance
    - Section 6: MSE and the Bias–Variance Decomposition ($\text{MSE} = \text{Bias}^2 + \text{Variance} + \text{Var}(\varepsilon)$)
    - Section 7: Dartboard graphical illustration (4 bias/variance quadrants)
  - **Part II — Bridging Theory with Practice**
    - Section 8: Mathematical world (true $f(x)$ known) vs. Real world (single sample dataset)
    - Section 9: Diagnosing High Bias (Underfitting) vs. High Variance (Overfitting)
    - Section 10: Train/Validation/Test splits as practical diagnostics
    - Section 11: Cross-Validation as a stability/variance meter
    - Section 12: Learning Curves (training vs. validation error trajectories)
    - Section 13: Final Takeaway
- **Key Messages & Takeaways:**
  - $\hat{f}(x)$ is a random variable because changing the training sample changes the learned model.
  - Total expected prediction error decomposes into **reducible error** ($\text{Bias}^2 + \text{Variance}$) and **irreducible noise** ($\sigma^2 = \text{Var}(\varepsilon)$).
  - True mathematical Bias and Variance cannot be computed in the real world (since $f(x)$ is unknown), so we diagnose them via **train-vs-validation gaps**, **Cross-Validation variance**, and **learning curves**.

---

### Worksheet 10: Feature Selection
**File:** [Worksheet_10_Feature_Selection.pdf](../02_Worksheets/Worksheet_10_Feature_Selection.pdf)

- **Topics & Subtopics:**
  - **Part I — Why Feature Selection?**
    - Section 1–2: Relevant, redundant, and irrelevant features; selection vs. transformation
    - Section 3: Generalization, bias–variance link, computation, memory, interpretability, and coefficient stability
    - Section 4: Filter methods vs. Wrapper methods
  - **Part II — Filter Methods**
    - Section 5: Filter intuition & duplicate removal (checking for post-target leakage columns)
    - Section 6: Variance Threshold (constant/near-constant features)
    - Section 7: Pearson correlation with target (including nonlinear $r_{XY}=0$ counterexamples)
    - Section 8: Correlation among input features & Filter summary
  - **Part III — Wrapper Methods**
    - Section 9: The Wrapper Loop (generate subset $\to$ train $\to$ validate $\to$ iterate)
    - Section 10: Exhaustive Feature Selection (and overfitting the validation set)
    - Section 11: Backward Elimination (greedy limitation)
    - Section 12: Sequential Forward Selection (when forward vs. backward is natural)
  - **Part IV — Choosing a Method & Validating the Decision**
    - Section 13: Direct comparison & hybrid filter-then-wrapper strategy
    - Section 14–15: Validation discipline (avoiding selection leakage; selected subset depends on model/metric)
    - Section 16: 8-step End-to-End Feature-Selection Workflow
- **Key Messages & Takeaways:**
  - "Most important feature" is not universal—it depends on the target, model, evaluation metric, and co-occurring features.
  - Filter methods are fast and model-agnostic but miss feature interactions and nonlinearities (Pearson $r=0$ can still be perfectly predictive).
  - **All feature selection must occur inside validation/cross-validation**; compare against an all-feature baseline and touch the test set only once.

---

### Worksheet 11: Dimensionality Reduction and PCA
**File:** [Worksheet_11_Dimensionality_Reduction_and_PCA.pdf](../02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf)

- **Topics & Subtopics:**
  - **Part I — Why Dimensionality Reduction?**
    - Section 1: Curse of dimensionality, feature selection vs. feature extraction, what PCA is
  - **Part II — Building Blocks for PCA**
    - Section 2: Data matrix notation, Step 1: Mean centering (and when to standardize), rotating axes onto diagonal variance, projection & variance maximization objective
    - Refresher: covariance matrix, eigenvalues, and eigenvectors
  - **Part III — Understanding Covariance**
    - Section 3: How centered features move together (diagonal variances vs. off-diagonal covariances)
  - **Part IV — Finding the Principal Components**
    - Section 4: Eigenvalues & eigenvectors of covariance matrix $S$, ordering components by variance explained, selecting $k$ & projecting, complete $2\times 2$ numerical walkthrough
  - **Part V — Complete PCA Procedure & Practical Decisions**
    - Section 5: 8-step split-safe PCA workflow, choosing $k$ (explained variance / scree / downstream validation), when PCA struggles, what PCA loses (interpretability, target supervision), PCA vs. feature selection
- **Key Messages & Takeaways:**
  - Feature selection keeps original axes; **PCA extracts new rotated orthogonal axes** maximizing captured variance.
  - Each eigenvalue of $S$ equals the exact variance captured along its corresponding principal direction.
  - Fit centering/scaling and PCA eigenvectors **only on training data**, then transform validation/test sets using stored training statistics.

---

### Worksheet 12: Regularization ($L_1$ and $L_2$)
**File:** [Worksheet_12_Regularization_Ridge_and_Lasso.pdf](../02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf)

- **Topics & Subtopics:**
  - **Part I — The Problem of Overfitting** (large coefficients as a symptom of overfitting; adding a penalty term)
  - **Part II — $L_2$ Regularization: Ridge Regression**
    - Closed-form 2D derivation & $N$-dimensional Normal Equation $(X^\top X + \lambda I)^{-1}X^\top y$
    - Six key properties: asymptotic non-zero shrinkage, asymmetric shrinkage of larger weights, bias–variance trade-off, geometric loss shifting toward origin, circular constraint boundary ("Ridge"), $N \ge 2$ heuristic
  - **Part III — $L_1$ Regularization: Lasso Regression**
    - $L_1$ penalty ($\lambda \sum |w_j|$), diamond constraint geometry, non-differentiability at $0$ (coordinate descent)
    - Mathematical proof of sparsity ($\lambda$ subtracting in the numerator forces exact zeros)
  - **Part IV — Side-by-Side Comparison & Practical Considerations**
    - Dense (Ridge) vs. Sparse (Lasso / automatic feature selection)
    - Tuning $\lambda$ via $k$-fold CV ($\lambda_{\min}$ vs. $\lambda_{\text{1SE}}$)
    - Standardization requirement before applying penalty; never regularizing the intercept
- **Key Messages & Takeaways:**
  - **Ridge ($L_2$)** places $\lambda$ in the denominator (division): coefficients shrink toward zero asymptotically and **all features remain** (stabilization tool).
  - **Lasso ($L_1$)** places $\lambda$ in the numerator (subtraction) with sharp diamond corners on the axes: irrelevant weights are driven to **exact zero** (automatic feature selection).
  - Always **standardize features** (using training-set mean and std) so penalties treat units fairly, and never regularize the intercept.

---

### Worksheet 13: Time Series Analysis
**File:** [Worksheet_13_Time_Series_Analysis.pdf](../02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf)

- **Topics & Subtopics:**
  - **Part I — Why Time Matters**
    - Violating the i.i.d. assumption; why random shuffling & standard CV break temporal data
    - Components of a time series: Trend, Seasonality, Noise (Residuals / Random Shocks)
  - **Part II — Making Data Ready for Forecasting**
    - Stationarity (constant mean, variance, autocovariance)
    - Lags ($Y_{t-1}, \dots, Y_{t-k}$) as regression features
    - Lag Differencing ($\Delta Y_t = Y_t - Y_{t-1}$) to remove trend
  - **Part III — Building Forecasting Models**
    - Autoregressive models $\text{AR}(p)$ (momentum from past values)
    - Autocorrelation Function (ACF — total direct + indirect correlation) vs. Partial Autocorrelation Function (PACF — direct lag effect via confidence bands to select $p$)
  - **Part IV — Modeling External Shocks**
    - Moving Average models $\text{MA}(q)$ (learning from past forecast errors/shocks); bridge to ARMA/ARIMA
- **Key Messages & Takeaways:**
  - Time series data violates row-independence: **never shuffle** temporal data.
  - Most real-world series are non-stationary; **lag differencing** removes trends to stabilize the mean before forecasting.
  - **AR($p$)** models momentum from past values (order $p$ read from **PACF**); **MA($q$)** models decaying external shocks from past errors.

---

### Worksheet 14: Maximum Likelihood Estimation (MLE) and Logistic Regression
**File:** [Worksheet_14_MLE_and_Logistic_Regression.pdf](../02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf)

- **Topics & Subtopics:**
  - **Part I — From Probability to Maximum Likelihood**
    - Section 1–3: Probability (parameter fixed, data uncertain) vs. Likelihood (data fixed, parameter varies) and MLE
  - **Part II — From a Linear Score to a Class Probability**
    - Section 4–6: Why accuracy alone & hard step functions fail for gradient-based training
    - Section 7–8: Linear score $z = X\beta$, decision boundary $z=0$, and the Sigmoid function $\sigma(z) = \frac{1}{1+e^{-z}}$
  - **Part III — From Bernoulli Likelihood to Binary Cross-Entropy (BCE)**
    - Section 9–12: Bernoulli PMF term $p^y(1-p)^{1-y}$ and dataset likelihood product
    - Section 13–15: Log-likelihood stability, negating & averaging to derive BCE, and BCE loss behavior
  - **Part IV — What the Objective Means for Training**
    - Section 16–18: Convexity of BCE (bowl-shaped, no bad local minima—yet still requires iterative optimization rather than closed form), misconception checks, and end-to-end 8-step story
- **Key Messages & Takeaways:**
  - **MLE** chooses parameters that make the actually observed data most likely.
  - **Binary Cross-Entropy is the negative average Bernoulli log-likelihood** of the sigmoid probability model—measuring *how much probability the model assigned to the truth*, not just whether it crossed $0.5$.
  - *"Convex" describes objective shape (unique global bowl), not algebraic closed-form solvability.*

---

### Worksheet 15: Gradient Descent on Logistic Regression and Multiclass Classification
**File:** [Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf](../02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf)

- **Topics & Subtopics:**
  - **Part I — From Binary Cross-Entropy to the Per-Example Gradient**
    - Section 1–5: Dependency chain ($z \to \hat{p} \to \text{BCE}$), derivatives of BCE & sigmoid, and chain-rule collapse to $(\hat{p}_i - y_i)x_{ij}$
  - **Part II — From One Correction to Batch Gradient Descent**
    - Section 6–7: Vectorized gradient $\frac{1}{n}X^\top(\hat{p}-y)$, simultaneous parameter updates, complete numerical step
  - **Part III — Extending Logistic Regression to Multiclass**
    - Section 8–10: Binary vs. multiclass vs. multilabel; One-vs-Rest (OvR) independent binary models & interpretation (probabilities do not sum to $1$)
    - Section 11–14: Multinomial / Softmax Regression, step-by-step Softmax probabilities, Multiclass Cross-Entropy from one-hot labels ($-\log \hat{p}_{\text{true}}$), choosing OvR vs. Softmax
  - **Part IV — Assumptions, Feature Maps & Unified Training Loop**
    - Section 15–17: Linearity in log-odds, nonlinear boundaries via polynomial features, regularization, and unified 6-step loop
- **Key Messages & Takeaways:**
  - Thanks to the sigmoid-BCE pairing, the complex chain rule collapses cleanly to **prediction minus target** times the feature: $(\hat{p}-y)x$.
  - **OvR** trains $K$ independent binary classifiers (scores need not sum to 1); **Softmax** trains one joint $K$-class probability distribution that sums to 1.
  - Logistic regression assumes **linearity in log-odds**—polynomial features curve the boundary without changing the output probability rule.

---

### Worksheet 16: Decision Trees Part I — Learned Rules and CART
**File:** [Worksheet_16_Decision_Trees_Part_I_CART.pdf](../02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf)

- **Topics & Subtopics:**
  - **1. Opening Scenario — Predicting Student Placement** (nested `if-else` routing & axis-aligned decision regions)
  - **2. What Is a Decision Tree and Why Do We Need It?**
  - **3. CART Classification**
    - 3A–3C: Employment dataset, Gini Impurity criterion, categorical splits vs. numerical midpoint thresholds
    - Complete tree-growing dry run & reaching pure leaves ($J_G = 0$)
    - 3F: Fruit-basket intuition for Gini impurity ($1 - \sum p_k^2$: independent random-label mismatch probability vs. majority-class error rate)
  - **4. CART Regression**
    - Predicting numerical scores using weighted child **MSE** reduction ($J_{\text{MSE}} = \frac{n_Y}{n}\text{MSE}_Y + \frac{n_N}{n}\text{MSE}_N$)
    - Handling tied input values; constant leaf predictions (leaf target mean); regression dry run
  - **5. Advantages & Disadvantages of Decision Trees** (interpretability vs. overfitting / high variance)
- **Key Messages & Takeaways:**
  - Answering "Yes" to an input split condition routes rows down a branch—it does not mean the target is class 1; a later split affects **only its own branch**.
  - **Gini impurity** measures random-label mismatch probability (binary max $0.5$, pure $0$), *not* majority-class classification error.
  - Child impurity scores must always be **weighted by child sample counts**; in regression, a leaf outputs the **mean** of its training targets because the mean minimizes MSE.

---

### Worksheet 17: Decision Trees Part II — ID3 and Controlling Tree Size
**File:** [Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf](../02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf)

- **Topics & Subtopics:**
  - **Part I — From CART to ID3**
  - **Part II — ID3 Using Employment Data**
    - Shannon Entropy ($H$), Parent vs. Child Entropy, Weighted Child Entropy, and **Information Gain** ($IG$)
    - Multi-way categorical splitting (one branch per category) & conflicting-label ties
  - **Part III — Comparing CART and Basic ID3** (binary vs. multi-way splits; Gini/MSE vs. Entropy; categorical-only limitation of basic ID3 vs. C4.5)
  - **Part IV — Overfitting and Underfitting in Trees** (why deeper trees can memorize noise or stall on conflicting labels; choosing size via validation)
  - **Part V — Pre-Pruning Techniques** (`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `max_features`, `min_impurity_decrease`)
  - **Part VI — Post-Pruning**
    - Cost-Complexity Pruning ($R_\alpha(T) = R(T) + \alpha |T|$) and tuning $\alpha$ on validation data
    - Reduced-Error Pruning (bottom-up validation check replacing branches with majority-class leaves)
  - **Part VII — Closing Practice**
- **Key Messages & Takeaways:**
  - Basic **ID3** selects categorical multi-way splits that maximize **Information Gain** (largest entropy reduction); **CART** uses binary splits on both categorical and numerical features.
  - A deep tree is not automatically bad and a small tree is not automatically good—**always use validation data** (never repeated test-set checks) to choose stopping rules or pruning $\alpha$.

---

### Worksheet 18: Ensemble Techniques (Part 1) — Combining Predictions, Bagging & Random Forest
**File:** [Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf](../02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf)

- **Topics & Subtopics:**
  - **1. Why Use More Than One Model?** (variance reduction & robustness)
  - **Part I — Combining Model Predictions**
    - 2. Voting (Hard majority vote vs. Soft probability averaging)
    - 3. Stacking (training a meta-model on **out-of-fold** predictions to prevent leakage, then refitting base models on full training data)
  - **Part II — Creating Different Training Samples**
    - 4–5. Bootstrap sampling (sampling with replacement) & **Bagging** (train separately, predict together)
  - **Part III — Adding Random Feature Choices**
    - 6. **Random Forest** = Bagged trees + random feature subset at each split (`max_features`)
    - 7. Why different (uncorrelated) mistakes matter
    - 8–9. Four forest settings & per-tree controls (`n_estimators`, `max_features`, `bootstrap`, tree depth/leaf limits)
    - 10. **Out-of-Bag (OOB)** evaluation (internal validation using rows omitted from a tree's bootstrap sample; eligibility & NaN caution)
    - 11. **Extra Trees** (Extremely Randomized Trees: randomizing split thresholds too)
    - 12–14. Strengths, limitations, and connecting all ensemble methods
- **Key Messages & Takeaways:**
  - *"Voting combines answers using a rule. Stacking learns the combining step. Bagging trains the same model on different row samples. Random Forest also changes the features offered at each node. OOB uses the rows a tree did not see. Extra Trees randomizes the split proposals too."*
  - Diversity only helps if the trees are useful and do not all make the same mistakes; a larger ensemble alone does not guarantee better accuracy.

---

### Worksheet 19: Ensemble Learning Techniques (Part 2) — Boosting
**File:** [Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf](../02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf)

- **Topics & Subtopics:**
  - **1. Sequential Motivation:** What if each new tree fixes what is still wrong?
  - **2–6. Boosting for Regression (Step-by-Step)**
    - Starting with a constant baseline prediction (mean), computing residuals, fitting Tree 1 & Tree 2 to remaining residuals, scaled learning-rate updates ($F_m = F_0 + \eta \sum T_k$)
  - **7. The Gradient Idea:** Changing functional rules along negative loss gradients, not just sample weights
  - **8–12. Boosting for Classification (Log-Odds & Binary Cross-Entropy)**
    - Starting from initial log-odds $F_0$ and probability $p = \sigma(F_0)$
    - Computing pseudo-residual correction target ($y - p$)
    - Computing leaf values via Newton approximation ($\gamma_j = \frac{\sum (y_i - p_i)}{\sum p_i(1 - p_i)}$)
    - Updating log-odds scores ($F_1 = F_0 + \eta T_1$), converting back to probabilities via sigmoid, and iterating
  - **13. Same Loop, Different Loss and Output** (unifying squared-error regression and BCE classification)
- **Key Messages & Takeaways:**
  - **Final Core Message:** *"Do not ask the next tree to solve the whole problem again. Ask it to help with what is still wrong."*
  - Both regression and classification boosting run the exact same sequential residual-correction loop—only the loss, pseudo-residual target ($y - \hat{y}$ vs. $y - p$), leaf update formula, and final output mapping differ.

---

### Module 20: K-Means Clustering *(Lab Notebook — No Separate Drive Worksheet PDF)*
**File:** [Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb](../04_Notebooks/Lab_20_KMeans_Clustering/solved/Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb)

- **Topics & Subtopics:**
  - **Part 1 — Unsupervised Problem & UCI Wine Recognition Dataset**
  - **Part 2 — K-Means Algorithm & Initialization** (Lloyd's iterative assignment-update loop, random initialization vs. K-Means++, centroid trajectories)
  - **Part 3 — Why Feature Scaling Matters** (Euclidean distance sensitivity)
  - **Part 4–6 — Model Fitting & Choosing $K$** (Elbow Method / inertia WCSS and Silhouette Analysis)
  - **Part 7 — High-Dimensional Visualization via PCA**
  - **Part 8 — Limitations & Failure Cases** (non-convex / moon-shaped clusters motivating density-based clustering)
- **Key Messages & Takeaways:**
  - K-Means minimizes within-cluster squared Euclidean distance (inertia), making **feature scaling** and **smart initialization (K-Means++)** critical—and causing it to fail on non-convex or ring-shaped clusters.

---

### Worksheet 21: DBSCAN and Introduction to GMM
**File:** [Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf](../02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf)

- **Topics & Subtopics:**
  - **Part I — From Centroids to Density: Introducing DBSCAN**
    - 1. Four limitations of K-Means (must pre-specify $k$, fails on arbitrary/ring shapes, sensitive to outliers, forces every point into a cluster)
    - 2. DBSCAN hyperparameters: radius $\varepsilon$ and minimum points $\text{MinPts}$ (counting the point itself)
  - **Part II — The Three Types of Points in DBSCAN**
    - 3. Core Point ($|N_\varepsilon(p)| \ge \text{MinPts}$), Border Point ($<\text{MinPts}$ neighbors, inside a Core's $\varepsilon$-ball), Noise / Outlier (`-1`)
  - **Part III — How DBSCAN Works**
    - 4. 5-step algorithm walkthrough (selecting unvisited points, expanding Core chains, border assignment, noise tagging)
    - 5. Complete 11-point 2D worked example
    - 6. Advantages, disadvantages (hyperparameter sensitivity, varying-density struggles, cannot directly predict unseen points), and comparison with K-Means
  - **Part IV — Theoretical Foundations**
    - 7. Directly Density-Reachable (one hop), Density-Reachable (asymmetric chain), and Density-Connected (symmetric via shared Core point)
  - **Part V — Brief Conceptual Introduction to GMM**
    - 8. Hard clustering (K-Means, DBSCAN) vs. Soft clustering (probabilistic memberships)
    - 9. Conceptual intuition behind Gaussian Mixture Models (overlapping Gaussian distributions)
- **Key Messages & Takeaways:**
  - K-Means asks *"Which center am I closest to?"*; DBSCAN asks *"Am I sitting in a crowded neighborhood of other points?"*
  - DBSCAN discovers arbitrary-shaped clusters and isolates outliers as Noise (`-1`) without needing $k$ upfront, but struggles when clusters have widely varying densities.
  - **Hard clustering** assigns each point to one cluster; **soft clustering (GMM)** outputs probability distributions across multiple overlapping Gaussian components.
