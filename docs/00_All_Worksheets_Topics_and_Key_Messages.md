# Advanced Machine Learning (AML) End-Semester Study Guide

Jump to [YouTube links by topic](#youtube-by-topic) or use the topic index for all **22 worksheets** (Lectures 00–21) and Lab 20. Each topic lists its subtopics, key ideas, three language options for YouTube, and a written practice task.

---

## End-semester exam format

The paper is **fully written** and covers concepts, theory, calculations, and derivations. Formats include MCQs, true/false, matching, very short answers, numerical problems, and derivations. Lectures taught **after the mid-semester exam carry more weight**. The notice gives the weighting rule without specifying the lecture cutoff or marks. [Official exam notice](../05_Exam_Prep/endsem.txt)

| Resource | How to use it |
| --- | --- |
| [Subjective and numerical bank](../05_Exam_Prep/AML_Practice_Subjective.pdf) | Work through Q1–Q29 for explanation and derivation practice and N1–N15 for hand calculations. Use the numerical answer key after a closed-book attempt. |
| [MCQ bank](../05_Exam_Prep/AML_Practice_MCQs.pdf) | Attempt all 50 questions. Some prompts show Python. For written prep, trace the formulas, array shapes, and data splits by hand. |
| Mid-semester paper, Contest 1, and worksheets | The instructor also names these as practice sources. The worksheets are linked below. The mid-semester paper and Contest 1 are referenced in the notice and were unavailable in the local materials. |

## Suggested study order

1. **Start with trees, ensembles, and clustering (16–21).** Work through CART and ID3 split scores, pruning, hard/soft voting and OOB, two rounds of boosting, a K-means assignment/update cycle, and DBSCAN neighborhood counts. Use the subjective bank for clustering as the MCQ bank ends with trees.
2. **Then do features, time series, and classification (10–15).** Focus on forward/backward selection, PCA projection, Ridge/Lasso, AR/MA forecasts, MLE, BCE, a logistic gradient step, and stable softmax.
3. **Review the foundations and regression (00–09).** Revisit leakage, train-only preprocessing, OLS, batch sizes and update conventions, metric selection, and bias–variance.
4. **Finish with a written mock.** Mix short definitions, true/false with one-line reasons, algorithm-to-property matching, closed-book derivations, and hand calculations.

This is a revision order based on the course sequence and practice banks. Use your class schedule to identify the official post-midterm lectures.

## How to use the YouTube links

Pick **one language option per topic**. Hindi picks use Hindi explanations with standard English technical terms. Hinglish picks are separate lessons built around a mix of Hindi and English. The linked videos are starting points. Use the worksheet for exact derivations, notation, and subtopics a video skips, then do the written practice task.

<a id="youtube-by-topic"></a>
## YouTube links by topic

Choose a language and open the video title. Click the topic name for subtopics, formulas, and the matching written practice.

| Topic | English | Hindi | Hinglish |
| --- | --- | --- | --- |
| [00 · Foundations: From Code to Learning](#topic-00) | [IBM Technology · Supervised vs. Unsupervised Learning](https://youtu.be/W01tIRP_Rqs) | [Gate Smashers · Learning paradigms in Hindi](https://youtu.be/4dwsSz_fNSQ) | [CampusX · Types of Machine Learning](https://youtu.be/81ymPYEtFOw) |
| [01 · ML Project Lifecycle (Part 1)](#topic-01) | [Neso Academy · Data Preprocessing](https://youtu.be/HmneufrBDuY) | [Gate Smashers · Data Preprocessing and Cleaning](https://youtu.be/tDu_KIlXaB0) | [CampusX · Univariate EDA](https://youtu.be/4HyTlbHUKSw) · [Scaling methods](https://youtu.be/eBrGyuA2MIg) |
| [02 · ML Project Lifecycle (Part 2)](#topic-02) | [StatQuest · Cross Validation](https://youtu.be/fSytzGwwBVw) | [Gate Smashers · Data Leakage](https://youtu.be/fisFyf_n0QY) | [CampusX · ML Development Life Cycle](https://youtu.be/iDbhQGz_rEo) · [Feature Engineering](https://youtu.be/sluoVhT0ehg) |
| [03 · Simple Linear Regression (OLS)](#topic-03) | [StatQuest · Least Squares](https://youtu.be/PaFPbb66DxQ) | [Gate Smashers · Linear Regression with Calculations](https://youtu.be/zUQr6HAAKp4) | [CampusX · Simple Linear Regression Math](https://youtu.be/dXHIDLPKdmA) |
| [04 · Multiple Linear Regression (OLS)](#topic-04) | [Ab Initio · Matrix Form and Normal Equation](https://youtu.be/walubRZH4f0) | [Gate Smashers · Multiple Linear Regression](https://youtu.be/5nJHkOePfcA) | [CampusX · Multiple Linear Regression Math](https://youtu.be/NU37mF5q8VE) |
| [05 · Batch Gradient Descent for MLR](#topic-05) | [StatQuest · Gradient Descent](https://youtu.be/sDv4f4s2SB8) | [codebasics Hindi · Gradient Descent and Cost Function](https://youtu.be/Aym1Gx2wVK4) | [CampusX · Batch Gradient Descent](https://youtu.be/Jyo53pAyVAM) |
| [06 · Stochastic & Mini-Batch GD](#topic-06) | [StatQuest · Stochastic Gradient Descent](https://youtu.be/vMh0zPT0tLI) | [CodeWithHarry · Mini-Batch and Stochastic GD](https://youtu.be/cJVkqh7-EZs) | [CampusX · Stochastic GD](https://youtu.be/V7KBAa_gh4c) · [Mini-Batch GD](https://youtu.be/_scscQ4HVTY) |
| [07 · Regression & Classification Metrics](#topic-07) | [StatQuest · R-squared](https://youtu.be/2AQKmw14mHM) · [Confusion Matrix](https://youtu.be/Kdsp6soqA7o) | [Gate Smashers · Mean Squared Error](https://youtu.be/nuVFE_KaEz4) · [Confusion Matrix](https://youtu.be/PANwXKeyoP0) | [CampusX · Regression Metrics](https://youtu.be/Ti7c-Hz7GSM) · [Precision, Recall and F1](https://youtu.be/iK-kdhJ-7yI) |
| [08 · Polynomial Regression & OLS Assumptions](#topic-08) | [Mike X Cohen · Polynomial Regression](https://youtu.be/QptI-vDle8Y) · [numiqo · Regression Assumptions](https://youtu.be/sDrAoR17pNM) | [5 Minutes Engineering · Polynomial Regression](https://youtu.be/Y90NTNG_yJg) | [CampusX · Polynomial Regression](https://youtu.be/BNWLf3cKdbQ) · [Linear Regression Assumptions](https://youtu.be/EmSNAtcHLm8) |
| [09 · Bias, Variance & Bias–Variance Tradeoff](#topic-09) | [StatQuest · Bias and Variance](https://youtu.be/EuBBz3bI-aA) | [Gate Smashers · Bias–Variance Tradeoff](https://youtu.be/O-qONAxkvK0) | [CampusX · Bias–Variance Tradeoff](https://youtu.be/74DU02Fyrhk) |
| [10 · Feature Selection](#topic-10) | [Learn with Whiteboard · Filter, Wrapper and Embedded Methods](https://youtu.be/Sc-TNxW3PiI) | [5 Minutes Engineering · Feature Selection Techniques](https://youtu.be/vZDDmULsCUU) | [CampusX · Filter Methods](https://youtu.be/hRTe7tSkR2k) · [Wrapper Methods](https://youtu.be/6-1WiITAW10) |
| [11 · Dimensionality Reduction & PCA](#topic-11) | [StatQuest · PCA Step by Step](https://youtu.be/FgakZw6K1QQ) | [Gate Smashers · PCA Explained](https://youtu.be/Dv-Kk7PDEas) | [CampusX · PCA Worked Solution](https://youtu.be/tXXnxjj2wM4) |
| [12 · Regularization ($L_1$ Lasso & $L_2$ Ridge)](#topic-12) | [StatQuest · Ridge vs. Lasso Visualized](https://youtu.be/Xm2C_gTAl8c) | [Gate Smashers · Ridge and Lasso Regression](https://youtu.be/9hU2RZ_Y3DA) | [CampusX · Ridge Mathematical Formulation](https://youtu.be/oDlZBQjk_3A) · [Why Lasso Creates Sparsity](https://youtu.be/FN4aZPIAfI4) |
| [13 · Time Series Analysis](#topic-13) | [ritvikmath · AR Model](https://youtu.be/5-2C4eO4cPQ) · [MA Model](https://youtu.be/voryLhxiPzE) · [ACF and PACF](https://youtu.be/DeORzP0go5I) | [Mini Sethi · Stationarity and Autoregression](https://youtu.be/kNBXIF7ZV18) | [Tech Classes · Differencing](https://youtu.be/eC2tS8-a9Ak) · [AR and MA (opening sections)](https://youtu.be/zB4nuPKCRmI) · [ACF and PACF](https://youtu.be/EU8yO5WIOrg) |
| [14 · MLE & Logistic Regression](#topic-14) | [StatQuest · Binomial MLE Example](https://youtu.be/4KKV9yZCoM4) · [Logistic Regression Maximum Likelihood](https://youtu.be/BfKanl1aSG0) | [Maulik Analytics · MLE in Hindi](https://youtu.be/6KCF8krj168) · [Gate Smashers · Logistic Regression](https://youtu.be/r8OjlgWpAI0) | [CampusX · Logistic Loss, MLE and BCE](https://youtu.be/6bXOo0sxY5c) |
| [15 · GD on Logistic Regression & Multiclass](#topic-15) | [StatQuest · ArgMax and Softmax](https://youtu.be/KpKog-L9veg) · [Cross Entropy](https://youtu.be/6ArSys5qHAU) | [Gate Smashers · Softmax Function](https://youtu.be/qgcY4OK97Ok) | [CampusX · Logistic Gradient Descent](https://youtu.be/ABrrSwMYWSg) · [Softmax Regression](https://youtu.be/Z8noL_0M4tw) |
| [16 · Decision Trees Part I (CART)](#topic-16) | [StatQuest · Classification Trees](https://youtu.be/_L39rN6gz7Y) · [Regression Trees](https://youtu.be/g9c66TUylZ4) | [Last Moment Tuitions · CART Solved Example](https://youtu.be/9K0M2KCyNYo) | [CampusX · Gini, Entropy and Information Gain](https://youtu.be/IZnno-dKgVQ) · [Regression Trees](https://youtu.be/RANHxyAvtM4) |
| [17 · Decision Trees Part II (ID3 & Pruning)](#topic-17) | [StatQuest · How to Prune Regression Trees](https://youtu.be/D0efHEJsfHo) | [Gate Smashers · ID3 Worked Example](https://youtu.be/CWzpomtLqqs) · [Krish Naik Hindi · Pre- and Post-Pruning](https://youtu.be/gcF4wppbDuA) | [Tech Classes · Tree Splits and Pruning](https://youtu.be/rmZhC7m73t8) |
| [18 · Ensemble Techniques Part 1](#topic-18) | [StatQuest · Random Forests Part 1](https://youtu.be/J4Wdy0Wc_xQ) | [Gate Smashers · Bagging](https://youtu.be/Oq27arfMwA0) · [Random Forest](https://youtu.be/DXqxXe3rep0) | [CampusX · Bagging vs. Random Forest](https://youtu.be/l93jRojZMqU) · [OOB Score](https://youtu.be/tdDhyFoSG94) · [Stacking](https://youtu.be/O-aDHBGMqXA) |
| [19 · Ensemble Learning Part 2 (Boosting)](#topic-19) | [StatQuest · Regression Details](https://youtu.be/2xudPOBz-vs) · [Classification Details](https://youtu.be/StWY5QWMXCw) | [Krish Naik Hindi · Gradient Boosting Intuition](https://youtu.be/eEtEPdw2dck) | [CampusX · Regression Boosting Math](https://youtu.be/nMNiTZm-qY0) · [Classification Boosting](https://youtu.be/4p5EQtyxSyI) |
| [20 · K-Means Clustering](#topic-20) | [StatQuest · K-Means Clustering](https://youtu.be/4b5d3muPQmA) | [Gate Smashers · K-Means Numerical Example](https://youtu.be/5FpsGnkbEpM) | [CampusX · K-Means Geometric Intuition](https://youtu.be/5shTLzwAdEc) |
| [21 · DBSCAN & Introduction to GMM](#topic-21) | [StatQuest · DBSCAN](https://youtu.be/RDZUdRSDOok) · [Luis Serrano Academy · Gaussian Mixture Models](https://youtu.be/q71Niz856KE) | [Red Apple Tutorials · DBSCAN in Hindi](https://youtu.be/EwSV71NWIlg) · [Six Sigma Pro SMART · GMM and Soft Clustering](https://youtu.be/C7jhwN6H9LU) | [CampusX · Density-Based Clustering](https://youtu.be/1_bLnsNmhCI) |

## Quick Topic Index

| Worksheet | Main Topic | Core Focus |
| :--- | :--- | :--- |
| [Worksheet 00](../02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf) | [**Foundations: From Code to Learning**](#topic-00) | Traditional Code vs. AI/ML/DL, Data Types, 4 Learning Paradigms, Core Tasks |
| [Worksheet 01](../02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf) | [**ML Project Lifecycle (Part 1)**](#topic-01) | Problem Definition, Data Collection, EDA, Missing Data, Scaling, Encoding |
| [Worksheet 02](../02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf) | [**ML Project Lifecycle (Part 2)**](#topic-02) | Data Splitting, Feature Engineering, Baselines, Training Loop, Deployment & Drift |
| [Worksheet 03](../02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf) | [**Simple Linear Regression (OLS)**](#topic-03) | Residuals, Loss Functions, Closed-Form Derivation ($m, c$), Hand Calculations |
| [Worksheet 04](../02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf) | [**Multiple Linear Regression (OLS)**](#topic-04) | Design Matrix, Vectorized Loss, Matrix Calculus Identities, Normal Equation, $O(k^3)$ |
| [Worksheet 05](../02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf) | [**Batch Gradient Descent for MLR**](#topic-05) | Why OLS Fails, Gradient Geometry, BGD Derivation, Epochs & Learning Rate Tuning |
| [Worksheet 06](../02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf) | [**Stochastic & Mini-Batch GD**](#topic-06) | SGD Mechanics, Shuffling, Mini-Batch Parallelism, BGD vs. SGD vs. MBGD |
| [Worksheet 07](../02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf) | [**Regression & Classification Metrics**](#topic-07) | MAE, MAPE, MSE, RMSE, $R^2$, Adjusted $R^2$, Confusion Matrix, Precision, Recall, F1, Averages |
| [Worksheet 08](../02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf) | [**Polynomial Regression & OLS Assumptions**](#topic-08) | Feature Space Mapping, Overfitting, 5 OLS Assumptions, Singularity Proof |
| [Worksheet 09](../02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf) | [**Bias, Variance & Bias–Variance Tradeoff**](#topic-09) | $Y=f(x)+\varepsilon$, Estimator Randomness, MSE Decomposition, Learning Curves & CV |
| [Worksheet 10](../02_Worksheets/Worksheet_10_Feature_Selection.pdf) | [**Feature Selection**](#topic-10) | Relevant/Redundant/Irrelevant Features, Filters, Wrappers (Forward/Backward), Leakage |
| [Worksheet 11](../02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf) | [**Dimensionality Reduction & PCA**](#topic-11) | Feature Extraction vs. Selection, Mean Centering, Covariance, Eigenvectors, Projections |
| [Worksheet 12](../02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf) | [**Regularization ($L_1$ Lasso & $L_2$ Ridge)**](#topic-12) | Overfitting Coefficients, Ridge Shrinkage & Circle Constraint, Lasso Sparsity & Diamond Geometry |
| [Worksheet 13](../02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf) | [**Time Series Analysis**](#topic-13) | Trend/Seasonality/Noise, Stationarity, Lags, Differencing, AR($p$), ACF/PACF, MA($q$) |
| [Worksheet 14](../02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf) | [**MLE & Logistic Regression**](#topic-14) | Probability vs. Likelihood, MLE, Linear Score, Sigmoid, Bernoulli Model, Binary Cross-Entropy |
| [Worksheet 15](../02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf) | [**GD on Logistic Regression & Multiclass**](#topic-15) | Chain Rule & $(\hat{p}-y)x$, Batch Updates, OvR, Softmax, Multiclass Cross-Entropy, Log-Odds |
| [Worksheet 16](../02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf) | [**Decision Trees Part I (CART)**](#topic-16) | Learned If-Else Rules, Gini Impurity, Categorical & Midpoint Splits, CART Regression (MSE) |
| [Worksheet 17](../02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf) | [**Decision Trees Part II (ID3 & Pruning)**](#topic-17) | Shannon Entropy, Information Gain, CART vs. ID3, Overfitting, Pre-Pruning & Post-Pruning ($\alpha$) |
| [Worksheet 18](../02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf) | [**Ensemble Techniques Part 1**](#topic-18) | Hard/Soft Voting, Stacking (OOF), Bagging, Random Forest, Out-of-Bag (OOB), Extra Trees |
| [Worksheet 19](../02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf) | [**Ensemble Learning Part 2 (Boosting)**](#topic-19) | Sequential Residual Corrections, Gradient Boosting (Regression & Classification), Log-Odds & Newton Step |
| [Worksheet 20](../02_Worksheets/Worksheet_20_KMeans_Clustering.pdf) | [**K-Means Clustering**](#topic-20) | Unsupervised Map, WCSS, Lloyd's Algorithm, Elbow & Silhouette ($S_i$), Drawbacks, K-Means++ |
| [Worksheet 21](../02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf) | [**DBSCAN & Introduction to GMM**](#topic-21) | Core/Border/Noise Points, $(\varepsilon, \text{MinPts})$, Density Reachability/Connectivity, Hard vs. Soft Clustering |

---

## Detailed Breakdown by Worksheet

<a id="topic-00"></a>
### Worksheet 00: Setting the Foundation — From Code to Learning
**File:** [Worksheet_00_Foundations_From_Code_to_Learning.pdf](../02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf)

**Written practice.** Compare all four learning paradigms and give one example of classification, regression, and clustering. Subjective Q1–Q2.

- **English** — [IBM Technology · Supervised vs. Unsupervised Learning](https://youtu.be/W01tIRP_Rqs)
- **Hindi** — [Gate Smashers · Learning paradigms in Hindi](https://youtu.be/4dwsSz_fNSQ)
- **Hinglish** — [CampusX · Types of Machine Learning](https://youtu.be/81ymPYEtFOw)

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

<a id="topic-01"></a>
### Worksheet 01: The ML Project Lifecycle (Part 1)
**File:** [Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf](../02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf)

**Written practice.** Compute a training median, apply standardization to a held-out row, and justify the encoding and scaling choices. Subjective Q3–Q4 and N1.

- **English** — [Neso Academy · Data Preprocessing](https://youtu.be/HmneufrBDuY)
- **Hindi** — [Gate Smashers · Data Preprocessing and Cleaning](https://youtu.be/tDu_KIlXaB0)
- **Hinglish** — [CampusX · Univariate EDA](https://youtu.be/4HyTlbHUKSw); [Scaling methods](https://youtu.be/eBrGyuA2MIg)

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

<a id="topic-02"></a>
### Worksheet 02: The ML Project Lifecycle (Part 2)
**File:** [Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf](../02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf)

**Written practice.** Identify leakage from future fields, grouped records, or preprocessing fitted before splitting. Explain the baseline and the deployment monitoring plan. Subjective Q5–Q6 and MCQ 1–5.

- **English** — [StatQuest · Cross Validation](https://youtu.be/fSytzGwwBVw)
- **Hindi** — [Gate Smashers · Data Leakage](https://youtu.be/fisFyf_n0QY)
- **Hinglish** — [CampusX · ML Development Life Cycle](https://youtu.be/iDbhQGz_rEo); [Feature Engineering](https://youtu.be/sluoVhT0ehg)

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
  - **Full lifecycle recap**
- **Key Messages & Takeaways:**
  - **Split FIRST, engineer SECOND:** The Test Set is sacred—touch it only once at the very end, or data leakage invalidates all metrics.
  - Quality features empower simple algorithms; if a complex model cannot beat a simple baseline, its cost and complexity are wasted.
  - A deployed model is a living mathematical system that degrades under drift and requires continuous monitoring and retraining.

---

<a id="topic-03"></a>
### Worksheet 03: Simple Linear Regression Using the OLS Method
**File:** [Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf](../02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf)

**Written practice.** Derive the slope and intercept from SSE and calculate predictions and residuals on a small dataset. Subjective Q7 and N2.

- **English** — [StatQuest · Least Squares](https://youtu.be/PaFPbb66DxQ)
- **Hindi** — [Gate Smashers · Linear Regression with Calculations](https://youtu.be/zUQr6HAAKp4)
- **Hinglish** — [CampusX · Simple Linear Regression Math](https://youtu.be/dXHIDLPKdmA)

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

<a id="topic-04"></a>
### Worksheet 04: Multiple Linear Regression Using the OLS Method
**File:** [Worksheet_04_Multiple_Linear_Regression_OLS.pdf](../02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf)

**Written practice.** Write all matrix dimensions, derive the normal equation, and identify the rank problem with redundant columns. Subjective Q8 and N3.

- **English** — [Ab Initio · Matrix Form and Normal Equation](https://youtu.be/walubRZH4f0)
- **Hindi** — [Gate Smashers · Multiple Linear Regression](https://youtu.be/5nJHkOePfcA)
- **Hinglish** — [CampusX · Multiple Linear Regression Math](https://youtu.be/NU37mF5q8VE)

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
  - Perfect multicollinearity makes $X^\top X$ singular. Least-squares solutions still exist. A pseudoinverse gives the minimum-norm solution.
  - Matrix inversion scales as $O(k^3)$ (or $O(m^3)$ in feature count), motivating iterative optimization (Gradient Descent) for high-dimensional datasets.

---

<a id="topic-05"></a>
### Worksheet 05: Batch Gradient Descent for Multiple Linear Regression
**File:** [Worksheet_05_Batch_Gradient_Descent_MLR.pdf](../02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf)

**Written practice.** Differentiate MSE and do one simultaneous parameter update. Check whether the objective uses MSE or half-MSE before choosing the factor of two. Subjective Q9 and MCQ 9–12.

- **English** — [StatQuest · Gradient Descent](https://youtu.be/sDv4f4s2SB8)
- **Hindi** — [codebasics Hindi · Gradient Descent and Cost Function](https://youtu.be/Aym1Gx2wVK4)
- **Hinglish** — [CampusX · Batch Gradient Descent](https://youtu.be/Jyo53pAyVAM)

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

<a id="topic-06"></a>
### Worksheet 06: Stochastic & Mini-Batch Gradient Descent
**File:** [Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf](../02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf)

**Written practice.** Trace one epoch of SGD and mini-batch GD, including the final partial batch. Subjective Q10 and N4.

- **English** — [StatQuest · Stochastic Gradient Descent](https://youtu.be/vMh0zPT0tLI)
- **Hindi** — [CodeWithHarry · Mini-Batch and Stochastic GD](https://youtu.be/cJVkqh7-EZs)
- **Hinglish** — [CampusX · Stochastic GD](https://youtu.be/V7KBAa_gh4c); [Mini-Batch GD](https://youtu.be/_scscQ4HVTY)

- **Topics & Subtopics:**
  - **Section 1 — Revision and Motivation** (slow feedback, memory/I/O pressure, redundant work in BGD)
  - **Section 2 — Stochastic Gradient Descent (SGD)** (1 sample per update, shuffling per epoch, constant vs. decaying learning rate $\alpha$)
  - **Section 3–4 — Mathematical & Visual Comparison: Batch GD vs. SGD** (smooth descent vs. noisy zig-zag convergence)
  - **Section 5–6 — Dry Run Example & Pseudocode** (avoiding the accidental gradient-accumulation bug)
  - **Section 7–8 — Advantages & Limitations of SGD** (fast first update, low memory, scalability, noisy exploration vs. variance/oscillation)
  - **Section 9–11 — Mini-Batch Gradient Descent** (batch size $b$, powers of 2, GPU parallel utilization, memory efficiency, dry run)
  - **Section 12 — Comprehensive Comparison (BGD vs. SGD vs. Mini-Batch)**
- **Key Messages & Takeaways:**
  - One SGD epoch over $m$ samples performs $m$ updates. Batch GD performs one. Shuffle independent training examples each epoch to reduce order effects. Preserve chronology for time-series validation.
  - Batch GD is accurate but slow to update; SGD updates rapidly with noisy steps; **Mini-Batch GD** is the practical sweet spot maximizing GPU hardware parallelism.

---

<a id="topic-07"></a>
### Worksheet 07: Regression and Classification Evaluation Metrics
**File:** [Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf](../02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf)

**Written practice.** Compute regression metrics and macro, micro, and weighted classification metrics from a confusion matrix. Subjective Q11, Q23 and N6.

- **English** — [StatQuest · R-squared](https://youtu.be/2AQKmw14mHM); [Confusion Matrix](https://youtu.be/Kdsp6soqA7o)
- **Hindi** — [Gate Smashers · Mean Squared Error](https://youtu.be/nuVFE_KaEz4); [Confusion Matrix](https://youtu.be/PANwXKeyoP0)
- **Hinglish** — [CampusX · Regression Metrics](https://youtu.be/Ti7c-Hz7GSM); [Precision, Recall and F1](https://youtu.be/iK-kdhJ-7yI)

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

<a id="topic-08"></a>
### Worksheet 08: Polynomial Regression & Assumptions of Linear Regression
**File:** [Worksheet_08_Polynomial_Regression_and_Assumptions.pdf](../02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf)

**Written practice.** Build a degree-2 design matrix, interpret a residual plot, and explain how duplicate columns make the normal-equation matrix singular. Subjective Q12–Q13.

- **English** — [Mike X Cohen · Polynomial Regression](https://youtu.be/QptI-vDle8Y); [numiqo · Regression Assumptions](https://youtu.be/sDrAoR17pNM)
- **Hindi** — [5 Minutes Engineering · Polynomial Regression](https://youtu.be/Y90NTNG_yJg)
- **Hinglish** — [CampusX · Polynomial Regression](https://youtu.be/BNWLf3cKdbQ); [Linear Regression Assumptions](https://youtu.be/EmSNAtcHLm8)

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

<a id="topic-09"></a>
### Worksheet 09: Bias, Variance and the Bias–Variance Tradeoff
**File:** [Worksheet_09_Bias_Variance_and_Tradeoff.pdf](../02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf)

**Written practice.** Derive expected squared error as squared bias plus variance plus noise under the worksheet assumptions. Interpret learning curves and compute the terms. Subjective Q14 and N5.

- **English** — [StatQuest · Bias and Variance](https://youtu.be/EuBBz3bI-aA)
- **Hindi** — [Gate Smashers · Bias–Variance Tradeoff](https://youtu.be/O-qONAxkvK0)
- **Hinglish** — [CampusX · Bias–Variance Tradeoff](https://youtu.be/74DU02Fyrhk)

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

<a id="topic-10"></a>
### Worksheet 10: Feature Selection
**File:** [Worksheet_10_Feature_Selection.pdf](../02_Worksheets/Worksheet_10_Feature_Selection.pdf)

**Written practice.** Trace forward selection and backward elimination on the same validation table. Explain how univariate filters can miss interactions. Subjective Q15–Q16 and MCQ 21–23.

- **English** — [Learn with Whiteboard · Filter, Wrapper and Embedded Methods](https://youtu.be/Sc-TNxW3PiI)
- **Hindi** — [5 Minutes Engineering · Feature Selection Techniques](https://youtu.be/vZDDmULsCUU)
- **Hinglish** — [CampusX · Filter Methods](https://youtu.be/hRTe7tSkR2k); [Wrapper Methods](https://youtu.be/6-1WiITAW10)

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

<a id="topic-11"></a>
### Worksheet 11: Dimensionality Reduction and PCA
**File:** [Worksheet_11_Dimensionality_Reduction_and_PCA.pdf](../02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf)

**Written practice.** Center a small matrix, calculate covariance and eigenvectors, project onto PC1, and find explained variance. Subjective Q17, N7 and MCQ 24–27.

- **English** — [StatQuest · PCA Step by Step](https://youtu.be/FgakZw6K1QQ)
- **Hindi** — [Gate Smashers · PCA Explained](https://youtu.be/Dv-Kk7PDEas)
- **Hinglish** — [CampusX · PCA Worked Solution](https://youtu.be/tXXnxjj2wM4)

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

<a id="topic-12"></a>
### Worksheet 12: Regularization ($L_1$ and $L_2$)
**File:** [Worksheet_12_Regularization_Ridge_and_Lasso.pdf](../02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf)

**Written practice.** Write both losses, sketch the constraint geometry, and explain why Lasso can yield exact zeros. Subjective Q18, N8 and MCQ 28–29.

- **English** — [StatQuest · Ridge vs. Lasso Visualized](https://youtu.be/Xm2C_gTAl8c)
- **Hindi** — [Gate Smashers · Ridge and Lasso Regression](https://youtu.be/9hU2RZ_Y3DA)
- **Hinglish** — [CampusX · Ridge Mathematical Formulation](https://youtu.be/oDlZBQjk_3A); [Why Lasso Creates Sparsity](https://youtu.be/FN4aZPIAfI4)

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
  - **Ridge ($L_2$)** shrinks coefficients toward zero as $\lambda$ increases. It generally retains features and can stabilize estimates with correlated predictors.
  - **Lasso ($L_1$)** places $\lambda$ in the numerator (subtraction) with sharp diamond corners on the axes: irrelevant weights are driven to **exact zero** (automatic feature selection).
  - Always **standardize features** (using training-set mean and std) so penalties treat units fairly, and never regularize the intercept.

---

<a id="topic-13"></a>
### Worksheet 13: Time Series Analysis
**File:** [Worksheet_13_Time_Series_Analysis.pdf](../02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf)

**Written practice.** Difference a series, read idealized ACF/PACF plots, compute one-step AR and MA forecasts, and use chronological validation. Subjective Q19–Q20, N9 and MCQ 30–34.

- **English** — [ritvikmath · AR Model](https://youtu.be/5-2C4eO4cPQ); [MA Model](https://youtu.be/voryLhxiPzE); [ACF and PACF](https://youtu.be/DeORzP0go5I)
- **Hindi** — [Mini Sethi · Stationarity and Autoregression](https://youtu.be/kNBXIF7ZV18)
- **Hinglish** — [Tech Classes · Differencing](https://youtu.be/eC2tS8-a9Ak); [AR and MA (opening sections)](https://youtu.be/zB4nuPKCRmI); [ACF and PACF](https://youtu.be/EU8yO5WIOrg)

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

<a id="topic-14"></a>
### Worksheet 14: Maximum Likelihood Estimation (MLE) and Logistic Regression
**File:** [Worksheet_14_MLE_and_Logistic_Regression.pdf](../02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf)

**Written practice.** Derive the coin-toss MLE, then turn the binary likelihood into BCE and compute a sigmoid probability. Subjective Q21–Q22 and MCQ 35–36. Practice Normal MLE from the MCQ bank too.

- **English** — [StatQuest · Binomial MLE Example](https://youtu.be/4KKV9yZCoM4); [Logistic Regression Maximum Likelihood](https://youtu.be/BfKanl1aSG0)
- **Hindi** — [Maulik Analytics · MLE in Hindi](https://youtu.be/6KCF8krj168); [Gate Smashers · Logistic Regression](https://youtu.be/r8OjlgWpAI0)
- **Hinglish** — [CampusX · Logistic Loss, MLE and BCE](https://youtu.be/6bXOo0sxY5c)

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
    - Section 16–18: Convexity of BCE in linear logistic coefficients, iterative optimization, and the effect of complete separation, misconception checks, and end-to-end 8-step story
- **Key Messages & Takeaways:**
  - **MLE** chooses parameters that make the actually observed data most likely.
  - **Binary Cross-Entropy is the negative average Bernoulli log-likelihood** of the sigmoid probability model—measuring *how much probability the model assigned to the truth*, not just whether it crossed $0.5$.
  - Convexity makes every local minimum global. Full column rank gives strict convexity, and complete separation can keep an unregularized fit from attaining a finite minimum.

---

<a id="topic-15"></a>
### Worksheet 15: Gradient Descent on Logistic Regression and Multiclass Classification
**File:** [Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf](../02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf)

**Written practice.** Derive the BCE gradient, do one batch update, and compute multiclass cross-entropy via max-shifted softmax. Subjective N10 and MCQ 37–41.

- **English** — [StatQuest · ArgMax and Softmax](https://youtu.be/KpKog-L9veg); [Cross Entropy](https://youtu.be/6ArSys5qHAU)
- **Hindi** — [Gate Smashers · Softmax Function](https://youtu.be/qgcY4OK97Ok)
- **Hinglish** — [CampusX · Logistic Gradient Descent](https://youtu.be/ABrrSwMYWSg); [Softmax Regression](https://youtu.be/Z8noL_0M4tw)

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

<a id="topic-16"></a>
### Worksheet 16: Decision Trees Part I — Learned Rules and CART
**File:** [Worksheet_16_Decision_Trees_Part_I_CART.pdf](../02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf)

**Written practice.** Evaluate midpoint splits using weighted Gini or MSE, route a row to its leaf, and give the leaf prediction. Subjective Q24, N11–N12 and MCQ 42–43.

- **English** — [StatQuest · Classification Trees](https://youtu.be/_L39rN6gz7Y); [Regression Trees](https://youtu.be/g9c66TUylZ4)
- **Hindi** — [Last Moment Tuitions · CART Solved Example](https://youtu.be/9K0M2KCyNYo)
- **Hinglish** — [CampusX · Gini, Entropy and Information Gain](https://youtu.be/IZnno-dKgVQ); [Regression Trees](https://youtu.be/RANHxyAvtM4)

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

<a id="topic-17"></a>
### Worksheet 17: Decision Trees Part II — ID3 and Controlling Tree Size
**File:** [Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf](../02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf)

**Written practice.** Compute weighted entropy and information gain, sketch an ID3 split, and find where pruning choices change as alpha increases. Subjective Q25, N11–N12 and MCQ 44–50. Practice C4.5-style gain ratio and effective pruning alpha from the banks.

- **English** — [StatQuest · How to Prune Regression Trees](https://youtu.be/D0efHEJsfHo)
- **Hindi** — [Gate Smashers · ID3 Worked Example](https://youtu.be/CWzpomtLqqs); [Krish Naik Hindi · Pre- and Post-Pruning](https://youtu.be/gcF4wppbDuA)
- **Hinglish** — [Tech Classes · Tree Splits and Pruning](https://youtu.be/rmZhC7m73t8)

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

<a id="topic-18"></a>
### Worksheet 18: Ensemble Techniques (Part 1) — Combining Predictions, Bagging & Random Forest
**File:** [Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf](../02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf)

**Written practice.** Compute hard and soft votes, identify eligible trees for an OOB prediction, and explain why stacking uses out-of-fold predictions. Subjective Q26 and N13.

- **English** — [StatQuest · Random Forests Part 1](https://youtu.be/J4Wdy0Wc_xQ)
- **Hindi** — [Gate Smashers · Bagging](https://youtu.be/Oq27arfMwA0); [Random Forest](https://youtu.be/DXqxXe3rep0)
- **Hinglish** — [CampusX · Bagging vs. Random Forest](https://youtu.be/l93jRojZMqU); [OOB Score](https://youtu.be/tdDhyFoSG94); [Stacking](https://youtu.be/O-aDHBGMqXA)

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

<a id="topic-19"></a>
### Worksheet 19: Ensemble Learning Techniques (Part 2) — Boosting
**File:** [Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf](../02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf)

**Written practice.** Calculate two rounds of regression boosting, then do a classification update from initial log-odds through the Newton leaf value to probability. Subjective Q27 and N14.

- **English** — [StatQuest · Regression Details](https://youtu.be/2xudPOBz-vs); [Classification Details](https://youtu.be/StWY5QWMXCw)
- **Hindi** — [Krish Naik Hindi · Gradient Boosting Intuition](https://youtu.be/eEtEPdw2dck)
- **Hinglish** — [CampusX · Regression Boosting Math](https://youtu.be/nMNiTZm-qY0); [Classification Boosting](https://youtu.be/4p5EQtyxSyI)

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

<a id="topic-20"></a>
### Worksheet 20: K-Means Clustering
**File:** [Worksheet_20_KMeans_Clustering.pdf](../02_Worksheets/Worksheet_20_KMeans_Clustering.pdf) · **Lab:** [Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb](../04_Notebooks/Lab_20_KMeans_Clustering/solved/Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb)

**Written practice.** Run two rounds of Lloyd's algorithm on a 2D dataset (computing squared distances, means, and WCSS), compute point Silhouette scores $S_i = \frac{b_i - a_i}{\max(a_i, b_i)}$, and trace one K-Means++ probabilistic centroid draw. Subjective Q28 and Lab 20 exercises.

- **English** — [StatQuest · K-Means Clustering](https://youtu.be/4b5d3muPQmA)
- **Hindi** — [Gate Smashers · K-Means Numerical Example](https://youtu.be/5FpsGnkbEpM)
- **Hinglish** — [CampusX · K-Means Geometric Intuition](https://youtu.be/5shTLzwAdEc)

- **Topics & Subtopics:**
  - **1. Unsupervised Learning & Task Map:** Removing target $y$; Clustering, Association, Dimensionality Reduction, Anomaly Detection, Language Modeling
  - **2–3. Clusters, Centroids & WCSS:** Coordinate-wise mean centroids; squared Euclidean distance & Within-Cluster Sum of Squares ($\text{WCSS} = \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|^2$)
  - **4. Objective & Three Rules for Valid Groups:** No overlap ($C_i \cap C_j = \emptyset$), complete assignment ($\bigcup C_k = X$), non-empty clusters ($C_k \ne \emptyset$); NP-hardness & local minima
  - **5–7. Lloyd's Algorithm & 2D Dry Run:** Initialize $\to$ Assign nearest centroid $\to$ Update means $\to$ Repeat until convergence; multi-round worked trace ($\text{WCSS}: 153 \to 56 \to 34.4 \to 8$)
  - **8. Choosing $K$ — The Elbow Method:** Plotting WCSS (inertia) vs. $K$, interpreting bends, why $K=n$ ($\text{WCSS}=0$) is useless, unclear elbows
  - **9–10. Geometry & Misleading Cases:** Favorable conditions (compact/round, clear gaps, comparable size & spread) vs. failures (curved clusters, outliers pulling means, unscaled features, hard membership, irrelevant dimensions)
  - **11–12. Silhouette Score:** Cohesion $a_i$ & separation $b_i$ (point-to-point distances, not centroids); $S_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1]$; interpreting sign & comparing WCSS vs. Silhouette
  - **13–14. Initialization Sensitivity & Eight Drawbacks:** Different starts reaching different local optima; tying all 8 drawbacks to Euclidean distance, arithmetic mean, and local updates
  - **15. K-Means++ Initialization:** Uniform first centroid, squared-distance sampling $P(x_i) = \frac{D(x_i)^2}{\sum_j D(x_j)^2}$, worked probability table
- **Key Messages & Takeaways:**
  - Lloyd's algorithm alternates assignment and mean updates to decrease WCSS monotonically, but converges only to a **local** optimum—inspect clusters directly rather than trusting low WCSS alone.
  - **K-Means++** fixes initialization sensitivity by spreading starting centers probabilistically, but does *not* choose $K$ or fix non-convex shapes, outlier sensitivity, or scale dominance.
  - WCSS measures spread around centroids while Silhouette compares point-to-point cohesion vs. separation; a lower WCSS run does not automatically have a higher Silhouette score.

---

<a id="topic-21"></a>
### Worksheet 21: DBSCAN and Introduction to GMM
**File:** [Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf](../02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf)

**Written practice.** Mark core, border, and noise points using an epsilon-radius table. Trace cluster expansion, then explain GMM soft membership in one sentence. Subjective Q29 and N15.

- **English** — [StatQuest · DBSCAN](https://youtu.be/RDZUdRSDOok); [Luis Serrano Academy · Gaussian Mixture Models](https://youtu.be/q71Niz856KE)
- **Hindi** — [Red Apple Tutorials · DBSCAN in Hindi](https://youtu.be/EwSV71NWIlg); [Six Sigma Pro SMART · GMM and Soft Clustering](https://youtu.be/C7jhwN6H9LU)
- **Hinglish** — [CampusX · Density-Based Clustering](https://youtu.be/1_bLnsNmhCI)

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


## Additional course material

### Applied optimization and placement modeling

- **Topics.** Exponentially weighted moving averages, SGD with momentum, Nesterov look-ahead, and the broader optimizer list in the course map (AdaGrad, RMSProp, and Adam). The placement lab ties EDA, preprocessing, regression, and classification metrics together.
- **Written practice.** Trace one momentum update and one Nesterov update with the same initial state. Explain where each evaluates the gradient. [Interactive optimizer worksheet](../03_HTML_Visualizations/Module_07_Momentum_and_NAG_Interactive_Worksheet.html) · [Placement lab](../04_Notebooks/Lab_07_Student_Performance_and_Placement/solved/lab_7_St_c.ipynb)
- **English** — [DeepLearning.AI · Gradient Descent With Momentum](https://youtu.be/k8fTYJPd3_I)
- **Hindi** — [Kshitiz Verma · Gradient Descent With Momentum in Hindi](https://youtu.be/lwUI9O5e1Ig)
- **Hinglish** — [CampusX · Momentum](https://youtu.be/vVS4csXRlcQ) · [Nesterov Accelerated Gradient](https://youtu.be/rKG9E6rce1c)

### Boosting variants in Lab 19

Study how AdaBoost increases the influence of errors, how gradient boosting fits loss gradients, and how XGBoost adds regularization and CatBoost handles categorical features. Use Worksheet 19 for the full gradient-boosting derivation and the lab for the variant comparisons. [Lab 19](../04_Notebooks/Lab_19_Boosting_Algorithms/solved/Lecture_19_Boosting_Lab_Student.ipynb)
