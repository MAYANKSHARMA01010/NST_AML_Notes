# Advanced Machine Learning Course Repository

This repository contains all organized lecture notes, worksheets, interactive HTML visualizations, and hands-on lab notebooks for the **Advanced Machine Learning (AML) Course (Semester 5)**.

All materials are categorized into dedicated folders and cross-referenced module-by-module. Furthermore, all lab exercises share a single unified virtual environment (`.venv`), with dedicated folder structures for datasets, student solutions, and instructor reference keys.

---

## Official Course Resources

- 📁 **AML Notes & Worksheets (Google Drive)**: [Google Drive Folder](https://drive.google.com/drive/u/2/folders/1L7aVVAE6_WF0m2sMKjc1BR6zBrrlQnLa)
- 🐙 **AML Lab Questions (GitHub Repo)**: [gourabrajak-cloud/aml_lab](https://github.com/gourabrajak-cloud/aml_lab)

## Past AML Quizzes

All **2 quizzes / 54 questions** listed in the AML portal's Quiz Contests tab are compiled as formatted solution PDFs with quick answer keys, topic revision indices, original figures, portal explanations, and study clarifications:

| Quiz | Date | Questions | Solutions PDF |
| :--- | :--- | ---: | :--- |
| Contest 1 - 2024 Batch | 25 September 2026 | 30 | [Contest_01_2026_Quiz_Solutions.pdf](05_Exam_Prep/Past_Assessments/Contest_01_2026_Quiz_Solutions.pdf) |
| Mid-Semester Part 2 - MCQs + Puzzles | 15 October 2026 | 24 | [Mid_Sem_2026_Quiz_Solutions.pdf](05_Exam_Prep/Past_Assessments/Mid_Sem_2026_Quiz_Solutions.pdf) |

---

### Directory Structure

```text
AML/
├── .gitignore                         # Git exclusion rules (.venv, checkpoints, pycache)
├── .venv/                             # Common shared Python 3.14 virtual environment
├── requirements.txt                   # Unified dependency manifest for all course labs (unpinned)
├── README.md                          # Master course documentation & module guide
├── scripts/
│   ├── launch_jupyter.sh              # 1-click launcher activating shared .venv & JupyterLab
│   └── sync_labs.sh                   # Upstream pull script for new assignments & questions
├── 01_Notes/                          # Lecture notes and foundational reference guides
│   └── AML_Foundations_Lecture_0_Guide.pdf
├── docs/                              # Beginner-friendly study guides & master syllabus
│   ├── 00_All_Worksheets_Topics_and_Key_Messages.md
│   ├── 01_ML_Project_Lifecycle_EDA_and_Preprocessing.md
│   ├── 02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.md
│   ├── 03_Simple_Linear_Regression_OLS.md
│   ├── 04_Multiple_Linear_Regression_OLS.md
│   ├── 05_Batch_Gradient_Descent_MLR.md
│   ├── 06_Stochastic_and_MiniBatch_Gradient_Descent.md
│   ├── 07_Regression_and_Classification_Evaluation_Metrics.md
│   ├── 08_Polynomial_Regression_and_Assumptions.md
│   └── 09_Bias_Variance_and_Tradeoff.md
├── 02_Worksheets/                     # Theoretical & practical worksheets (Lectures 00 to 21)
│   ├── Filled/                        # Filled worksheets for Lectures 00–21
│   ├── Worksheet_00_Foundations_From_Code_to_Learning.pdf
│   ├── Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf
│   ├── Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf
│   ├── Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf
│   ├── Worksheet_04_Multiple_Linear_Regression_OLS.pdf
│   ├── Worksheet_05_Batch_Gradient_Descent_MLR.pdf
│   ├── Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf
│   ├── Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf
│   ├── Worksheet_08_Polynomial_Regression_and_Assumptions.pdf
│   ├── Worksheet_09_Bias_Variance_and_Tradeoff.pdf
│   ├── Worksheet_10_Feature_Selection.pdf
│   ├── Worksheet_11_Dimensionality_Reduction_and_PCA.pdf
│   ├── Worksheet_12_Regularization_Ridge_and_Lasso.pdf
│   ├── Worksheet_13_Time_Series_Analysis.pdf
│   ├── Worksheet_14_MLE_and_Logistic_Regression.pdf
│   ├── Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf
│   ├── Worksheet_16_Decision_Trees_Part_I_CART.pdf
│   ├── Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf
│   ├── Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf
│   ├── Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf
│   ├── Worksheet_20_KMeans_Clustering.pdf
│   └── Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf
├── 03_HTML_Visualizations/            # Interactive browser-based learning explorables
│   ├── Module_06_Gradient_Descent_Interactive_Lecture.html
│   └── Module_07_Momentum_and_NAG_Interactive_Worksheet.html
├── 04_Notebooks/                      # Hands-on Jupyter lab assignments (Labs 01 to 20)
│   ├── Lab_01_EDA_and_Preprocessing/
│   │   └── Lab_01_EDA_and_Preprocessing.ipynb
│   ├── Lab_02_Feature_Engineering_and_Outliers/
│   │   └── Lab_02_Feature_Engineering_and_Outliers.ipynb
│   ├── Lab_03_Simple_Linear_Regression_OLS/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_3_student_notebook.ipynb
│   │   │   ├── slr_ols_todo.py
│   │   │   ├── student_clean_dataset.csv
│   │   │   ├── student_raw_dataset.csv
│   │   │   └── README.md
│   │   └── solved/                    # Your solved version & Jupyter checkpoints
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_3_student_notebook.ipynb (24 outputs, tracking intact)
│   │       ├── slr_ols_todo.py (your solved implementation)
│   │       ├── student_clean_dataset.csv
│   │       └── student_raw_dataset.csv
│   ├── Lab_04_Multiple_Linear_Regression_OLS/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_4_student_notebook.ipynb
│   │   │   ├── mlr_ols_todo.py
│   │   │   ├── student_clean_dataset.csv
│   │   │   ├── student_raw_dataset.csv
│   │   │   └── README.md
│   │   └── solved/                    # Your solved version & Jupyter checkpoints
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_4_student_notebook.ipynb (26 outputs, tracking intact)
│   │       ├── mlr_ols_todo.py (your solved implementation)
│   │       ├── student_clean_dataset.csv
│   │       └── student_raw_dataset.csv
│   ├── Lab_05_Batch_Gradient_Descent_MLR/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_5_Final_BGD_MLR_student_todo.ipynb
│   │   │   ├── MLR_Gradient_Descent_Student_TODO.txt
│   │   │   ├── gradient_descent.py
│   │   │   ├── mlr_gradient_descent.py
│   │   │   ├── slr_ols_student.py
│   │   │   ├── student_clean_dataset.csv
│   │   │   └── README.md
│   │   └── solved/                    # Your solved version & Jupyter checkpoints
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_5_Final_BGD_MLR_student_todo.ipynb (21 outputs, tracking intact)
│   │       ├── MLR_Gradient_Descent_Student_TODO.txt
│   │       ├── gradient_descent.py
│   │       ├── mlr_gradient_descent.py (your solved implementation)
│   │       ├── slr_ols_student.py
│   │       └── student_clean_dataset.csv
│   ├── Lab_06_MiniBatch_SGD_MLR/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_6_Final_BGD_MLR_student_todo.ipynb
│   │   │   ├── mlr_gradient_descent_minibatch.py
│   │   │   ├── dfd.png
│   │   │   ├── student_clean_dataset.csv
│   │   │   └── README.md
│   │   └── solved/                    # Your solved version & Jupyter checkpoints
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_6_Final_BGD_MLR_student_todo.ipynb (16 outputs, tracking intact)
│   │       ├── dfd.png
│   │       ├── mlr_gradient_descent_minibatch.py (your solved implementation)
│   │       └── student_clean_dataset.csv
│   ├── Lab_07_Student_Performance_and_Placement/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── lab_7_St_c.ipynb
│   │   │   └── student_raw_dataset.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── lab_7_St_c.ipynb
│   │       └── student_raw_dataset.csv
│   ├── Lab_08_Polynomial_Regression/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Poly_using_gradient_final.ipynb
│   │   │   ├── poly_using_ols_manual.ipynb
│   │   │   ├── poly_gradient.py
│   │   │   └── poly_ols.py
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── Poly_using_gradient_final.ipynb
│   │       ├── poly_using_ols_manual.ipynb
│   │       ├── poly_gradient.py
│   │       └── poly_ols.py
│   ├── Lab_09_Bias_Variance_Tradeoff/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_9_Bias_Variance.ipynb
│   │   │   ├── academic_outcomes.csv
│   │   │   └── bias_variance_tools.py
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_9_Bias_Variance.ipynb
│   │       ├── academic_outcomes.csv
│   │       └── bias_variance_tools.py
│   ├── Lab_10_Feature_Selection/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── AML_Lab_10_Feature_Selection_Student_TODO.ipynb
│   │   │   └── student_clean_dataset_2024.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── AML_Lab_10_Feature_Selection_Student_TODO.ipynb
│   │       └── student_clean_dataset_2024.csv
│   ├── Lab_11_PCA_Dimensionality_Reduction/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── L11_Student_PCA_TODO.ipynb
│   │   │   ├── L_11_PCA_Complete.ipynb
│   │   │   └── student_clean_dataset.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── L11_Student_PCA_TODO.ipynb
│   │       ├── L_11_PCA_Complete.ipynb
│   │       └── student_clean_dataset.csv
│   ├── Lab_12_Regularization_Ridge_and_Lasso/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_12_Colab_Notebook_Todo.ipynb
│   │   │   ├── Lab_12_L1_L2_Complete.ipynb
│   │   │   └── student_clean_dataset.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_12_Colab_Notebook_Todo.ipynb
│   │       ├── Lab_12_L1_L2_Complete.ipynb
│   │       └── student_clean_dataset.csv
│   ├── Lab_13_Time_Series_Analysis/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_13_Colab_Notebook_Todo_Student.ipynb
│   │   │   ├── Lab_13_Colab_Notebook_complete.ipynb
│   │   │   └── student_clean_dataset.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_13_Colab_Notebook_Todo_Student.ipynb
│   │       ├── Lab_13_Colab_Notebook_complete.ipynb
│   │       └── student_clean_dataset.csv
│   ├── Lab_14_Logistic_Regression/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   ├── Lab_14_Logistic_Student_TODO.ipynb
│   │   │   ├── Lab_14_Colab_Notebook_Complete.ipynb
│   │   │   └── student_clean_dataset.csv
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       ├── Lab_14_Logistic_Student_TODO.ipynb
│   │       ├── Lab_14_Colab_Notebook_Complete.ipynb
│   │       └── student_clean_dataset.csv
│   ├── Lab_16_Decision_Trees/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   └── Lab_16_Colab_Notebook_TODO.ipynb
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       └── Lab_16_Colab_Notebook_TODO.ipynb
│   ├── Lab_17_Decision_Trees_Pruning/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   └── Lab_17_Student_TODO_Decision_Tree.ipynb
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       └── Lab_17_Student_TODO_Decision_Tree.ipynb
│   ├── Lab_18_Ensemble_Techniques/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   └── Lab_18_Ensemble_Techniques_Student_TODO.ipynb
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       └── Lab_18_Ensemble_Techniques_Student_TODO.ipynb
│   ├── Lab_19_Boosting_Algorithms/
│   │   ├── raw/                       # Exact question from GitHub (untouched)
│   │   │   └── Lecture_19_Boosting_Lab_Student.ipynb
│   │   └── solved/                    # Ready to solve in Jupyter with tracking
│   │       ├── .ipynb_checkpoints/
│   │       └── Lecture_19_Boosting_Lab_Student.ipynb
│   └── Lab_20_KMeans_Clustering/
│       ├── raw/                       # Exact question from GitHub (untouched)
│       │   └── Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb
│       └── solved/                    # Ready to solve in Jupyter with tracking
│           ├── .ipynb_checkpoints/
│           └── Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb
├── 05_Exam_Prep/                      # End-Semester exam pattern, study guides & question banks
│   ├── AML_End_Sem_Pattern_and_Syllabus.pdf
│   ├── AML_From_Zero_Written_Exam_Guide.pdf
│   ├── AML_Practice_MCQs.pdf          # 50-question MCQ bank (Student Copy)
│   ├── AML_Practice_MCQs_Solutions.pdf
│   ├── AML_Practice_Subjective.pdf    # Lectures 0–21: 29 subjective Qs + 15 numericals + key
│   ├── AML_Practice_Subjective_Solutions.pdf
│   ├── endsem.txt                     # Official End-Semester paper pattern & prep guidelines
│   └── Past_Assessments/
│       ├── Contest_01_2026_Quiz_Solutions.pdf
│       └── Mid_Sem_2026_Quiz_Solutions.pdf
└── .upstream/                         # Hidden git mirror for aml_lab (used by sync_labs.sh)
```

---

## Course Module Map

[Filled lecture worksheets (00–21)](02_Worksheets/Filled/)

> 📖 **Master Syllabus:** See [All Worksheets Topics, Subtopics & Key Messages](docs/00_All_Worksheets_Topics_and_Key_Messages.md) for a complete structured summary of every worksheet (Lectures 00–21).

### Module 0: Foundations — From Code to Learning
*Transitioning from traditional rule-based software development to statistical learning. Data types, structured vs. unstructured data, learning paradigms (supervised, unsupervised, reinforcement), and core learning tasks.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Notes** | [AML_Foundations_Lecture_0_Guide.pdf](01_Notes/AML_Foundations_Lecture_0_Guide.pdf) | Foundational guide on AI/ML definitions, heuristics, and learning workflows |
| **Worksheets** | [Worksheet_00_Foundations_From_Code_to_Learning.pdf](02_Worksheets/Worksheet_00_Foundations_From_Code_to_Learning.pdf) | In-depth worksheet exploring traditional code vs. learning paradigms |

---

### Module 1: ML Project Lifecycle — EDA & Preprocessing
*The end-to-end Machine Learning lifecycle part 1: defining problem statements, data collection mechanisms, exploratory data analysis (EDA), handling missing values, and data cleaning strategies.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [01_ML_Project_Lifecycle_EDA_and_Preprocessing.md](docs/01_ML_Project_Lifecycle_EDA_and_Preprocessing.md) | Simplified guide to problem framing, EDA, and data preparation |
| **Worksheets** | [Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf](02_Worksheets/Worksheet_01_ML_Project_Lifecycle_EDA_and_Preprocessing.pdf) | Project lifecycle worksheet covering collection, distribution checks, and cleaning |
| **Notebooks** | [Lab_01_EDA_and_Preprocessing.ipynb](04_Notebooks/Lab_01_EDA_and_Preprocessing/Lab_01_EDA_and_Preprocessing.ipynb) | Hands-on exploratory data analysis, visualizations, and preprocessing pipeline |

---

### Module 2: ML Project Lifecycle — Feature Engineering & Evaluation
*The Machine Learning lifecycle part 2: preventing data leakage via strict isolation, feature engineering, encoding categorical variables, outlier treatments, scaling, training loops, and validation metrics.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.md](docs/02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.md) | Simplified guide to data splitting, feature engineering, metrics, and drift |
| **Worksheets** | [Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf](02_Worksheets/Worksheet_02_ML_Project_Lifecycle_Feature_Engineering_and_Evaluation.pdf) | Data isolation, feature creation, scaling, evaluation metrics, and deployment loops |
| **Notebooks** | [Lab_02_Feature_Engineering_and_Outliers.ipynb](04_Notebooks/Lab_02_Feature_Engineering_and_Outliers/Lab_02_Feature_Engineering_and_Outliers.ipynb) | Feature engineering, IQR outlier filtering, Z-score transformations, and scaling |

---

### Module 3: Simple Linear Regression (SLR) via OLS
*Closed-form mathematical derivation of the Ordinary Least Squares (OLS) line of best fit: deriving slope ($m$) and intercept ($b$), calculating residuals, and understanding variance decomposition ($R^2$, MSE, RMSE).*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [03_Simple_Linear_Regression_OLS.md](docs/03_Simple_Linear_Regression_OLS.md) | Simplified guide to Simple Linear Regression & complete step-by-step OLS derivation |
| **Worksheets** | [Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf](02_Worksheets/Worksheet_03_Simple_Linear_Regression_OLS_Teacher_Copy.pdf) | Complete mathematical OLS derivation from scatter plots to best-fit lines |
| **Solved Notebook** | [Lab_3_student_notebook.ipynb](04_Notebooks/Lab_03_Simple_Linear_Regression_OLS/solved/Lab_3_student_notebook.ipynb) | Solved notebook with 24 execution outputs and Jupyter tracking intact |
| **Raw Assignment** | [Lab_3 Raw Question](04_Notebooks/Lab_03_Simple_Linear_Regression_OLS/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 4: Multiple Linear Regression (MLR) via OLS
*Extending linear regression to multidimensional feature spaces: matrix formulation $\hat{\beta} = (X^T X)^{-1} X^T y$, assumptions of linear regression, multicollinearity, and parameter interpretation.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [04_Multiple_Linear_Regression_OLS.md](docs/04_Multiple_Linear_Regression_OLS.md) | Simplified guide to Multiple Linear Regression, matrix calculus, and Normal Equation |
| **Worksheets** | [Worksheet_04_Multiple_Linear_Regression_OLS.pdf](02_Worksheets/Worksheet_04_Multiple_Linear_Regression_OLS.pdf) | Matrix formulation, normal equations, and multiple feature interactions |
| **Solved Notebook** | [Lab_4_student_notebook.ipynb](04_Notebooks/Lab_04_Multiple_Linear_Regression_OLS/solved/Lab_4_student_notebook.ipynb) | Solved notebook with 26 execution outputs and `mlr_ols_todo.py` solution |
| **Raw Assignment** | [Lab_4 Raw Question](04_Notebooks/Lab_04_Multiple_Linear_Regression_OLS/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 5: Batch Gradient Descent (BGD) for MLR
*Why analytical OLS becomes computationally prohibitive on large datasets ($O(d^3)$ matrix inversion), loss surfaces, deriving cost gradients with respect to weights and bias, and iterative gradient descent.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [05_Batch_Gradient_Descent_MLR.md](docs/05_Batch_Gradient_Descent_MLR.md) | Simplified guide to Batch Gradient Descent, MSE gradient derivation, and learning rate dynamics |
| **Worksheets** | [Worksheet_05_Batch_Gradient_Descent_MLR.pdf](02_Worksheets/Worksheet_05_Batch_Gradient_Descent_MLR.pdf) | Deriving gradients, learning rate selection, and iterative weight updates |
| **Solved Notebook** | [Lab_5_Final_BGD_MLR_student_todo.ipynb](04_Notebooks/Lab_05_Batch_Gradient_Descent_MLR/solved/Lab_5_Final_BGD_MLR_student_todo.ipynb) | Solved notebook with 21 execution outputs and `mlr_gradient_descent.py` |
| **Raw Assignment** | [Lab_5 Raw Question](04_Notebooks/Lab_05_Batch_Gradient_Descent_MLR/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 6: Stochastic & Mini-Batch Gradient Descent (SGD / MBGD)
*Overcoming memory limitations of full-batch gradient descent: Mini-batch partitioning, noisy gradients escaping saddle points, epoch vs. step updates, and computational efficiency.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [06_Stochastic_and_MiniBatch_Gradient_Descent.md](docs/06_Stochastic_and_MiniBatch_Gradient_Descent.md) | Simplified guide to SGD, mini-batch trade-offs, and GPU hardware parallelism |
| **Worksheets** | [Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf](02_Worksheets/Worksheet_06_Stochastic_and_MiniBatch_Gradient_Descent.pdf) | Stochastic & mini-batch gradient descent derivation, update mechanics, and batch sizing |
| **Interactive Lecture** | [Module_06_Gradient_Descent_Interactive_Lecture.html](03_HTML_Visualizations/Module_06_Gradient_Descent_Interactive_Lecture.html) | Interactive 3D and 2D loss surface visualizer comparing Batch GD, SGD, and Mini-batch |
| **Solved Notebook** | [Lab_6_Final_BGD_MLR_student_todo.ipynb](04_Notebooks/Lab_06_MiniBatch_SGD_MLR/solved/Lab_6_Final_BGD_MLR_student_todo.ipynb) | Solved mini-batch SGD notebook with 16 outputs and `mlr_gradient_descent_minibatch.py` |
| **Raw Assignment** | [Lab_6 Raw Question](04_Notebooks/Lab_06_MiniBatch_SGD_MLR/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 7: Advanced Optimization & End-to-End Problem Solving
*First and second-moment optimizers (Momentum, NAG, AdaGrad, RMSProp, Adam) and applied end-to-end student performance and placement modeling.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [07_Regression_and_Classification_Evaluation_Metrics.md](docs/07_Regression_and_Classification_Evaluation_Metrics.md) | Simplified guide to regression (MAE, RMSE, R², Adj R²) & classification (Confusion Matrix, F1, Averaging) metrics |
| **Worksheets** | [Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf](02_Worksheets/Worksheet_07_Regression_and_Classification_Evaluation_Metrics.pdf) | Regression & classification metrics (Residuals, MAE, MAPE, MSE, RMSE, R², Adjusted R², Confusion Matrix, F1) |
| **Interactive Worksheet** | [Module_07_Momentum_and_NAG_Interactive_Worksheet.html](03_HTML_Visualizations/Module_07_Momentum_and_NAG_Interactive_Worksheet.html) | Interactive simulation of EWMA, SGD with Momentum, and Nesterov Accelerated Gradient |
| **Solved Notebook** | [lab_7_St_c.ipynb](04_Notebooks/Lab_07_Student_Performance_and_Placement/solved/lab_7_St_c.ipynb) | Working notebook ready for solving with tracking intact |
| **Raw Assignment** | [Lab_7 Raw Question](04_Notebooks/Lab_07_Student_Performance_and_Placement/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 8: Polynomial Regression (OLS Manual & Gradient Descent)
*Nonlinear feature transformations, higher-degree polynomial feature matrices, closed-form manual OLS implementation vs. gradient descent optimization on polynomials.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [08_Polynomial_Regression_and_Assumptions.md](docs/08_Polynomial_Regression_and_Assumptions.md) | Simplified guide to polynomial regression, linear-in-parameters intuition, overfitting, and the 5 OLS assumptions |
| **Worksheets** | [Worksheet_08_Polynomial_Regression_and_Assumptions.pdf](02_Worksheets/Worksheet_08_Polynomial_Regression_and_Assumptions.pdf) | Polynomial regression, nonlinear mappings, overfitting, and the five linear regression assumptions |
| **Solved Notebook (OLS)** | [poly_using_ols_manual.ipynb](04_Notebooks/Lab_08_Polynomial_Regression/solved/poly_using_ols_manual.ipynb) | Manual OLS implementation for polynomial models with `poly_ols.py` |
| **Solved Notebook (GD)** | [Poly_using_gradient_final.ipynb](04_Notebooks/Lab_08_Polynomial_Regression/solved/Poly_using_gradient_final.ipynb) | Gradient descent optimization for polynomial regression with `poly_gradient.py` |
| **Raw Assignment** | [Lab_8 Raw Question](04_Notebooks/Lab_08_Polynomial_Regression/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 9: Bias-Variance Tradeoff & Model Complexity
*Understanding overfitting vs. underfitting across model degrees, decomposing expected prediction error into bias², variance, and irreducible noise, and empirical evaluation.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Study Guide** | [09_Bias_Variance_and_Tradeoff.md](docs/09_Bias_Variance_and_Tradeoff.md) | Simplified guide to Bias, Variance, MSE Decomposition proof, dartboard analogy, and diagnostic curves |
| **Worksheets** | [Worksheet_09_Bias_Variance_and_Tradeoff.pdf](02_Worksheets/Worksheet_09_Bias_Variance_and_Tradeoff.pdf) | Bias, variance, irreducible error, decomposition derivation, and complexity curves |
| **Solved Notebook** | [Lab_9_Bias_Variance.ipynb](04_Notebooks/Lab_09_Bias_Variance_Tradeoff/solved/Lab_9_Bias_Variance.ipynb) | In-depth bias-variance decomposition notebook with `bias_variance_tools.py` |
| **Dataset** | [academic_outcomes.csv](04_Notebooks/Lab_09_Bias_Variance_Tradeoff/solved/academic_outcomes.csv) | Academic performance dataset for bias-variance complexity curves |
| **Raw Assignment** | [Lab_9 Raw Question](04_Notebooks/Lab_09_Bias_Variance_Tradeoff/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 10: Feature Selection
*Filter methods (variance threshold, correlation analysis), wrapper methods (Recursive Feature Elimination - RFE), and embedded methods for feature relevance and multicollinearity mitigation.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheets** | [Worksheet_10_Feature_Selection.pdf](02_Worksheets/Worksheet_10_Feature_Selection.pdf) | Filter, wrapper, and embedded feature selection techniques, correlation heatmaps, and RFE |
| **Solved Notebook** | [AML_Lab_10_Feature_Selection_Student_TODO.ipynb](04_Notebooks/Lab_10_Feature_Selection/solved/AML_Lab_10_Feature_Selection_Student_TODO.ipynb) | Working notebook ready for solving with tracking intact |
| **Dataset** | [student_clean_dataset_2024.csv](04_Notebooks/Lab_10_Feature_Selection/solved/student_clean_dataset_2024.csv) | Cleaned student dataset for feature selection experiments |
| **Raw Assignment** | [Lab_10 Raw Question](04_Notebooks/Lab_10_Feature_Selection/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 11: Dimensionality Reduction & Principal Component Analysis (PCA)
*Curse of dimensionality, geometric projections, variance maximization, covariance matrix eigendecomposition, singular value decomposition (SVD), and scree plots.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheets** | [Worksheet_11_Dimensionality_Reduction_and_PCA.pdf](02_Worksheets/Worksheet_11_Dimensionality_Reduction_and_PCA.pdf) | Mathematical foundations of PCA, covariance, eigenvectors, eigenvalue decomposition, and variance explained |
| **Solved Notebook** | [L11_Student_PCA_TODO.ipynb](04_Notebooks/Lab_11_PCA_Dimensionality_Reduction/solved/L11_Student_PCA_TODO.ipynb) | Working notebook ready for solving with tracking intact |
| **Complete Reference** | [L_11_PCA_Complete.ipynb](04_Notebooks/Lab_11_PCA_Dimensionality_Reduction/solved/L_11_PCA_Complete.ipynb) | Instructor complete reference implementation for PCA |
| **Dataset** | [student_clean_dataset.csv](04_Notebooks/Lab_11_PCA_Dimensionality_Reduction/solved/student_clean_dataset.csv) | Student dataset for dimensionality reduction and projection |
| **Raw Assignment** | [Lab_11 Raw Question](04_Notebooks/Lab_11_PCA_Dimensionality_Reduction/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 12: Regularization — Ridge ($L_2$) & Lasso ($L_1$) Regression
*Shrinkage estimators, penalizing model complexity to prevent overfitting and multicollinearity. Analytical closed-form Ridge $\hat{\beta}_{\text{ridge}} = (X^T X + \lambda I)^{-1} X^T y$, Lasso coordinate descent, sparsity, and geometric constraint interpretation.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_12_Regularization_Ridge_and_Lasso.pdf](02_Worksheets/Worksheet_12_Regularization_Ridge_and_Lasso.pdf) | Mathematical foundations of Ridge ($L_2$) and Lasso ($L_1$) regularization, penalty terms, and shrinkage |
| **Solved Notebook** | [Lab_12_Colab_Notebook_Todo.ipynb](04_Notebooks/Lab_12_Regularization_Ridge_and_Lasso/solved/Lab_12_Colab_Notebook_Todo.ipynb) | Ridge ($L_2$) & Lasso ($L_1$) implementation, coefficient path visualization, and scratch Ridge code |
| **Complete Reference** | [Lab_12_L1_L2_Complete.ipynb](04_Notebooks/Lab_12_Regularization_Ridge_and_Lasso/solved/Lab_12_L1_L2_Complete.ipynb) | Instructor complete reference implementation for Ridge & Lasso ($L_1 / L_2$) |
| **Dataset** | [student_clean_dataset.csv](04_Notebooks/Lab_12_Regularization_Ridge_and_Lasso/solved/student_clean_dataset.csv) | Clean student dataset for regularized regression tasks |
| **Raw Assignment** | [Lab_12 Raw Question](04_Notebooks/Lab_12_Regularization_Ridge_and_Lasso/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 13: Time Series Analysis — Stationarity, Autoregression (AR) & Moving Average (MA)
*Breaking i.i.d. assumptions: temporal dependency, trend/seasonal decomposition, stationarity tests (ADF test, rolling metrics), differencing, ACF/PACF plots, AR(p), and MA(q) models.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_13_Time_Series_Analysis.pdf](02_Worksheets/Worksheet_13_Time_Series_Analysis.pdf) | Mathematical foundations of temporal data, stationarity tests, differencing, and AR/MA models |
| **Solved Notebook** | [Lab_13_Colab_Notebook_Todo_Student.ipynb](04_Notebooks/Lab_13_Time_Series_Analysis/solved/Lab_13_Colab_Notebook_Todo_Student.ipynb) | Time series decomposition, rolling stats, ADF test, ACF/PACF orders, and AR/MA models |
| **Complete Reference** | [Lab_13_Colab_Notebook_complete.ipynb](04_Notebooks/Lab_13_Time_Series_Analysis/solved/Lab_13_Colab_Notebook_complete.ipynb) | Instructor complete reference implementation for Time Series Analysis |
| **Dataset** | [student_clean_dataset.csv](04_Notebooks/Lab_13_Time_Series_Analysis/solved/student_clean_dataset.csv) | Real student data proxy time series sequence |
| **Raw Assignment** | [Lab_13 Raw Question](04_Notebooks/Lab_13_Time_Series_Analysis/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 14: Logistic Regression & Maximum Likelihood Estimation (MLE)
*Sigmoid activation $g(z) = \frac{1}{1 + e^{-z}}$, odds ratio, log-odds, Bernoulli probability model, likelihood and log-likelihood formulations, binary cross-entropy (log loss), and decision boundary geometry.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_14_MLE_and_Logistic_Regression.pdf](02_Worksheets/Worksheet_14_MLE_and_Logistic_Regression.pdf) | Maximum Likelihood Estimation, Sigmoid activation, Bernoulli model, and Binary Cross-Entropy |
| **Solved Notebook** | [Lab_14_Logistic_Student_TODO.ipynb](04_Notebooks/Lab_14_Logistic_Regression/solved/Lab_14_Logistic_Student_TODO.ipynb) | Working student notebook with TODO tasks: sigmoid, gradient descent from scratch, OvR & Softmax |
| **Complete Reference** | [Lab_14_Colab_Notebook_Complete.ipynb](04_Notebooks/Lab_14_Logistic_Regression/solved/Lab_14_Colab_Notebook_Complete.ipynb) | Instructor complete reference implementation for Lab 14 |
| **Dataset** | [student_clean_dataset.csv](04_Notebooks/Lab_14_Logistic_Regression/solved/student_clean_dataset.csv) | Clean student dataset used for exam score binary classification |
| **Raw Assignment** | [Lab_14 Raw Question](04_Notebooks/Lab_14_Logistic_Regression/raw/) | Clean unmodified question set and reference directly from upstream GitHub |

---

### Module 15: Gradient Descent on Logistic Regression & Multiclass Classification
*Derivation of the per-example and batch gradients $\nabla_\theta J(\theta) = \frac{1}{m} X^T (\hat{y} - y)$, learning rate dynamics, One-vs-Rest (OvR) multiclass decomposition, Softmax / Multinomial Logistic Regression, and Multiclass Cross-Entropy.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf](02_Worksheets/Worksheet_15_Gradient_Descent_and_Multiclass_Classification.pdf) | Binary gradient derivation, batch updates, OvR decomposition, Softmax, and Multiclass Cross-Entropy |
| **Hands-on Lab** | [Lab_14_Logistic_Student_TODO.ipynb](04_Notebooks/Lab_14_Logistic_Regression/solved/Lab_14_Logistic_Student_TODO.ipynb) | Lab 14 exercises covering batch gradient descent, OvR, and Softmax implementations |
| **Complete Reference** | [Lab_14_Colab_Notebook_Complete.ipynb](04_Notebooks/Lab_14_Logistic_Regression/solved/Lab_14_Colab_Notebook_Complete.ipynb) | Instructor complete reference solution for gradient descent and multiclass classifiers |

---

### Module 16: Decision Trees — Classification & Regression
*Non-parametric learning via recursive binary splitting: Gini Impurity, Information Gain / Shannon Entropy, Mean Squared Error (MSE) reduction criterion, best split threshold search, tree traversal, and feature importance.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_16_Decision_Trees_Part_I_CART.pdf](02_Worksheets/Worksheet_16_Decision_Trees_Part_I_CART.pdf) | Decision Trees Part I: learned rules and CART classification & regression (Teacher Copy) |
| **Solved Notebook** | [Lab_16_Colab_Notebook_TODO.ipynb](04_Notebooks/Lab_16_Decision_Trees/solved/Lab_16_Colab_Notebook_TODO.ipynb) | Working student notebook: manual split calculation, DecisionTreeClassifier & Regressor on bike rental data |
| **Raw Assignment** | [Lab_16 Raw Question](04_Notebooks/Lab_16_Decision_Trees/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 17: Decision Trees — Pruning & Model Selection
*Controlling tree complexity to prevent severe overfitting: pre-pruning heuristics (`max_depth`, `min_samples_split`, `min_samples_leaf`), cost-complexity post-pruning ($\alpha$), effective $\alpha$ path computation, and GridSearchCV model selection.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf](02_Worksheets/Worksheet_17_Decision_Trees_Part_II_ID3_and_Pruning.pdf) | Decision Trees Part II: ID3 algorithm, information gain, and controlling tree size (Teacher Copy) |
| **Solved Notebook** | [Lab_17_Student_TODO_Decision_Tree.ipynb](04_Notebooks/Lab_17_Decision_Trees_Pruning/solved/Lab_17_Student_TODO_Decision_Tree.ipynb) | Working student notebook: cost-complexity pruning path, parameter search, and validation comparisons |
| **Raw Assignment** | [Lab_17 Raw Question](04_Notebooks/Lab_17_Decision_Trees_Pruning/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 18: Ensemble Techniques — Voting, Bagging, Random Forests & Stacking
*Combining diverse learners to reduce variance and improve predictive stability: Hard/Soft Voting classifiers, Bootstrap Aggregating (Bagging), Out-of-Bag (OOB) error estimation, Random Forests with feature subsampling, Extra Trees, and multi-layer Stacking.*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf](02_Worksheets/Worksheet_18_Ensemble_Techniques_Part_1_Bagging_and_Random_Forest.pdf) | Ensemble Techniques Part 1: combining predictions, bagging, and Random Forests (Teacher Copy) |
| **Solved Notebook** | [Lab_18_Ensemble_Techniques_Student_TODO.ipynb](04_Notebooks/Lab_18_Ensemble_Techniques/solved/Lab_18_Ensemble_Techniques_Student_TODO.ipynb) | Working student notebook: voting, stacking, bagging, RF, Extra Trees, OOB evaluation, and UCI Rice classification |
| **Raw Assignment** | [Lab_18 Raw Question](04_Notebooks/Lab_18_Ensemble_Techniques/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 19: Boosting Algorithms — AdaBoost, Gradient Boosting, XGBoost & CatBoost
*Sequential ensemble learning by training consecutive models on residual errors: adaptive sample weighting (AdaBoost), functional gradient descent on pseudo-residuals (Gradient Boosting), regularized extreme gradient boosting (XGBoost), and categorical boosting (CatBoost).*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf](02_Worksheets/Worksheet_19_Ensemble_Learning_Part_2_Boosting.pdf) | Ensemble Learning Part 2: sequential boosting, AdaBoost, and Gradient Boosting (Teacher Copy) |
| **Solved Notebook** | [Lecture_19_Boosting_Lab_Student.ipynb](04_Notebooks/Lab_19_Boosting_Algorithms/solved/Lecture_19_Boosting_Lab_Student.ipynb) | Working student notebook: stratified evaluation of AdaBoost, GradientBoostingClassifier, XGBoost, and CatBoost |
| **Raw Assignment** | [Lab_19 Raw Question](04_Notebooks/Lab_19_Boosting_Algorithms/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 20: K-Means Clustering (Unsupervised Learning)
*Centroid-based unsupervised clustering: objective function (Within-Cluster Sum of Squares / inertia), Lloyd's iterative assignment-update procedure, impact of feature scaling on Euclidean distance, Elbow method & Silhouette score for choosing $K$, and geometry limitations (non-convex clusters like moons).*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_20_KMeans_Clustering.pdf](02_Worksheets/Worksheet_20_KMeans_Clustering.pdf) | Unsupervised learning map, WCSS, Lloyd's algorithm, Elbow & Silhouette, drawbacks, and K-Means++ (Teacher Copy) |
| **Solved Notebook** | [Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb](04_Notebooks/Lab_20_KMeans_Clustering/solved/Lab_20_AML_Lab_KMeans_Clustering_Student_TODO.ipynb) | Working student notebook: K-Means from scratch/scikit-learn, feature scaling, Elbow & Silhouette analysis on UCI Wine dataset |
| **Raw Assignment** | [Lab_20 Raw Question](04_Notebooks/Lab_20_KMeans_Clustering/raw/) | Clean unmodified question set directly from upstream GitHub |

---

### Module 21: DBSCAN & Introduction to Gaussian Mixture Models (GMM)
*Density-based spatial clustering and probabilistic soft clustering: core/border/noise point definitions ($\varepsilon$, `minPts`), reachability & density-connectivity, DBSCAN algorithm vs. K-Means on non-convex shapes, and Gaussian Mixture Models (soft assignments & EM intuition).*

| Category | File | Description |
| :--- | :--- | :--- |
| **Worksheet** | [Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf](02_Worksheets/Worksheet_21_DBSCAN_and_Introduction_to_GMM.pdf) | Density-based clustering (DBSCAN) point types, algorithm, and soft clustering with GMM (Teacher Copy) |

---

## End-Semester Examination Prep (`05_Exam_Prep/`)

*Completely written-based conceptual and theoretical assessment (no coding questions). Higher weightage is placed on post-Mid-Semester lectures.*

| Resource | File | Description |
| :--- | :--- | :--- |
| **End-Semester Pattern & Syllabus** | [AML_End_Sem_Pattern_and_Syllabus.pdf](05_Exam_Prep/AML_End_Sem_Pattern_and_Syllabus.pdf) | Official exam format, mark distribution, and 21-topic syllabus |
| **Exam Pattern & Guidelines** | [endsem.txt](05_Exam_Prep/endsem.txt) | Course announcement covering written format & post-Mid-Sem weightage |
| **Written Exam Study Guide** | [AML_From_Zero_Written_Exam_Guide.pdf](05_Exam_Prep/AML_From_Zero_Written_Exam_Guide.pdf) | Rapid 00–21 concept review, formulas, Try/Answer drills, and written rehearsal |
| **MCQ Question Bank** | [AML_Practice_MCQs.pdf](05_Exam_Prep/AML_Practice_MCQs.pdf) | 50-question Student Copy MCQ bank covering concepts, math, and code reasoning |
| **MCQ Complete Solutions** | [AML_Practice_MCQs_Solutions.pdf](05_Exam_Prep/AML_Practice_MCQs_Solutions.pdf) | Quick answer key, worksheet map, and worked explanations for Q1–Q50 |
| **Subjective & Numerical Bank** | [AML_Practice_Subjective.pdf](05_Exam_Prep/AML_Practice_Subjective.pdf) | Lectures 0–21 bank: 29 subjective questions (Parts A–D), 15 numericals (N1–N15), and key |
| **Subjective & Numerical Solutions** | [AML_Practice_Subjective_Solutions.pdf](05_Exam_Prep/AML_Practice_Subjective_Solutions.pdf) | Worksheet map, original question figures, diagrams, derivations, and worked answers |
| **Contest 1 Quiz Solutions** | [Contest_01_2026_Quiz_Solutions.pdf](05_Exam_Prep/Past_Assessments/Contest_01_2026_Quiz_Solutions.pdf) | 30 questions with quick key, topic index, figures, and explanations |
| **Mid-Semester Quiz Solutions** | [Mid_Sem_2026_Quiz_Solutions.pdf](05_Exam_Prep/Past_Assessments/Mid_Sem_2026_Quiz_Solutions.pdf) | 24 questions with quick key, topic index, figures, and explanations |

---

## Environment & Workflow Guide

### 1. Shared Virtual Environment (`.venv`) & Unified Root Requirements
All labs execute against the unified virtual environment located at `.venv/` using the registered **`Python 3 (AML Course)`** kernel (`aml-env`). 

To avoid dependency conflicts and eliminate per-module version mismatches, the repository uses a single unpinned manifest at the project root: **[requirements.txt](requirements.txt)**. It contains all core packages needed across all course assignments (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `statsmodels`, `xgboost`, `catboost`, `ipywidgets`, etc.) without pinned versions.

### 2. Launching JupyterLab
To start JupyterLab with the AML environment pre-configured (which automatically installs/syncs root `requirements.txt` into `.venv`):
```bash
./scripts/launch_jupyter.sh
```
When opening any notebook, select the **`Python 3 (AML Course)`** kernel (`aml-env`).

### 3. Syncing New Lab Questions from Upstream
When the instructor releases new assignments or questions to the GitHub repository:
```bash
./scripts/sync_labs.sh
```
This script will:
1. Pull the latest commits from `https://github.com/gourabrajak-cloud/aml_lab`.
2. Automatically discover new labs (e.g. `Lab_16`, `Lab_17`, `Lab 18`, `lab_19`, etc.).
3. Set up the dedicated folder inside `04_Notebooks/` with datasets, instructions, and starter notebooks.
