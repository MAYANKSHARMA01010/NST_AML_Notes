# AML Subjective Practice — Exam-Ready Answers and Worked Numericals

Companion to `AML_Practice_Subjective.pdf`. Covers **Q1–Q29, every subpart, and N1–N15**. Each original question, including its tables and figures, appears first, followed by its answer. Numbering matches the original paper. The answers use clear English, complete explanations and step-by-step derivations suitable for a written exam. Match the answer length to the marks available: definitions need a short paragraph, while derivations and numerical problems need the shown working.

**Notation:** n = rows, p = input features, ŷ = prediction, e = y−ŷ, SSE/RSS = sum of squared residuals. Use natural logs except entropy/information gain, which use log₂. Unless stated otherwise, the intercept is not penalised. Different loss normalisations change the numerical meaning of λ; the convention is stated where needed.

## Q1 — What machine learning means

### Question

![Q1 original question](assets/subjective_questions/Q1_1.png)

### Answer

**(a) Traditional programming and its limitation**

Traditional programming is an approach in which a programmer writes explicit rules to convert input data into the required output. The computer follows these rules; it does not learn them from examples.

For example, a spam filter may contain the rule: “Mark a message as spam if it contains the word FREE.” If a spammer writes FR33, the exact-word rule will not match. The programmer must keep adding new rules for new spellings. This makes a rule-based filter difficult to maintain. A machine-learning filter learns patterns from labelled messages and can use several clues together, instead of depending on one fixed keyword.

**(b) Input–output relationships**

- **Traditional programming: Data + Rules → Output.**
- **Machine-learning training: Data + Correct outputs → Learned model.**
- After training: New data + Learned model → Predicted output.

**(c) Relationship between AI, ML and DL**

Artificial Intelligence (AI) is the broad field of making machines perform tasks that normally require human intelligence. Machine Learning (ML) is a part of AI that learns from data. Deep Learning (DL) is a part of ML that uses neural networks with multiple layers.

Draw three nested boxes: **AI contains ML, and ML contains DL**. Every deep-learning model is a machine-learning model. However, every AI system is not an ML system. For example, an expert system that follows manually written rules is AI without machine learning.

![Diagram to reproduce in the exam](assets/exam_diagrams/ai_ml_dl.png)

**(d) Meaning of “deep”**

“Deep” refers to the presence of multiple layers that learn successive representations of the input. For an image, early layers may identify edges, middle layers may identify shapes, and later layers may identify objects.

Images and audio contain many complex patterns in raw form. Deep learning can learn suitable features directly from this raw data, whereas traditional ML often requires a person to design the features first. Deep learning usually requires more training data and computation.

**(e) Labelled and unlabelled data**

Labelled data contains both the input and its correct target. For example, an X-ray together with the label “pneumonia” is labelled data. Unlabelled data contains the input without the correct target, such as an X-ray with no diagnosis attached.

Labelling is expensive because people must inspect the examples, assign correct labels and check their quality. In specialised fields such as medicine, trained experts are required.

**(f) Five areas of AI with examples**

| Area | Purpose | Everyday example |
|---|---|---|
| Search | Explore possible choices to find a suitable solution | Finding a route on a map |
| Large language models | Learn language patterns to understand and generate text | A writing or question-answering assistant |
| Robotics | Sense the environment and perform physical actions | A robot moving packages in a warehouse |
| Natural language processing | Process human language | Translating a message into another language |
| Computer vision | Extract information from images or videos | Recognising a face for phone unlocking |

## Q2 — Learning paradigms

### Question

![Q2 original question](assets/subjective_questions/Q2_1.png)

### Answer

**(a) Four learning paradigms**

1. **Supervised learning:** A model learns from input–output pairs so that it can predict the target for new inputs.
2. **Unsupervised learning:** A model finds patterns or groups in data for which target labels are not supplied.
3. **Semi-supervised learning:** A model uses a small amount of labelled data together with a larger amount of unlabelled data.
4. **Reinforcement learning:** An agent learns which actions to take by interacting with an environment and receiving rewards or penalties.

**(b) Google Photos example**

First, the system groups photos containing similar faces without being told the person's name. This is **unsupervised clustering**. When the user names one face or group, the system can extend that name to other matching photos. This is **label propagation**, which uses a small amount of labelled information to help label unlabelled examples.

**(c) Reinforcement learning in a warehouse**

| RL term | Meaning in the drone example |
|---|---|
| Agent | The drone that makes decisions |
| Environment | The warehouse, including shelves, packages and obstacles |
| Action | Moving, turning, picking up or delivering a package |
| Reward | A positive score for a correct delivery and a penalty for a collision or unnecessary delay |

The drone's objective is to learn a policy that maximises its total reward over time, rather than only the immediate reward of one action.

**(d) Classification of scenarios**

| Scenario | Learning paradigm | Core task |
|---|---|---|
| Predict tomorrow's peak temperature | Supervised learning | Regression, because temperature is numerical |
| Tag an image as cat, dog or fox | Supervised learning | Classification, because the output is a category |
| Group customers without supplied tags | Unsupervised learning | Clustering |
| Use 500 labelled X-rays to help label 1 million images | Semi-supervised learning | Classification when the labels are diagnoses |
| Chess bot improving through self-play | Reinforcement learning | Sequential decision-making; none of the three listed prediction tasks |
| Predict a surge-price multiplier from historical examples | Supervised learning | Regression, because the multiplier is numerical |

If the surge-pricing system chooses prices as actions and learns from revenue or demand rewards, it can instead be formulated as reinforcement learning. The table assumes that the task is to predict historical target multipliers.

**(e) Algorithms**

Regression: linear regression and regression trees. Classification: logistic regression and classification trees. Clustering: K-Means and DBSCAN.

## Q3 — Problem framing and EDA

### Question

![Q3 original question](assets/subjective_questions/Q3_1.png)

### Answer

**(a) Converting a business concern into an ML problem**

A measurable problem statement is: **“At the start of each month, predict whether an active customer will cancel the service within the next 30 days, using information available before that date.”** This is a supervised binary-classification problem.

The five blueprint steps are:

1. **Problem:** Clearly define the outcome to predict, the prediction time and the unit of prediction.
2. **Goals:** Set measurable targets, such as identifying a useful proportion of customers who will cancel within a fixed contact budget.
3. **Feasibility:** Check whether enough reliable historical data and cancellation labels are available.
4. **Constraints:** Identify limits on cost, response time, privacy, computing resources and model explanation.
5. **Stakeholders:** Identify the customers, retention team, managers and engineers who will use or be affected by the system.

**(b) Data types and sources**

| Data type | Explanation | Example |
|---|---|---|
| Structured | Has a fixed row-and-column schema | A customer table in a database |
| Unstructured | Does not follow a fixed tabular schema | Images, audio or free-text reviews |
| Semi-structured | Uses tags or keys, but allows flexible structure | JSON event records |
| Time series | Records observations in time order | Daily sales or hourly temperature |

Examples of sources are an internal sales warehouse, a public dataset repository, a weather API, permitted extraction of public website data, and manually labelled images.

**(c) Types of variables**

- **ZIP code: Nominal.** It identifies a location; arithmetic on its digits has no useful meaning.
- **Number of items bought: Discrete.** It takes countable whole-number values.
- **1–5 star rating: Ordinal.** The values have an order, but the difference between adjacent ratings need not represent an equal change in satisfaction.
- **Purchase amount: Continuous for ordinary modelling.** It represents a measured numerical quantity, although money is recorded in fixed currency units.

**(d) Goals and types of EDA**

Exploratory Data Analysis (EDA) helps us understand the dataset before modelling. Its goals include understanding distributions, finding missing values, detecting outliers, identifying errors or duplicates, examining relationships and checking imbalance or redundancy.

| Analysis | Number of variables | Suitable plots |
|---|---|---|
| Univariate | One | Histogram or box plot for numerical data; bar chart for categorical data |
| Bivariate | Two | Scatter plot for two numerical variables; grouped box plot for a numerical and categorical variable |
| Multivariate | More than two | Correlation heatmap or a set of pairwise plots |

**(e) Skewness and correlation**

A **right-skewed distribution** has a long tail towards larger values. In a typical single-peaked example, mode < median < mean because the large values pull the mean to the right.

A **left-skewed distribution** has a long tail towards smaller values. Typically, mean < median < mode. These orders describe the usual exam sketches, rather than every possible distribution.

Positive correlation means that the variables tend to increase together. Negative correlation means that one tends to decrease as the other increases. Zero Pearson correlation means no linear association; a nonlinear relationship may still exist.

For the sketches, draw frequency vertically and the observed value horizontally. Put the long tail on the right for right skew and on the left for left skew.

![Diagram to reproduce in the exam](assets/exam_diagrams/skewness.png)

## Q4 — Cleaning, scaling and encoding

### Question

![Q4 original question](assets/subjective_questions/Q4_1.png)

### Answer

**(a) Handling missing values**

Deleting rows is reasonable when only a small number of rows have missing values and the remaining rows still represent the population adequately. However, deletion reduces the available data and may introduce bias if the missing rows belong mainly to a particular group.

For a skewed numerical column, the **median** is generally suitable because extreme values have less effect on it than on the mean. For a categorical column, use the **mode** or a separate “Missing” category. Estimate imputation values from the training set only.

**(b) Correcting inconsistent data**

| Inconsistency | Correction |
|---|---|
| Mixed kg and lb | Convert all measurements to one unit |
| “Californa” and “CA” for the same location | Map spelling variants and abbreviations to one verified standard value |
| Duplicate records | Remove genuine duplicates while preserving legitimate repeated events |
| Yes / Y / True / 1 | Map all equivalent values to a common representation, such as 1 |

**(c) Why scaling is needed**

KNN and K-Means depend on distances. If one feature has much larger numerical values, it can dominate the distance even when it is not more useful. Scaling makes the contributions of different features more comparable.

In gradient descent, features with very different scales can create an elongated loss surface. This causes slow or unstable updates. Scaling often makes convergence faster and more stable.

A standard decision tree compares one feature at a time with a threshold. Changing a feature from kilograms to grams changes the threshold, but not the ordering of the observations. Therefore, ordinary trees generally do not require feature scaling.

**(d) Comparison of scalers**

| Scaler | Transformation | Output range for training data | Outlier sensitivity | Suitable situation |
|---|---|---|---|---|
| Min-Max | (x−minimum)/(maximum−minimum) | Usually [0,1] | High: extremes determine the range | A bounded scale is useful and major outliers are absent |
| Standardization | (x−mean)/standard deviation | No fixed range; mean 0 and variance 1 | High: mean and SD are affected | Comparable feature scales are needed |
| Max-Abs | x/maximum absolute value | Within [−1,1] | High: uses the largest magnitude | Sparse data, because zero remains zero |
| Robust | (x−median)/(Q3−Q1) | No fixed range | Lower: uses median and IQR | Data contains substantial outliers |

Fit each scaler only on training data. New observations may fall outside the training Min-Max range. A constant column needs special handling because its scale denominator can be zero.

**(e) Label encoding and false order**

The codes Red=0, Green=1 and Blue=2 are arbitrary. A linear model treats these codes as ordered numerical values and assumes equal distances between them. This can create a relationship that does not exist in the categories.

For unordered input categories, one-hot encoding is usually more appropriate. Integer encoding is safe for target class identifiers, for truly ordered categories, or for an algorithm that explicitly treats the codes as categorical values rather than ordinary numbers.

**(f) One-hot, binary and ordinal encoding**

Using one-hot columns [Blue, Red, Green]:

| Colour | One-hot code | Binary code using Blue=1, Red=2, Green=3 |
|---|---|---|
| Red | (0,1,0) | 10 |
| Blue | (1,0,0) | 01 |
| Green | (0,0,1) | 11 |
| Red | (0,1,0) | 10 |

For 1,000 categories, full one-hot encoding creates **1,000 columns**. Dropping a reference category gives 999. Binary encoding needs **10 columns**, since 2⁹ < 1000 ≤ 2¹⁰.

Ordinal encoding is appropriate when the categories have a meaningful order, such as Low < Medium < High.

## Q5 — Splits and modelling choices

### Question

![Q5 original question](assets/subjective_questions/Q5_1.png)

### Answer

**(a) Training, validation and test sets**

The training set is like homework: the model learns from it. The validation set is like a practice exam: it is used to choose model settings and compare alternatives. The test set is like the final exam: it estimates performance after all model choices are complete.

The test set should remain unused during development. If we repeatedly change the model based on its test score, the test set becomes another validation set and no longer provides a fair final assessment.

**(b) Leakage from fitting a scaler before splitting**

If a scaler is fitted on the full dataset, its mean, standard deviation or range contains information from the future validation and test observations. The training process has therefore used information that should have remained unseen. This is data leakage.

The correct order is: **split the data → fit the scaler on training only → transform training, validation and test using that fitted scaler → train and evaluate**. During cross-validation, repeat the fitting step separately inside every training fold.

**(c) Feature creation and feature selection**

Feature creation means constructing a new input from existing information to make a useful relationship easier to learn. An interaction term combines two inputs, for example:

**Water_Sun_Index = Rainfall × Sunlight_Hours.**

Filter selection chooses features using measures such as variance or correlation, without repeatedly fitting the final model. Embedded selection occurs as part of model training; for example, Lasso can set some feature coefficients to zero.

*Paper clarification:* The question asks for a land-price Water_Availability_Index but does not define its inputs or formula. The available course notes give the Water_Sun_Index above. A precise official formula for the differently named index cannot be recovered from the supplied material.

**(d) Baseline model**

A baseline is a simple reference model used to judge whether a more complex model provides a useful improvement. For regression, predicting the training-target mean is a common baseline. For classification, predicting the training majority class is a common baseline.

**(e) Choosing a hospital model**

The choice should consider the consequences of the model's errors, rather than accuracy alone. An explainable model helps doctors understand the main reasons for a prediction and may be easier to review. A model with higher accuracy may still be valuable if it reduces clinically important errors and can be validated appropriately.

We should compare recall for serious conditions, false positives, calibration, explanation requirements, training time, prediction speed and deployment scale. Therefore, the 85% explainable model and the 92% black-box model should be evaluated against the hospital's actual needs before selecting either one.

**(f) Parameters and hyperparameters**

| Quantity | Type | Reason |
|---|---|---|
| Regression weights and intercept | Parameters | Learned from training data |
| Learning rate | Hyperparameter | Chosen to control training |
| max_depth | Hyperparameter | Sets the permitted tree complexity |
| n_estimators | Hyperparameter | Sets the number of ensemble members |
| k in KNN | Hyperparameter | Sets how many neighbours are considered |
| A tree's final split thresholds | Parameters | Chosen from training data during fitting |

## Q6 — Training to deployment

### Question

![Q6 original question](assets/subjective_questions/Q6_1.png)

### Answer

**(a) Parameters, MSE and gradient descent**

For the model **ŷ = w0 + w1x1 + w2x2**, the parameters are the intercept w0 and the two feature weights w1 and w2.

**MSE = (1/n) Σ(y_i−ŷ_i)².**

Gradient descent minimises the loss by repeatedly updating the parameters in the direction opposite to the gradient. In the foggy-mountain analogy, a person cannot see the whole mountain but can feel the local slope. Taking small downhill steps is similar to following the negative gradient. Convergence occurs when the loss and parameter updates stop changing substantially. For a general nonconvex loss, this does not necessarily mean that the global minimum has been reached.

**(b) Interpretation of regression metrics**

MAE=5.2 means that the prediction differs from the actual value by **5.2 target units on average**, ignoring the direction of the error. RMSE gives more weight to large errors because it squares them before averaging. R² compares the model's squared error with the error of predicting the evaluation set's mean.

A technical improvement must also produce a useful practical benefit. For example, a smaller prediction error may reduce inventory waste, while a higher recall may reduce missed cancellations. The cost of the system must be considered along with these benefits.

**(c) Serialization**

Serialization is the process of saving a trained model and its required state in a form that can be stored and loaded later. The same fitted preprocessing should also be saved so that future inputs are transformed consistently.

A `.pkl` file commonly stores Python objects, but it depends on the Python environment and library versions. An `.h5` file uses the HDF5 format and can store model structure or numerical weights, depending on the framework. Loading an untrusted pickle is dangerous because the loading process can execute code.

**(d) Deployment and inference modes**

| Term | Meaning | Example |
|---|---|---|
| API deployment | Other software requests a prediction through an interface | An app sends transaction details to a fraud-scoring service |
| Cloud deployment | The model runs on remote computing infrastructure | A centrally hosted prediction service |
| Edge deployment | The model runs on the user's device or a nearby device | A camera performing object detection locally |
| Batch inference | Many predictions are produced together at a scheduled time | Nightly customer-risk scores |
| Real-time inference | A prediction is produced when a new input arrives | Scoring a payment before approval |

An API can be hosted in the cloud; these deployment descriptions are not mutually exclusive.

**(e) Model drift and retraining**

Model drift occurs when the data distribution or the relationship between inputs and targets changes after deployment. A model trained on airline demand before 2020 could become unreliable when travel restrictions suddenly changed passenger behaviour.

Periodic retraining updates the model at fixed intervals, such as monthly. Triggered retraining starts when monitoring detects a meaningful change in data or performance. Prometheus can monitor operational metrics, while MLflow can track model runs, versions and logged performance. Reliable performance monitoring also needs suitable outcome labels.

**(f) Complete lifecycle and errors in the proposed sequence**

The lifecycle is: **define the problem → collect and understand data → clean and split data → fit preprocessing on training → train → validate and tune → evaluate on the held-out test set → deploy → monitor and retrain**.

The proposed sequence has three problems. First, scaling all rows before splitting causes leakage. Second, reporting validation performance as the final result omits an independent test evaluation. Third, deploying and stopping omits monitoring and retraining. Although the question asks for two errors, all three should be recognised.

## Q7 — Simple OLS derivation

### Question

![Q7 original question](assets/subjective_questions/Q7_1.png)

### Answer

**(a) Model and residual**

For CGPA x and stipend y, simple linear regression assumes:

**ŷ_i = mx_i + c**, where m is the slope and c is the intercept.

The residual is **e_i = y_i−ŷ_i**. A positive residual means that the model underpredicts; a negative residual means that it overpredicts. There are infinitely many candidate lines because m and c can take infinitely many real values. OLS selects the pair that minimises the sum of squared residuals.

**(b) Why signed errors are not a suitable loss**

For the given errors:

**Σe_i = 10+5+4−10−3−6 = 0.**

The total is zero even though none of the predictions is exact. Positive and negative errors cancel. A useful loss should measure the size of the errors without allowing this cancellation, so absolute or squared errors are used.

**(c) Absolute and squared loss**

| Error e | Absolute loss | Squared loss | Derivative of e² with respect to e |
|---:|---:|---:|---:|
| 1 | 1 | 1 | 2 |
| 2 | 2 | 4 | 4 |
| 10 | 10 | 100 | 20 |

Absolute loss grows linearly with error size. Squared loss grows quadratically, so an error of 10 has one hundred times the squared loss of an error of 1. Therefore, squared loss is more sensitive to outliers, while absolute loss is relatively more robust.

**(d) Absolute loss and solution methods**

Absolute loss |e| is not differentiable at e=0. Therefore, it cannot be used in the same smooth differentiation steps that give the ordinary least-squares normal equations. It is still a valid loss and can be optimised using other methods.

A closed-form solution obtains the answer directly from a formula. An iterative solution starts from an initial estimate and repeatedly updates it, as in gradient descent.

**(e) Derivation of the OLS slope and intercept**

Start with the objective:

**S(m,c) = Σ(y_i−mx_i−c)².**

Differentiate with respect to c and set the derivative to zero:

`∂S/∂c = −2Σ(y_i−mx_i−c) = 0`.

Thus `Σy_i−mΣx_i−nc=0`. Divide by n:

**c = ȳ−m x̄.**

Now define the centred variables **u_i=x_i−x̄** and **v_i=y_i−ȳ**. Substituting the intercept gives:

`S(m)=Σ(v_i−mu_i)²`.

Differentiate with respect to m:

`dS/dm = −2Σu_i(v_i−mu_i)=0`.

Therefore `mΣu_i²=Σu_iv_i`, giving:

**m = Σ(x_i−x̄)(y_i−ȳ) / Σ(x_i−x̄)².**

The loss is convex because it is a sum of squares of linear expressions. In matrix form its Hessian is 2XᵀX, and `vᵀXᵀXv=||Xv||²≥0`. The slope formula fails when every x_i is equal, because its denominator is zero and the slope cannot be identified separately from the intercept.

## Q8 — Multiple linear regression

### Question

![Q8 original question](assets/subjective_questions/Q8_1.png)

### Answer

**(a) Matrix representation and dimensions**

For n observations and p input features, include an intercept column:

```text
X = [1  x11  ...  x1p]       θ = [θ0]
    [1  x21  ...  x2p]           [θ1]
    [       ...      ]           [...]
    [1  xn1  ...  xnp]           [θp]
```

The prediction equation is **ŷ=Xθ**. The dimensions are X: n×(p+1), θ: (p+1)×1 and ŷ: n×1. The column of ones allows θ0 to contribute the same intercept to every prediction.

For 200 rows and 5 input features: **X is 200×6, θ is 6×1 and ŷ is 200×1**.

**(b) Expanding the least-squares loss**

Let e=y−Xθ. The dot product eᵀe multiplies each residual by itself and adds the results, so **eᵀe=Σe_i²**.

Expand the loss:

`L(θ)=(y−Xθ)ᵀ(y−Xθ)`

`=yᵀy−yᵀXθ−θᵀXᵀy+θᵀXᵀXθ`.

The middle two terms are equal because they are transposes of the same scalar. Hence:

**L(θ)=yᵀy−2θᵀXᵀy+θᵀXᵀXθ.**

**(c) Required derivative identities**

1. A constant does not change with θ, so its gradient is zero.
2. Since `aᵀθ=Σa_jθ_j`, differentiating with respect to θ_j gives a_j. Therefore **∇(aᵀθ)=a**.
3. For `q=θᵀAθ=Σ_iΣ_j A_ijθ_iθ_j`, the derivative with respect to θ_k is `Σ_j A_kjθ_j+Σ_i A_ikθ_i`. In vector form this is `(A+Aᵀ)θ`. If A is symmetric, **∇q=2Aθ**.

Also, `(XᵀX)ᵀ=Xᵀ(Xᵀ)ᵀ=XᵀX`, so XᵀX is symmetric.

**(d) Normal-equation derivation**

Using the expansion above:

`∇L=−2Xᵀy+2XᵀXθ`.

Set the gradient to zero:

**XᵀXθ̂=Xᵀy.**

If X has independent columns, XᵀX is invertible and:

**θ̂=(XᵀX)⁻¹Xᵀy.**

The inverse does not exist when the columns are linearly dependent. This includes perfect multicollinearity or having more columns than independent observations. A pseudoinverse can still produce a least-squares solution, while Ridge changes the objective to improve stability.

**(e) Computational cost**

Gauss–Jordan elimination uses approximately k pivot stages. At each stage, eliminating entries updates approximately k² matrix entries. Therefore, inverting a k×k matrix has **O(k³)** time complexity and **O(k²)** storage requirements.

With about 10,000 coefficients, the cubic term is about 10¹², so a direct inverse can be expensive. Forming XᵀX also costs time and memory. Iterative methods or appropriate numerical linear-algebra solvers are often more suitable for a large feature set.

## Q9 — Batch gradient descent

### Question

![Q9 original question](assets/subjective_questions/Q9_1.png)

### Answer

**(a) Direction and simultaneous updates**

The gradient points in the direction of the greatest local increase in the loss. Therefore, moving in the opposite direction reduces the loss for a sufficiently small step.

The update is **θ_new=θ_old−α∇J(θ_old)**, where α is the learning rate. All new coordinates must be calculated from the same old parameter vector. This is a simultaneous update.

Using the first-order approximation, the change along −α∇J is approximately `−α||∇J||²`, which is non-positive. This explains the downhill direction.

**(b) Derivation of the batch gradient**

Let `J(θ)=(1/m)||Xθ−y||²`. Expanding gives:

`J=(1/m)(θᵀXᵀXθ−2θᵀXᵀy+yᵀy)`.

Differentiate:

`∇J=(1/m)(2XᵀXθ−2Xᵀy)`.

Therefore:

**∇J=(2/m)Xᵀ(Xθ−y).**

It is called batch gradient descent because each update uses all m training observations.

**(c) One epoch on the NST data**

The parameter order is (intercept, hours, attendance). At θ=(0,0,0), every prediction is zero, so the residuals ŷ−y are [−35,−55,−70].

| Gradient sum | Calculation | Value |
|---|---|---:|
| Intercept | −35−55−70 | −160 |
| Hours | 2(−35)+4(−55)+6(−70) | −710 |
| Attendance | 60(−35)+80(−55)+90(−70) | −12800 |

Multiply by 2/3 to obtain the gradient:

**g=(−106.6667,−473.3333,−8533.3333).**

With α=0.0001, the simultaneous update gives:

**θ_new=(0.010667,0.047333,0.853333).**

The attendance weight changes most because attendance has much larger numerical values. The update size alone does not show that attendance is the most important predictor.

**(d) Effect of the learning rate**

A very small learning rate produces slow progress. A very large rate can overshoot the minimum and cause oscillation or divergence. A suitable rate produces stable progress towards a low loss.

For f(θ)=θ², the gradient is 2θ, so `θ_new=(1−2α)θ`. At α=1.1, this becomes `θ_new=−1.2θ`. Starting from 1, the values are **1, −1.2, 1.44, −1.728, …**. Their magnitudes increase, so the method diverges.

**(e) Advantages, disadvantages and comparison**

Advantages of BGD are that it uses the exact full-data gradient and gives smooth updates without sampling noise. Disadvantages are that every update requires a full pass through the data and that its speed depends on scaling and the learning rate.

The normal equation gives a direct least-squares solution without a learning rate, but forming and solving the matrix system can be costly when the number of features is large. BGD avoids a matrix inverse but needs repeated updates.

## Q10 — SGD and mini-batches

### Question

![Q10 original question](assets/subjective_questions/Q10_1.png)

### Answer

**(a) SGD, mini-batch GD and shuffling**

Stochastic gradient descent updates the parameters after each training example. Mini-batch gradient descent updates them after averaging the gradients of a small group of examples.

For independent training examples, shuffling each epoch prevents a fixed ordering from repeatedly biasing the sequence of updates. It also helps each mini-batch represent the whole dataset. Time-dependent data requires a time-aware protocol rather than unrestricted shuffling.

**(b) Comparison**

Here m is the number of training rows, p is the number of features and b is the batch size.

| Property | Batch GD | SGD | Mini-batch GD |
|---|---|---|---|
| Samples per update | m | 1 | b, except possibly the last batch |
| Updates per epoch | 1 | m | ceil(m/b) |
| Typical cost per update | O(mp) | O(p) | O(bp) |
| Sampling noise in gradient | None | High | Lower than single-row SGD |
| Typical use | Small or moderate datasets | Online learning or individual streaming observations | Large datasets and efficient GPU training |

**(c) Effect of noisy updates**

In a nonconvex problem, SGD's random fluctuations can help the parameters move away from some shallow local minima or saddle regions. However, near a minimum, different examples may still produce different gradients. With a fixed learning rate, the parameters can therefore keep fluctuating instead of settling exactly. Reducing the learning rate over time can reduce these fluctuations. Convex OLS does not have non-global local minima to escape.

**(d) Pseudocode**

```text
SGD:
Initialise θ
For each epoch:
    Shuffle the independent training examples
    For each training example i:
        Compute g_i using the current θ
        Update θ ← θ − αg_i

Mini-batch GD:
Initialise θ
For each epoch:
    Shuffle the independent training examples
    Divide the examples into batches
    For each batch B:
        Compute the mean gradient over B at the current θ
        Update θ ← θ − αg_B
```

For the final short batch, divide by its actual number of rows, not by the nominal batch size.

**(e) Increasing batch size from 16 to 256**

A larger batch usually gives a less noisy gradient and makes fewer updates per epoch. It uses more memory and may improve GPU throughput, but the learning rate may need adjustment. It does not automatically guarantee better generalisation.

If b=m, one update uses the whole dataset, giving BGD. If b=1, each update uses one observation, giving SGD.

**(f) Suitable method for 50 million streaming rows**

Mini-batch gradient descent is a suitable choice for a GPU because it processes manageable chunks while using parallel computation efficiently. Full BGD would require processing all 50 million rows before every update. Single-example SGD would make frequent updates but usually underuse the GPU.

For a stream that cannot be revisited, train using arriving mini-batches rather than assuming that the entire dataset can be shuffled and reread for multiple epochs.

## Q11 — Regression metrics

### Question

![Q11 original question](assets/subjective_questions/Q11_1.png)

![Q11 original question - continued](assets/subjective_questions/Q11_2.png)

### Answer

**(a) Definitions, advantages and limitations**

Let e_i=y_i−ŷ_i be the prediction error for observation i.

| Metric | Formula | Advantage | Limitation |
|---|---|---|---|
| Mean Absolute Error | MAE=(1/n)Σ\|e_i\| | Easy to interpret in the target's units; less affected by extreme errors than MSE | Does not give extra emphasis to very large errors |
| Mean Absolute Percentage Error | MAPE=(100/n)Σ\|e_i/y_i\| | Expresses error as a percentage, helping compare different scales | Undefined when y_i=0 and unstable near zero |
| Mean Squared Error | MSE=(1/n)Σe_i² | Smooth and strongly penalises large errors | Uses squared units and is sensitive to outliers |
| Root Mean Squared Error | RMSE=√MSE | Returns to the target's units while emphasising large errors | Still sensitive to extreme errors |

**(b) MAPE near zero and the RMSE–MAE relationship**

MAPE divides the absolute error by the actual value. When the actual value is close to zero, even a small error can produce a very large percentage. When the actual value is zero, the ordinary formula is undefined.

By the Cauchy–Schwarz inequality:

`(Σ|e_i|)² ≤ nΣe_i²`.

Dividing by n² gives `[(1/n)Σ|e_i|]² ≤ (1/n)Σe_i²`. Taking the non-negative square roots gives **MAE ≤ RMSE**. Equality holds when all absolute errors are equal.

**(c) TSS, RSS and R²**

The mean-only model predicts ȳ for every observation. Its total squared error is:

**TSS=Σ(y_i−ȳ)².**

The fitted model's remaining squared error is:

**RSS=Σ(y_i−ŷ_i)².**

For training OLS with an intercept, TSS can be separated into explained variation and residual variation:

`TSS=ESS+RSS`, where `ESS=Σ(ŷ_i−ȳ)²`.

Therefore, the explained proportion is:

**R²=ESS/TSS=1−RSS/TSS.**

R² is negative when the evaluated model has greater squared error than predicting the evaluation set's mean. This can occur on test data or for a model fitted with unsuitable constraints. For constant targets, TSS is zero and the ordinary ratio needs special handling.

**(d) Adding features and adjusted R²**

For OLS on the same training rows, a model with one extra feature can reproduce the old model by setting the new coefficient to zero. The best achievable training RSS therefore cannot increase, so ordinary training R² cannot decrease.

With p predictors excluding the intercept:

**Adjusted R² = 1−(1−R²)(n−1)/(n−p−1).**

Equivalently, it compares RSS/(n−p−1) with TSS/(n−1). Adding features reduces the residual degrees of freedom. Adjusted R² increases only if the improvement in fit is sufficient to compensate for this penalty. The non-decreasing guarantee for ordinary R² does not apply to validation performance.

**(e) Choosing suitable metrics**

| Requirement | Suitable metric | Reason |
|---|---|---|
| Explain the average number of marks by which predictions are wrong | MAE | Direct interpretation in marks |
| Give greater importance to large mistakes | RMSE | Large errors receive a quadratic penalty |
| Compare stores with very different sales scales | MAPE, if actual sales stay away from zero | Expresses errors relatively as percentages |
| Compare models with different predictor counts | Adjusted R², together with held-out performance | Accounts for predictor count while validation checks generalisation |

## Q12 — Polynomial regression

### Question

![Q12 original question](assets/subjective_questions/Q12_1.png)

### Answer

**(a) Turning a curve into a linear model in expanded features**

An upward-curving relationship can be modelled using:

**ŷ=β0+β1x+β2x².**

Define a new feature z=x². The model becomes `ŷ=β0+β1x+β2z`, which is a plane in the three coordinates (x,z,y). Although the relationship is curved when plotted against x alone, it is linear in the coefficients and in the expanded feature coordinates.

**(b) Is the given polynomial model linear regression?**

Yes. The model contains x1², x1x2 and x2², but each coefficient appears only to the first power and the coefficients are added together. It is therefore **linear in the parameters β0,…,β5**. Linear regression does not require the original inputs themselves to appear only to the first power.

**(c) Number of terms**

For three features, a complete degree-two expansion contains:

- Three linear terms: x1, x2, x3.
- Three squared terms: x1², x2², x3².
- Three interaction terms: x1x2, x1x3, x2x3.
- One constant term for the intercept.

Thus there are **9 nonconstant features, or 10 terms including the intercept**. As the degree grows, the model becomes more flexible, but feature count, computation, collinearity and overfitting risk also increase.

**(d) Correlation between x and x² and the role of centring**

When x mainly takes positive values, x² usually rises as x rises. This often creates strong correlation between the two columns. Such correlation can make coefficient estimates unstable.

Replacing x by u=x−x̄ and using u and u² often reduces this unnecessary correlation and improves numerical stability. The correlation is not always high: for a symmetric distribution around zero, x and x² can have zero Pearson correlation.

## Q13 — Regression assumptions

### Question

![Q13 original question](assets/subjective_questions/Q13_1.png)

### Answer

**(a) Regression assumptions**

1. **Linearity:** The conditional mean of the target is represented by the specified linear combination of features.
2. **Normality of errors:** At fixed input values, errors are normally distributed when using the usual exact small-sample tests and confidence intervals.
3. **Homoscedasticity:** The variance of the errors is constant across input values.
4. **No autocorrelation:** Errors from different observations are not correlated in the way excluded by the model.
5. **No perfect multicollinearity:** No feature column is an exact linear combination of other columns. Severe near-collinearity should also be avoided for stable coefficients.

OLS also requires the errors to have zero conditional mean, E[ε|X]=0, for the usual unbiasedness result. Normality is not required simply to calculate the least-squares coefficients.

**(b) Interpretation of the residual plots**

| Plot | Interpretation | Appropriate response |
|---|---|---|
| A | Residuals are randomly scattered around zero with a roughly constant spread. This supports linearity and equal variance. | No correction is suggested by this plot alone. |
| B | A U-shaped pattern shows a systematic curve left in the residuals. The linear mean specification is inadequate. | Add suitable polynomial terms, transform inputs or use an appropriate nonlinear model. |
| C | The residual spread increases with fitted values. This indicates heteroscedasticity. | Consider a target transformation, weighted least squares, or heteroscedasticity-robust standard errors for inference. |

A residual-versus-fitted plot does not by itself establish normality or independence. These require additional checks.

**(c) Durbin–Watson statistic**

The Durbin–Watson statistic is approximately 2 when lag-one residual correlation is absent. Values substantially below 2 indicate positive autocorrelation. Therefore, **DW=0.5 suggests strong positive serial correlation**: consecutive errors tend to have the same direction.

This commonly occurs in time series such as monthly sales, daily prices or repeated measurements over time. Include appropriate lag or time-series structure rather than treating all observations as independent.

**(d) Why perfect multicollinearity makes XᵀX singular**

Perfect multicollinearity means that some nonzero vector v satisfies **Xv=0**. Multiplying by Xᵀ gives `XᵀXv=0`. Thus XᵀX has a nonzero vector in its null space and cannot be invertible. Therefore, **det(XᵀX)=0**.

In the supplied matrix, the third column is the sum of the first two columns. Choose v=(−1,−1,1)ᵀ. Then Xv=0, which directly proves singularity for this example.

**(e) High but imperfect multicollinearity**

When features are strongly correlated but not exactly dependent, an OLS solution may still exist. However, small changes in the data can cause large changes in the coefficients. Standard errors become large, and signs or magnitudes can be difficult to interpret even when overall predictions remain reasonable.

Three remedies are to remove or combine redundant features, use Ridge regularisation, and collect observations that provide more independent variation among the inputs.

## Q14 — Bias and variance

### Question

![Q14 original question](assets/subjective_questions/Q14_1.png)

### Answer

**(a) Signal and irreducible noise**

Write the target as **Y=f(X)+ε**, where f(X) is the true predictable signal and ε is random noise with E[ε|X]=0.

At a fixed input x:

`Var(ε)=E[ε²]−(E[ε])²=E[ε²]`, because E[ε]=0.

The noise is called irreducible because its random part cannot be predicted from the available inputs, even if the learning method recovers f perfectly. Better measurements or additional informative inputs may change how much noise remains in a revised problem.

**(b) Bias, variance and dartboard diagrams**

**Bias(f̂(x))=E[f̂(x)]−f(x).** It measures the systematic difference between the average fitted prediction and the true value.

**Var(f̂(x))=E[(f̂(x)−E[f̂(x)])²].** It measures how much the prediction changes when the training dataset changes.

For each dartboard, place the true value at the centre and draw fitted predictions as dots:

| Case | Pattern to draw |
|---|---|
| Low bias, low variance | A tight group centred on the bullseye |
| Low bias, high variance | A wide spread whose average is near the bullseye |
| High bias, low variance | A tight group away from the bullseye |
| High bias, high variance | A wide spread whose average is away from the bullseye |

![Diagram to reproduce in the exam](assets/exam_diagrams/bias_variance_dartboards.png)

**(c) Derivation of the bias–variance decomposition**

At a fixed x, let μ̂=E[f̂(x)]. Use a new target Y=f(x)+ε, with noise independent of the training data.

`Y−f̂ = ε + [f−μ̂] + [μ̂−f̂]`.

Square this expression and take expectations. The squared terms give:

- E[ε²]=σ².
- (f−μ̂)²=Bias².
- E[(μ̂−f̂)²]=Variance.

Each cross term is zero. Terms involving ε vanish because fresh noise has mean zero and is independent of the trained prediction. The remaining cross term vanishes because E[μ̂−f̂]=0.

Therefore:

**E[(Y−f̂(x))²] = Bias² + Variance + σ².**

The best model balances bias and variance, but cannot remove the remaining random-noise term.

**(d) Curves against model complexity**

Draw model complexity on the horizontal axis and expected squared error on the vertical axis. Bias² generally decreases as complexity increases, while variance generally increases. Their sum with noise often forms a U-shaped test-error curve.

The left region represents underfitting: the model is too simple. The middle minimum gives a useful balance. The right region represents overfitting: the model responds too strongly to details of the training sample. These are typical conceptual trends rather than a guaranteed curve for every model family.

![Diagram to reproduce in the exam](assets/exam_diagrams/bias_variance_complexity.png)

**(e) Diagnosing the two models**

Assuming the accuracies are inadequate for the task, 70% training and 68% validation suggest **high bias**. The model performs similarly poorly on both sets. Improve useful features, increase suitable model capacity or reduce excessive regularisation.

A model with 99% training and 82% validation accuracy suggests **high variance**. It fits training much better than unseen data. Use stronger regularisation, a simpler model, better validation or more representative training data. Additional data usually benefits this high-variance case more.

**(f) Learning curves and cross-validation**

A learning curve plots training and validation error against the training-set size. For high bias, both curves approach a relatively high error and stay close together. For high variance, a small dataset gives low training error but much higher validation error; the gap often narrows as more data is added.

In k-fold cross-validation, split the available development data into k folds. Train on k−1 folds and evaluate on the remaining fold, repeating until every fold has been held out once. The average score gives a more reliable estimate than one arbitrary split. Use group-aware or time-aware folds when the observations are not independent.

![Diagram to reproduce in the exam](assets/exam_diagrams/learning_curves.png)

**(g) Evaluating the proposal to collect ten times more data**

Very similar predictions from an overly simple model suggest low variance but high bias. More data can reduce sampling uncertainty, but it usually cannot repair a model that lacks the ability to represent the relationship.

A better first action is to add meaningful features or increase suitable model complexity, then check whether validation performance improves. Collecting more data is more helpful when the main problem is high variance.

## Q15 — Feature relevance

### Question

![Q15 original question](assets/subjective_questions/Q15_1.png)

### Answer

**(a) Feature types and dimensionality reduction**

A relevant feature provides information that helps predict the target. An irrelevant feature does not provide useful predictive information for the task. A redundant feature repeats information already supplied by other features.

Feature selection keeps a subset of the original columns. Feature extraction creates new representations from the original columns, such as the principal components produced by PCA.

**(b) Curse of dimensionality**

If each feature is divided into 10 bins, p features produce **10^p cells**. Therefore:

| Features p | Cells |
|---:|---:|
| 2 | 100 |
| 4 | 10,000 |
| 6 | 1,000,000 |

For a fixed dataset size, observations become increasingly sparse as dimensions grow. It becomes harder to estimate local relationships, and much more data may be required.

**(c) Variance threshold and binary-feature variance**

Variance measures how much a feature changes across observations. It does not measure whether those changes are related to the target. A random number can have high variance but no useful signal.

For a binary feature X with P(X=1)=q, we have E[X]=q. Since X²=X, E[X²]=q as well. Hence:

**Var(X)=E[X²]−E[X]²=q−q²=q(1−q).**

A rare binary feature has low variance, but it may still identify an important event.

**(d) Zero correlation despite an exact relationship**

For x=[−2,−1,0,1,2] and y=x², the target is determined exactly by x. However, the negative and positive x values have the same y values, so their linear covariance cancels. In particular, x̄=0 and Σx_i³=0, giving zero Pearson correlation.

Pearson correlation detects linear association. A correlation-based filter can therefore remove a feature with a useful nonlinear relationship. Such filters should not be treated as a complete test of relevance.

**(e) Feature decisions**

| Feature | Decision | Explanation |
|---|---|---|
| CGPA_copy | Remove one copy | An exact duplicate adds no new information and creates collinearity. |
| Student_ID | Usually remove | Uniqueness and high variance do not make an arbitrary identifier predictive for new students. Check whether any legitimate time or grouping information should be extracted separately. |
| Scholarship_flag | Flag for investigation | Only 3% are positive, but the rare group may be highly relevant. Low variance alone is insufficient reason to delete it. |
| Random_number | Remove if confirmed random | It adds noise rather than stable signal. Near-zero linear correlation by itself would not prove irrelevance. |
| Project_depth² | Flag and validate | Its high correlation with Project_depth suggests collinearity, but the squared term may still represent useful curvature. |

## Q16 — Wrappers

### Question

![Q16 original question](assets/subjective_questions/Q16_1.png)

![Q16 original question - continued](assets/subjective_questions/Q16_2.png)

### Answer

**(a) Why wrapper methods are useful**

Filter methods judge features using general statistics and may miss interactions or relationships that matter to a particular prediction algorithm. Wrapper methods train and evaluate a model on candidate subsets, so they measure how the chosen features work together for that model.

Each of p features has two choices: included or excluded. Therefore, there are 2^p subsets. Excluding the empty subset gives **2^p−1** nonempty subsets. For p=20:

**2²⁰−1=1,048,575 subsets.**

This explains why exhaustive selection becomes computationally expensive.

**(b) Backward elimination and forward selection**

The paper gives two separate cross-validation runs, so the same subset may have different scores in the left and right tables.

**Backward elimination:** Start with {f1,f2,f3,f4}, score 0.89. Among the three-feature subsets, {f1,f2,f4} has the highest score, 0.91. Remove f3. The best available two-feature subset is {f1,f2}, score 0.83, which is worse than 0.91. Stop and choose **{f1,f2,f4}**.

**Forward selection:** The best single feature is f1, score 0.63. Adding f4 gives {f1,f4}, score 0.80, better than the other two-feature candidates. Next, adding f3 gives {f1,f3,f4}, score 0.85. Adding f2 to obtain all four features reduces the score to 0.83. Stop and choose **{f1,f3,f4}**.

**(c) Filter versus wrapper methods**

| Aspect | Filter | Wrapper |
|---|---|---|
| Basis | Feature statistics such as correlation | A model's evaluated performance on subsets |
| Computation | Usually low | High because many models may be fitted |
| Model dependence | Usually independent of the final estimator | Specific to the estimator and its settings |
| Interactions | Simple individual filters may miss them | Can capture useful combinations through evaluation |
| Overfitting risk | Usually lower from subset search, but leakage is still possible | Repeated validation-based searching can overfit the validation scores |

**(d) Feature-selection leakage**

Ranking features on the full dataset before cross-validation lets the ranking use the labels of observations that will later act as validation data. The resulting scores are no longer an independent assessment and can be optimistic.

Feature selection must be fitted inside each training fold, then applied to that fold's held-out data. If many subset choices are tuned and an unbiased final estimate is needed, use a separate test set or nested cross-validation.

## Q17 — PCA

### Question

![Q17 original question](assets/subjective_questions/Q17_1.png)

### Answer

**(a) Centring and standardisation**

PCA should be applied to centred data so that it finds directions of variation around the data mean. Without centring, a direction can mainly describe the offset from the origin rather than the variation of interest.

When income is measured in rupees and age in years, their numerical scales differ greatly. If equal-scale treatment is appropriate, standardise each feature before PCA. Otherwise, a high-variance feature may dominate because of its units alone. Fit the centring and scaling values on training data only.

**(b) Covariance matrix and projected variance**

For three features, the sample covariance matrix is:

```text
S = [Var(x1)     Cov(x1,x2)  Cov(x1,x3)]
    [Cov(x2,x1)  Var(x2)     Cov(x2,x3)]
    [Cov(x3,x1)  Cov(x3,x2)  Var(x3)   ]
```

Let Xc be the centred data matrix and let u be a unit direction. The projected scores are z=Xc u. Since z is centred:

`Var(z)=zᵀz/(n−1)`

`=uᵀXcᵀXc u/(n−1)`.

Using `S=XcᵀXc/(n−1)`, we obtain **Var(z)=uᵀSu**.

**(c) Derivation of the principal direction**

PCA chooses the unit direction with maximum projected variance:

**Maximise uᵀSu subject to uᵀu=1.**

The unit-length constraint prevents us from increasing variance simply by making u longer. Form the Lagrangian:

`L(u,λ)=uᵀSu−λ(uᵀu−1)`.

Set its derivative with respect to u to zero:

`2Su−2λu=0`, hence **Su=λu**.

Therefore, a principal direction must be an eigenvector of S. For a unit eigenvector, `uᵀSu=λuᵀu=λ`, so its projected variance equals its eigenvalue. **PC1 is the eigenvector corresponding to the largest eigenvalue.**

**(d) Uncorrelated scores and reconstruction**

Let u_i and u_j be orthonormal eigenvectors. Their scores have covariance:

`Cov(z_i,z_j)=u_iᵀSu_j=λ_j u_iᵀu_j`.

For i≠j, orthogonality gives `u_iᵀu_j=0`, so **different PC scores are uncorrelated**.

A direction is an eigenvector in the original feature space. Its feature coefficients are commonly called loadings, although some conventions scale loadings by √λ. A score is the coordinate of one observation along that direction.

If W_k contains the retained k directions, then **Z=XcW_k**. Reconstruct in the original coordinates using:

**X̂=ZW_kᵀ+1μᵀ.**

The mean must be added back because PCA was applied to centred data.

**(e) Selecting the number of PCs and limitations**

The total variance is `4.80+2.70+1.30+0.70+0.30+0.12=9.92`.

The first three retain `8.80/9.92=88.71%`, below 90%. The first four retain `9.50/9.92=95.77%`. Therefore, **retain 4 PCs**.

Three limitations are that PCA captures linear structure, is sensitive to units and outliers, and can reduce interpretability by mixing original features. Also, a direction with high input variance is not necessarily useful for predicting the target.

**(f) Evaluating the 97% claim**

The 97% explained variance cannot be accepted as evidence that one meaningful component is sufficient. Salary measured in rupees may dominate height and a 0–1 rating simply because of its scale.

Inspect the units and outliers, standardise if equal-scale treatment is appropriate, then refit PCA on training data. Recheck the explained-variance ratios and evaluate the downstream model on held-out data. Explained input variance alone does not establish predictive quality.

**(g) PCA for an interpretable medical model**

PCA may be unsuitable when doctors must understand the effects of named original variables, because each component combines several features. Selecting meaningful original features may provide clearer explanations.

The first two PCs retain 62%+25%=87%, while the first three retain **95%**. Keeping three can be justified when compression is valuable, that retained variance is sufficient, and the model still meets explanation and validation requirements. The decision should depend on the application, not only the variance percentage.

## Q18 — Ridge and Lasso

### Question

![Q18 original question](assets/subjective_questions/Q18_1.png)

![Q18 original question - continued](assets/subjective_questions/Q18_2.png)

### Answer

**(a) Ridge and Lasso objectives**

Use the following normalisation, with the intercept excluded from the penalties:

**Ridge: J_R=(1/2)Σ(y_i−ŷ_i)²+(λ/2)Σ_(j=1)^p β_j².**

**Lasso: J_L=(1/2)Σ(y_i−ŷ_i)²+λΣ_(j=1)^p |β_j|.**

Ridge shrinks coefficients smoothly. Lasso can both shrink coefficients and set some exactly to zero. The intercept is normally not penalised because it represents the baseline target level; shifting the origin should not introduce a penalty on that baseline. Features should be scaled so that different measurement units do not create unequal effective penalties.

**(b) Ridge slope and matrix derivation**

After centring a single feature and the target, define `Sxx=Σ(x_i−x̄)²` and `Sxy=Σ(x_i−x̄)(y_i−ȳ)`.

The Ridge objective as a function of slope m has derivative:

`dJ_R/dm=−Sxy+mSxx+λm`.

Set it to zero:

`m(Sxx+λ)=Sxy`, giving **m=Sxy/(Sxx+λ)**.

For a matrix of penalised coefficients:

`∇J_R=Xᵀ(Xβ−y)+λβ=0`.

Therefore, **β̂=(XᵀX+λI)⁻¹Xᵀy**.

For λ>0 and v≠0:

`vᵀ(XᵀX+λI)v=||Xv||²+λ||v||²>0`.

Thus the penalised matrix is positive definite and invertible. If an intercept is included explicitly, replace I by **D=diag(0,1,…,1)** to avoid penalising it. With at least one observation, the intercept remains identifiable while the slopes are regularised.

**(c) Lasso slope and exact zeros**

For a positive slope m, |m|=m. The derivative is:

`dJ_L/dm=−Sxy+mSxx+λ`.

Setting it to zero gives **m=(Sxy−λ)/Sxx**, provided this result is positive. Considering positive, negative and zero solutions gives the complete formula:

**m=sign(Sxy)max(|Sxy|−λ,0)/Sxx.**

The interval |Sxy|≤λ produces an exactly zero slope. This is called soft thresholding. In Ridge, λ is added to the denominator; a nonzero Sxy gives a nonzero slope for every finite λ. A Ridge coefficient may already be zero when the relevant signal is zero, but Ridge does not generally create sparsity.

**(d) Geometrical explanation**

In two coefficient dimensions, a fixed L2 penalty gives a circle, while a fixed L1 penalty gives a diamond. The loss has contours centred around the unregularised solution. Under a constraint, the selected point is where the smallest possible loss contour first touches the allowed region.

The L1 diamond has corners on the axes. Contact at a corner makes one coefficient zero, explaining why Lasso often selects features. The smooth L2 boundary generally shrinks several coefficients without setting them exactly to zero. Degenerate cases can still give non-unique Lasso solutions.

**(e) Choosing a regulariser**

| Situation | Choice | Reason |
|---|---|---|
| 50 features, only 5 expected to matter | Lasso | Can remove unhelpful features by setting coefficients to zero |
| Many small effects with correlated inputs | Ridge | Retains distributed effects and stabilises correlated coefficients |
| Correlated groups with some sparsity required | Elastic Net | Combines L1 feature selection with L2 stabilisation |

**(f) Identifying the three models**

M1 is the intended **OLS** fit because its coefficients are relatively large and unshrunk. M2 is the intended **Ridge** fit because the coefficients are broadly smaller but remain nonzero. M3 is the intended **Lasso** fit because several coefficients are exactly zero. These patterns support the identification; coefficient values alone are not a universal proof of the fitting method.

**(g) Selecting λ using validation**

Choose **λ=1**, because its validation MSE, **9.8**, is the smallest among the candidates. At λ=0, the model is unregularised and may have excessive variance. As λ becomes very large, the coefficients are strongly shrunk and the model may underfit with high bias. The best λ balances these effects using validation or cross-validation rather than training error alone.

## Q19 — Time-series basics

### Question

![Q19 original question](assets/subjective_questions/Q19_1.png)

### Answer

**(a) Time order and components of a series**

A time series contains observations in a meaningful sequence. Randomly shuffling forecasting rows can place future information in training while earlier observations are used for testing. This does not represent the real situation, where only the past is available to predict the future.

A **trend** is a long-term movement, such as steadily increasing yearly sales. **Seasonality** is a repeating pattern at a known interval, such as a sales peak every December. **Noise** is the remaining unpredictable fluctuation, such as an unexpected one-day change in demand.

**(b) Conditions for weak stationarity**

1. The mean E[Y_t] is constant over time.
2. The variance Var(Y_t) is finite and constant over time.
3. The covariance Cov(Y_t,Y_(t−k)) depends only on the lag k, not on the calendar time t.

To show a changing mean, draw fluctuations around an upward-sloping centre line. To show a changing variance, draw a roughly horizontal centre line with fluctuations that become wider over time. Neither series is stationary in the stated sense.

**(c) Differencing**

The first difference is **Δy_t=y_t−y_(t−1)**. For [100,105,110,115,122], it gives:

**[5,5,5,7].**

Differencing removes a changing level and can make the mean more stable. If the first-differenced series still has a nonstationary mean, a second difference may be needed. For repeating seasonal level changes, a seasonal difference `y_t−y_(t−s)` may be suitable, where s is the seasonal period. Check the transformed series and avoid unnecessary differencing.

**(d) Lag definitions and table**

Lag 1 is the previous observation y_(t−1). Lag 2 is y_(t−2). Lag 7 is y_(t−7), which is the same weekday of the previous week for daily data.

| Current value | Lag 1 | Lag 2 |
|---:|---:|---:|
| 10 | Not available | Not available |
| 12 | 10 | Not available |
| 13 | 12 | 10 |
| 15 | 13 | 12 |
| 18 | 15 | 13 |

There are only five observations, so no lag-7 feature is available for these rows.

**(e) Rising monthly sales with December peaks**

The raw series has both trend and seasonality, so a simple stationary AR model should not be fitted without addressing them. First inspect whether a transformation, such as a logarithm for positive data, is needed to stabilise the variance. Then remove the trend using suitable detrending or first differencing. Address annual seasonality using seasonal terms or seasonal differencing with period 12.

After preprocessing, check stationarity and the residual structure. A seasonal ARIMA model or a model with explicit seasonal effects may be more suitable than an ordinary AR model on the raw data.

## Q20 — AR, MA and ARIMA

### Question

![Q20 original question](assets/subjective_questions/Q20_1.png)

![Q20 original question - continued](assets/subjective_questions/Q20_2.png)

### Answer

**(a) Autoregressive model**

An AR(p) model uses the previous p observations:

**y_t=c+φ1y_(t−1)+φ2y_(t−2)+…+φ_py_(t−p)+ε_t.**

Here c is the intercept, φ_j measures the contribution of lag j, and ε_t is the new unpredictable shock. For stationary AR models, the coefficient values must also satisfy the appropriate stability conditions.

Using p=365 introduces many coefficients and requires a long history. It removes the first 365 rows from complete-lag fitting and may cause overfitting and collinearity. If the aim is to represent annual seasonality, a smaller model with explicit seasonal lags may be more efficient.

**(b) ACF decay and selection of p**

In an AR model, a shock affects the current value. That value affects the next observation, which then affects later observations. This indirect propagation creates a gradually decaying ACF, sometimes called a ripple effect.

The PACF removes the linear effects of the intervening lags. In the supplied figure, lags 1 and 2 have clear spikes outside the confidence band, while the later lags are within it. Therefore, **AR(2) is the suggested candidate**. Confirm the choice using validation and residual diagnostics rather than relying only on a visual rule.

**(c) Innovations and the moving-average model**

An innovation is the new, unpredictable part of an observation after accounting for the available past information. An MA(q) model is:

**y_t=μ+ε_t+θ1ε_(t−1)+…+θ_qε_(t−q).**

It combines the present shock and the previous q shocks. It is not a rolling mean. A rolling mean averages observed values over a moving window, whereas an MA model uses weighted innovations in a statistical model.

**(d) AR, MA and ARIMA**

AR represents dependence on past observed values. MA represents dependence on past shocks. ARIMA combines these two forms after differencing the series.

In **ARIMA(p,d,q)**, p is the autoregressive order, d is the number of differences and q is the moving-average order. The letter I means “integrated”: the stationary model is fitted to a differenced series, and forecasts are converted back to the original level.

**(e) Time-respecting evaluation**

Train on earlier observations and evaluate on later observations. This imitates deployment, where the future is unknown. Rolling or expanding-window validation can provide several such evaluations. Lag and rolling features must use only values that would already be available at the particular forecast time.

## Q21 — Logistic regression

### Question

![Q21 original question](assets/subjective_questions/Q21_1.png)

### Answer

**(a) Why ordinary linear regression is unsuitable for a binary target**

A binary target takes values 0 and 1, so its predicted probability should lie between 0 and 1. A linear-regression output is unrestricted and may fall outside this range. Applying a 0.5 cutoff does not make that output a valid probability model.

Logistic regression instead models a linear score and passes it through a sigmoid. This gives a probability in (0,1) and is fitted using the Bernoulli likelihood, or equivalently binary cross-entropy.

**(b) Scores and decision boundary**

Given **z=−8+0.7(CGPA)+0.04(Aptitude)**:

For (8.0,75): `z=−8+0.7(8)+0.04(75)=−8+5.6+3=0.6`.

For (6.0,55): `z=−8+0.7(6)+0.04(55)=−8+4.2+2.2=−1.6`.

The corresponding probabilities are approximately 0.646 and 0.168. At threshold 0.5, the first is class 1 and the second is class 0.

Because σ(0)=0.5, the boundary is:

**−8+0.7(CGPA)+0.04(Aptitude)=0.**

This is a straight line in the two-feature plane.

**(c) Step function, sigmoid and threshold**

The step function jumps directly between 0 and 1. Its derivative is zero away from the jump and is undefined at the jump, so it does not provide useful gradients for ordinary gradient-based training.

The sigmoid is **σ(z)=1/(1+e^(−z))**. It is smooth and converts a score to a probability. Also:

`σ(−z)=1/(1+e^z)=e^(−z)/(1+e^(−z))=1−σ(z)`.

The decision threshold is an application choice. A lower threshold may be chosen when missing a positive case is costly; a higher threshold may be chosen when false alarms are costly. It need not always be 0.5.

**(d) Comparing likelihoods**

For independent binary labels, multiply the probability assigned to each observed outcome. Use p for an actual 1 and 1−p for an actual 0.

**L_A=0.80(1−0.30)(0.70)(1−0.20)=0.3136.**

**L_B=0.65(1−0.55)(0.55)(1−0.45)=0.08848125.**

Since L_A>L_B, Model A assigns greater probability to the observed labels and has the better likelihood on these examples.

**(e) Deriving binary cross-entropy**

For one Bernoulli observation:

`P(y_i|x_i)=p_i^(y_i)(1−p_i)^(1−y_i)`.

For independent observations:

`L=Π_i p_i^(y_i)(1−p_i)^(1−y_i)`.

Taking logarithms changes the product into a sum. Negating and dividing by n gives the mean loss:

**J=−(1/n)Σ[y_i ln(p_i)+(1−y_i)ln(1−p_i)].**

This is binary cross-entropy. Its individual values are:

| y | p | Loss |
|---:|---:|---:|
| 1 | 0.9 | −ln(0.9)=0.10536 |
| 1 | 0.1 | −ln(0.1)=2.30259 |
| 0 | 0.9 | −ln(0.1)=2.30259 |

The loss is small for a confident correct prediction and large for a confident wrong prediction.

**(f) Sigmoid derivative and BCE gradient**

For p=σ(z), differentiation gives:

`dp/dz=e^(−z)/(1+e^(−z))²=p(1−p)`.

For one observation, `ℓ=−y ln p−(1−y)ln(1−p)`. Therefore:

`dℓ/dp=−y/p+(1−y)/(1−p)=(p−y)/[p(1−p)]`.

Since `dz/dβ_j=x_j`, the chain rule gives:

`∂ℓ/∂β_j=[(p−y)/(p(1−p))]p(1−p)x_j`.

Hence **∂ℓ/∂β_j=(p−y)x_j**. For mean BCE, average these gradients across the rows.

MSE combined with a sigmoid has an additional p(1−p) factor in its gradient. This can make learning very slow when a prediction is confidently wrong. It also does not retain the convexity of BCE in the coefficients of ordinary linear logistic regression.

## Q22 — Likelihood and extensions

### Question

![Q22 original question](assets/subjective_questions/Q22_1.png)

### Answer

**(a) Probability, likelihood and the Bernoulli MLE**

Probability treats the parameter as fixed and asks how likely a possible dataset is. Likelihood treats the observed data as fixed and asks which parameter values explain it better.

For a particular sequence containing k heads in n tosses:

**L(p)=p^k(1−p)^(n−k).**

For 7 heads in 10 tosses, L(0.5)=0.5¹⁰=0.00097656 and L(0.7)=0.7⁷×0.3³=0.00222357. Thus p=0.7 gives the higher likelihood. If only the unordered head count is observed, both values are multiplied by choose(10,7)=120; the ranking is unchanged.

To derive the MLE, take the log:

`log L=k log p+(n−k)log(1−p)`.

Set its derivative to zero:

`k/p−(n−k)/(1−p)=0`.

Multiplying by p(1−p) gives `k(1−p)−(n−k)p=0`, or `k−np=0`. Therefore, **p̂=k/n**, which is 0.7 here. The log-likelihood is concave on (0,1), so this stationary point is a maximum when 0<k<n.

**(b) Normal MLE and Bernoulli BCE**

For independent Normal observations with mean μ and variance σ², the log-likelihood is:

`log L=−(n/2)log(2πσ²)−[1/(2σ²)]Σ(x_i−μ)²`.

Differentiating with respect to μ gives `∂log L/∂μ=Σ(x_i−μ)/σ²`. Set it to zero:

`Σx_i−nμ=0`, hence **μ̂=(1/n)Σx_i=x̄**.

For Bernoulli observations, `L=Πp_i^y_i(1−p_i)^(1−y_i)`. Taking the negative log gives `−Σ[y_i logp_i+(1−y_i)log(1−p_i)]`, the BCE sum. Dividing by n gives mean BCE. Thus minimising BCE is equivalent to maximising the Bernoulli likelihood.

**(c) Log-odds and coefficient interpretation**

Starting with `p=1/(1+e^(−z))`, we obtain `1−p=e^(−z)/(1+e^(−z))`. Therefore:

`p/(1−p)=e^z` and **ln[p/(1−p)]=z**.

For a linear term β1x1 with β1=0.8, increasing x1 by one unit while holding other inputs fixed increases log-odds by 0.8. It multiplies the odds by **e^0.8≈2.226**. This is an odds multiplier, not a probability multiplier.

**(d) Conditions and diagnosis**

Binary logistic regression requires a binary target, suitable independence of observations, linear log-odds in the specified features, no severe multicollinearity and sufficient informative events for the fitted complexity.

| Case | Problem | Response |
|---|---|---|
| Daily stock observations treated as independent rows | Serial dependence may violate independence | Use time-aware features, modelling and evaluation |
| CGPA_copy added beside CGPA | Perfect multicollinearity | Remove one duplicate |
| Eight positive cases with 40 features | Too few events for stable estimation; high overfitting risk | Reduce or regularise features and collect more positive examples |

Complete separation can also cause ordinary unregularised logistic coefficients to grow without a finite optimum.

**(e) Circular boundary and polynomial complexity**

The boundary is `−4+x1²+x2²=0`, or **x1²+x2²=2²**. It is a circle of radius 2 centred at the origin. It is nonlinear in the original inputs even though the model is linear in its coefficients after feature expansion.

Higher polynomial degree allows more complex boundaries. This often reduces bias but increases variance and overfitting risk, so degree should be selected using validation.

**(f) L2 regularisation and three classes**

Using the convention requested in this question:

**J=mean BCE+λΣ_(j=1)^p β_j².**

For each slope, the gradient is the ordinary BCE gradient plus **2λβ_j**. The intercept is not penalised. This convention uses λβ² rather than (λ/2)β², so its derivative has the factor 2.

For three classes, **One-vs-Rest** fits three binary classifiers, each separating one class from the other two. Select the class with the largest appropriate score. **Softmax regression** fits class scores jointly and uses `p_k=e^(z_k)/Σ_l e^(z_l)` so the three probabilities sum to 1. It is trained using multiclass cross-entropy.

## Q23 — Classification metrics

### Question

![Q23 original question](assets/subjective_questions/Q23_1.png)

![Q23 original question - continued](assets/subjective_questions/Q23_2.png)

### Answer

**(a) Accuracy under class imbalance**

If 95% of emails are not spam, a classifier that always predicts “not spam” has 95% accuracy but detects no spam. Accuracy hides this failure because the majority class dominates the total.

Taking spam as the positive class: TP is spam correctly flagged; FP is real email wrongly flagged; FN is spam wrongly allowed through; TN is real email correctly allowed through.

**(b) Precision, recall and F1**

**Precision=TP/(TP+FP)** measures how many predicted positive cases are actually positive.

**Recall=TP/(TP+FN)** measures how many actual positive cases are detected.

**F1=2PR/(P+R)=2TP/(2TP+FP+FN)** is the harmonic mean of precision and recall. It becomes low when either component is low, so a high value requires both reasonable precision and reasonable recall. A zero denominator requires a stated implementation convention.

**(c) One-vs-rest confusion matrices**

To evaluate one class k in a multiclass problem, treat class k as positive and combine all other classes into negative. The diagonal entry for k is TP. The other entries in its actual row are FN. The other entries in its predicted column are FP. All remaining entries are TN. Repeat this process separately for each class.

**(d) Macro and weighted F1**

Macro F1 is the simple average of the per-class F1 scores, giving every class equal importance. Weighted F1 weights each class's F1 by its number of actual observations.

They differ substantially when the classes are imbalanced and performance differs across classes. A poorly handled rare class can strongly reduce macro F1 while having little effect on weighted F1. Macro F1 is the mean of the individual F1 scores, not generally the harmonic mean of macro precision and macro recall.

**(e) Metric priorities**

| Application | Priority | Explanation |
|---|---|---|
| Cancer screening | Recall/sensitivity | Missing a true case can delay treatment, so false negatives are especially costly. Specificity and other clinical constraints must still be checked. |
| Spam filter that must preserve real email | Spam precision and a low false-positive rate | False spam alarms can hide important genuine messages. |
| Balanced three-class product classification | Macro F1, alongside accuracy | Macro F1 gives all classes equal emphasis and checks both precision and recall. |

**(f) Lowering the threshold**

Lowering the threshold from 0.5 to 0.3 marks more observations as positive. On the same fixed dataset, true positives cannot decrease, so recall cannot decrease. False positives may increase and precision often falls. However, a precision decrease is not guaranteed: it depends on the labels of the newly included observations.

## Q24 — Decision trees and Gini

### Question

![Q24 original question](assets/subjective_questions/Q24_1.png)

### Answer

**(a) Parts of the tree and prediction paths**

The root is **Attendance≤74?**, at depth 0. The Hours≤3.5? node is an internal decision node at depth 1. A branch is an edge connecting a test to its outcome, such as the Yes edge from the root. A leaf is a final prediction node, such as Placed.

The root and the Hours node form a parent–child pair. Count depth as the number of edges from the root: the root's Yes leaf, Not Placed, has depth 1. The two leaves below the Hours node have depth 2.

For S5, Attendance=68≤74, so follow the root's Yes branch and predict **Not Placed**. For S2, Attendance=80>74, so move to the Hours node. Since Hours=4>3.5, follow No and predict **Placed**.

**(b) Gini impurity as a mismatch probability**

For class proportions p1,…,pK:

**Gini=1−Σp_k².**

If we independently draw two items with replacement, the probability that both belong to class k is p_k². Summing gives the probability of matching classes. Its complement is the probability of a mismatch, which is Gini impurity.

For three apples and two oranges, p_A=3/5 and p_O=2/5. Therefore:

**Gini=1−(3/5)²−(2/5)²=12/25=0.48.**

**(c) Selecting the categorical split**

For each child, calculate `1−p_E²−p_U²`. Then weight the two child impurities by their sample counts out of 10.

| Candidate | Yes E/U | No E/U | Gini Yes | Gini No | Weighted Gini |
|---|---|---|---:|---:|---:|
| Field=Science | 4/1 | 2/3 | 0.3200 | 0.4800 | 0.4000 |
| Education=UG | 1/3 | 5/1 | 0.3750 | 0.2778 | **0.3167** |
| Education=PG | 2/1 | 4/3 | 0.4444 | 0.4898 | 0.4762 |
| Education=PhD | 3/0 | 3/4 | 0 | 0.4898 | 0.3429 |

For example, UG gives `(4/10)(0.375)+(6/10)(0.277778)=0.316667`. Therefore, choose **UG versus the remaining education categories**. CART uses binary splits, so the categories are divided into two groups rather than three separate branches.

**(d) Numerical thresholds and regression leaves**

Sort the distinct numerical feature values. Generate candidate thresholds from the midpoints between neighbouring distinct values. Evaluate each allowed threshold and select the one with the best impurity reduction.

For squared-error regression trees, impurity is based on within-node squared error or variance. A leaf predicts the mean target. To prove this, minimise `S(c)=Σ(y_i−c)²`. Its derivative is `−2Σ(y_i−c)`. Setting it to zero gives **c=Σy_i/n=ȳ**, and the second derivative 2n is positive.

**(e) Boundary shapes, strengths and limitations**

Each ordinary tree split tests only one feature against a threshold. Its boundary is therefore perpendicular to that feature's axis. Combining these tests produces intervals in 1D, rectangles in 2D and box-shaped regions in higher dimensions.

Four advantages are that small trees are easy to interpret, they represent nonlinear interactions, they generally do not need scaling, and they support both classification and regression.

Four limitations are that they can overfit, are unstable under small data changes, use greedy choices that may miss a better overall tree, and approximate smooth or diagonal relationships using many step-like regions. Regression trees also do not extrapolate beyond their learned leaf values.

**(f) Leaf predictions**

A classification leaf with 7 Placed and 3 Not Placed observations predicts **Placed**, the majority class. Its empirical Placed probability is 7/10=0.7.

A squared-error regression leaf with [61,64,70] predicts the mean: **(61+64+70)/3=65**. The mean minimises the squared error within that leaf.

## Q25 — Entropy and pruning

### Question

![Q25 original question](assets/subjective_questions/Q25_1.png)

![Q25 original question - continued](assets/subjective_questions/Q25_2.png)

### Answer

**(a) Entropy and information gain**

For class probabilities p_k, entropy is:

**H=−Σp_k log₂(p_k)**, with a zero-probability term treated as zero.

For a split into children, information gain is:

**IG=H(parent)−Σ_child (n_child/n_parent)H(child).**

A useful split has low weighted child entropy and therefore high information gain. For two classes, binary entropy is zero at p=0 and p=1, reaches 1 bit at p=0.5 and is symmetric about 0.5. Draw it as an inverted bowl with these three points labelled.

![Diagram to reproduce in the exam](assets/exam_diagrams/binary_entropy.png)

**(b) Why Student ID is misleading and how gain ratio helps**

A unique Student ID can divide the training data into one-observation groups. Every group is pure, so its entropy is zero and the training information gain is maximal. However, the split memorises identities rather than learning a pattern for unseen students.

For child proportions q_j:

**SplitInfo=−Σq_j log₂q_j.**

**Gain ratio=Information gain / SplitInfo.**

Split information measures how much the split fragments the data. The ratio reduces the preference for attributes with many outcomes. A gain screen is commonly used before comparing ratios so that an almost uninformative split does not win through a very small denominator.

**(c) CART, ID3 and C4.5**

| Aspect | CART | ID3 | C4.5 |
|---|---|---|---|
| Main classification criterion | Gini impurity | Information gain | Gain ratio with gain safeguards |
| Regression criterion | Squared-error reduction | Not an original regression method | Primarily a classification method |
| Split form | Binary | Usually multiway categorical | Multiway categorical and binary numerical thresholds |
| Feature types in the algorithm | Numerical and categorical binary partitions | Mainly categorical in its original form | Categorical and numerical |
| Main tasks | Classification and regression | Classification | Classification |

The capabilities of a particular software library may differ from those of the abstract algorithm, especially for native categorical support.

**(d) Pre-pruning controls**

| Control | Meaning |
|---|---|
| max_depth | Limits the number of edges on a root-to-leaf path |
| min_samples_split | Minimum observations required before a node is eligible to split |
| min_samples_leaf | Minimum observations allowed in each resulting leaf |
| max_leaf_nodes | Limits the total number of leaves |
| min_impurity_decrease | Requires a minimum weighted reduction in impurity |

A node with 6 rows satisfies min_samples_split=4. However, a split into 1 and 5 rows is **not allowed**, because the one-row child violates min_samples_leaf=2. All relevant conditions must hold.

**(e) Cost-complexity pruning**

The pruning objective is **R_α(T)=R(T)+α|L(T)|**, where R(T) is the tree's error or risk and |L(T)| is its leaf count. A larger α places a greater penalty on tree size.

For subtree T_t rooted at t, its effective pruning value is:

**α_t=[R(t)−R(T_t)]/[|L(T_t)|−1].**

The numerator is the risk increase from replacing the subtree by one leaf; the denominator is the number of removed leaves. Repeatedly pruning the smallest effective value generates a sequence of smaller trees. Evaluate their α values using validation or cross-validation and select a suitable trade-off between error and complexity.

**(f) Reduced-error pruning decisions**

Keep the pruning of subtree A: validation accuracy stays at 17/20 while the tree becomes simpler. Reject the pruning of B: it reduces accuracy from 17/20 to 16/20. This rule accepts simplification when validation performance does not fall.

## Q26 — Ensembles and Random Forest

### Question

![Q26 original question](assets/subjective_questions/Q26_1.png)

### Answer

**(a) Why diversity matters**

An ensemble is useful when its members do not all make the same mistakes. For two equally weighted models with errors +4 and −4, the average error is zero. With errors +4 and +4, the average error is still +4. Thus averaging can cancel different errors, but cannot remove an error shared by every member.

**(b) Voting and stacking**

Hard voting chooses the class predicted by the majority of models. Soft voting averages their class probabilities and chooses the class with the highest average probability. Stacking trains a second model, called a meta-model, to combine the base-model predictions.

The stacking meta-model should learn from out-of-fold predictions. Each such prediction comes from a base model trained without that observation. Using ordinary in-sample predictions would give the meta-model unrealistically accurate training inputs, which can cause leakage and poor generalisation.

**(c) Bootstrap omission probability and bagging**

A bootstrap sample makes n independent draws with replacement from n rows. One draw excludes a particular row with probability 1−1/n. All n draws exclude it with probability:

**P(omitted)=(1−1/n)^n → e⁻¹≈0.368.**

Thus approximately 36.8% of rows are omitted from each large bootstrap sample. Bagging fits models to different bootstrap samples and averages or votes. Its main effect is to reduce variance by averaging fluctuations in the fitted models, especially when the base models are unstable and their errors are not perfectly correlated.

**(d) Random choices and hyperparameters in a Random Forest**

A Random Forest introduces randomness by using different bootstrap samples for different trees and by considering a random subset of features at each split.

If credit score is always available and is very strong, many trees may choose it early and become similar. Temporarily excluding it from some candidate feature sets encourages alternative useful splits. This reduces prediction correlation and makes averaging more effective.

| Setting | Meaning |
|---|---|
| n_estimators | Number of trees |
| max_features | Number or fraction of features considered at a split |
| bootstrap | Whether each tree uses sampling with replacement |
| max_samples | Size of each bootstrap sample when bootstrap sampling is enabled |

**(e) Out-of-bag evaluation and Extra Trees**

A row is out-of-bag for a tree if that row was not included in the tree's bootstrap sample. To calculate an OOB score, predict each training row using only the trees for which it was OOB, combine those predictions and compare them with its true target.

Extra Trees add randomness by choosing random candidate split thresholds instead of always searching all candidate thresholds. A good split is then chosen from the random candidates. Common implementations use the full dataset by default, though bootstrap sampling can also be configured.

**(f) Strengths and limitations**

Four strengths of Random Forest are strong nonlinear prediction, automatic representation of interactions, lower variance than a single deep tree, and little need for feature scaling.

Four limitations are reduced interpretability compared with a small tree, greater memory and prediction cost, weak regression extrapolation beyond learned target ranges, and the need for care with severe imbalance or noisy data. Impurity-based feature importance can also favour features with many possible splits.

**(g) Correlation and ensemble variance**

For M trees with equal prediction variance σ² and common pairwise correlation ρ:

**Var(average)=σ²[ρ+(1−ρ)/M].**

This follows from adding M individual variances and M(M−1) pairwise covariances, then dividing by M².

With M=200, Forest A has factor `0.9+0.1/200=0.9005`. Forest B has factor `0.4+0.6/200=0.403`. If individual variances are comparable, **Forest B has substantially lower ensemble variance**, despite slightly weaker individual trees.

As M grows, the variance approaches ρσ². Forest A has a high correlation floor, so adding many more trees has little effect. Lower variance alone does not guarantee lower total test error if B has much greater bias, so confirm using validation.

## Q27 — Gradient boosting

### Question

![Q27 original question](assets/subjective_questions/Q27_1.png)

### Answer

**(a) Boosting versus bagging**

| Aspect | Bagging | Boosting |
|---|---|---|
| Training | Models can be trained independently, often in parallel | Models are added sequentially |
| Data or targets | Commonly uses bootstrap samples with original targets | Fits a correction based on the current ensemble's loss gradient |
| Combination | Average or vote | Add weighted corrections |
| Main purpose | Mainly reduce variance | Improve the fitted function, often reducing bias strongly |

Boosting can also affect variance, and either method can overfit in unsuitable settings. These effects are not exclusive guarantees.

**(b) Initial value and function-space gradient descent**

For squared-error regression, choose a constant F0 that minimises `Σ(y_i−F0)²`. Differentiating gives `−2Σ(y_i−F0)=0`, so **F0=ȳ**.

For per-row half-squared loss `L=(1/2)(y−F)²`, differentiation gives `∂L/∂F=F−y`. Therefore, the negative gradient is **y−F**, the residual.

At each boosting stage, fit a tree to these negative-gradient values. The tree defines a new correction to the prediction function. Adding a small amount of this correction is called **gradient descent in function space**, because the object being improved is the whole prediction function rather than just one fixed coefficient vector.

**(c) Boosting update and learning rate**

**F_m(x)=F_(m−1)(x)+αT_m(x).**

After M trees:

**F_M(x)=F0(x)+αΣ_(m=1)^M T_m(x).**

The learning rate α controls each tree's contribution. A small α usually requires more trees but makes each correction more cautious. A large α makes faster changes but may overshoot or fit noise. Tune α and the tree count together and use validation or early stopping.

**(d) Initial score and pseudo-residuals for classification**

The best constant positive-class probability is the positive fraction:

`p0=N1/(N0+N1)`.

Convert this to log-odds:

**F0=ln[p0/(1−p0)]=ln(N1/N0)**, when both classes are present.

Writing BCE in terms of the score F gives `L=ln(1+e^F)−yF`. Its derivative is `e^F/(1+e^F)−y=p−y`. Therefore, the next tree's target is the negative gradient:

**r_i=y_i−p_i.**

**(e) Regression trees for classification and leaf corrections**

The pseudo-residuals y_i−p_i are continuous numbers, even though the original labels are binary. A regression tree is used to approximate these continuous corrections, while the final sigmoid converts the updated scores to class probabilities.

For a leaf j, use a second-order Taylor approximation to the total BCE after adding a constant γ_j. The first derivative sum is Σ(p_i−y_i), and the second derivative sum is Σp_i(1−p_i). Setting the approximate derivative to zero gives:

`Σ(p_i−y_i)+γ_jΣp_i(1−p_i)=0`.

Hence:

**γ_j=Σr_i / Σp_i(1−p_i)**, with the sums taken over that leaf.

Multiply the correction by the learning rate when updating the ensemble score.

**(f) Tree depth and overfitting**

Boosting often uses shallow trees because each tree should make a limited correction, with many stages gradually building the function. Random Forest often uses deeper trees to obtain flexible low-bias members; averaging then reduces their variance.

Boosting can overfit when it uses too many stages, excessive depth or an aggressive learning rate, especially when targets contain noise or extreme outliers. Validation-based stopping and suitable regularisation help control this.

**(g) Evaluating configurations**

- **Learning rate 1.0 with 500 trees:** Large corrections and many stages create a substantial risk of overfitting or unstable progress. Validation error may initially fall and then rise.
- **Learning rate 0.01 with 20 trees:** The total adjustment may be too small, producing underfitting and a high validation error. More stages may be needed.
- **2,000 deep trees with extreme target outliers:** Squared-error boosting may focus heavily on the outliers and memorise noise. Shallower trees, a robust loss and early stopping are suitable alternatives.

These are expected risks. The actual effect must be checked on held-out data.

## Q28 — K-Means

### Question

![Q28 original question](assets/subjective_questions/Q28_1.png)

### Answer

**(a) Matching tasks**

| Example | Task |
|---|---|
| Grouping customers with similar behaviour | Clustering |
| Finding items frequently bought together | Association-rule mining |
| Detecting an unusual transaction | Anomaly detection |
| Reducing 100 features to 2 | Dimensionality reduction |
| Predicting the next word | Usually self-supervised sequence prediction |

Next-word targets can be generated from the text itself. Therefore, this is usually described more precisely as self-supervised learning than as an ordinary clustering-style unsupervised task.

**(b) Centroid and WCSS**

A centroid is the coordinate-wise mean of the observations assigned to a cluster. Within-Cluster Sum of Squares measures the total squared distance from each point to its own centroid:

**WCSS=Σ_(k=1)^K Σ_(i∈C_k)||x_i−μ_k||².**

The optimal WCSS cannot increase when K increases, because extra centres can preserve an existing solution or split a group more closely. At K=n, every observation can be its own cluster and **WCSS=0**. Independently fitted local solutions can sometimes fail to follow this monotonic pattern because of poor initialisation.

**(c) Objective, valid partition and Lloyd's algorithm**

K-Means minimises WCSS over the assignments and centroids. A valid hard partition satisfies three rules: every point is assigned, each point belongs to exactly one cluster, and the required clusters are nonempty.

Lloyd's algorithm proceeds as follows:

1. Choose K initial centroids.
2. Assign every point to its nearest centroid.
3. Replace each centroid with the mean of its assigned points.
4. Repeat assignment and update until the assignments or centroids stop changing.

The assignment step cannot increase the objective because each point chooses the nearest current centre. The update step cannot increase it because the mean minimises squared distances within a cluster. Since the objective is non-negative, the process reaches a stable local solution under suitable tie and empty-cluster handling. It is not guaranteed to find the global minimum.

**(d) Elbow method**

Fit several K values and plot WCSS against K. The elbow is the point after which additional clusters produce relatively small improvements. It suggests a compromise between compact clusters and model complexity.

An elbow may be unclear or subjective, so it should be supported by silhouette scores, domain knowledge and the purpose of the grouping.

**(e) Silhouette coefficient**

For observation i, a_i is its mean distance to the other points in its own cluster. For every other cluster, calculate the mean distance from i to that cluster; b_i is the smallest of those means.

**S_i=(b_i−a_i)/max(a_i,b_i).**

A value near 1 indicates that the observation is close to its own cluster and well separated from others. A value near 0 suggests a boundary or overlapping groups. A negative value indicates that another cluster is closer on average. A singleton cluster usually receives silhouette 0 by convention.

**(f) Limitations and initialisation**

K-Means works best for compact clusters with reasonably similar spread. Curved groups may be divided incorrectly. Unequal-density or unequal-spread groups can be represented poorly. Outliers can pull a centroid away from the main group. Feature scales affect distances, and poor starting centroids can lead to an inferior local solution.

K-Means++ chooses the first centre and then selects further centres with probability weighted by squared distance from the nearest chosen centre. This encourages spread-out initial centres and improves typical results, but does not guarantee a global optimum.

**(g) Choosing K**

Choose **K=3** as a strong candidate. It has the highest mean silhouette, **0.61**, and WCSS falls sharply from 410 at K=2 to 190 at K=3. The WCSS improvement becomes smaller at larger K, although K=4 may also be considered from the elbow shape.

WCSS rewards compactness and decreases with additional optimal clusters. Silhouette also considers separation from other clusters. Since they measure different properties, they need not select the same K.

## Q29 — DBSCAN and soft clustering

### Question

![Q29 original question](assets/subjective_questions/Q29_1.png)

### Answer

**(a) Motivation and definitions**

K-Means requires K in advance, prefers compact roughly spherical groups, is sensitive to outliers and assigns every observation to a cluster. These limitations motivate DBSCAN, which identifies connected dense regions and allows isolated observations to remain noise.

In DBSCAN, **ε** is the neighbourhood radius. **MinPts** is the minimum number of observations in an ε-neighbourhood, **including the point itself**, required for a core point.

- A **core point** has at least MinPts observations in its ε-neighbourhood.
- A **border point** is not core but lies within ε of a core point.
- A **noise point** is neither core nor border in the final clustering.

**(b) Counting the point itself**

With MinPts=4, a point with three other neighbours has a neighbourhood count of **3+1=4**. Therefore, it is a core point. The common mistake is to exclude the point itself from the count.

**(c) DBSCAN procedure**

1. Choose an unvisited point and find its ε-neighbours.
2. If it is not core, mark it provisionally as noise.
3. If it is core, start a new cluster and add its neighbours.
4. For every newly reached core point, expand the cluster through its neighbours. Include reachable border points without expanding through them.
5. Repeat until all points have been visited.

A point initially marked noise can later become a border point if it is reached from a core point. The initial noise label is therefore provisional.

**(d) Density relationships**

Point q is **directly density-reachable** from p if p is core and q is within ε of p. Point q is **density-reachable** from p if a chain of directly density-reachable steps connects p to q. These are not generally symmetric, because a border point may be reached from a core point but cannot expand the chain in reverse.

Two points are **density-connected** if both are density-reachable from some common point. Density-connectedness is symmetric. For core points within the same density-connected component, reachability works in both directions.

**(e) K-Means and DBSCAN**

| Property | K-Means | DBSCAN |
|---|---|---|
| Cluster shape | Best for compact, roughly spherical groups | Can identify irregular connected shapes |
| Number of clusters | K must be supplied | Emerges from ε, MinPts and the data |
| Outliers | Assigned to a centroid | Can be labelled noise |
| Varying density | Can struggle with unequal spreads and densities | A single global ε can also struggle with strongly varying densities |
| New-point assignment | Assign to the nearest fitted centroid | Requires an explicit extension, such as a rule based on nearby fitted core points |

**(f) Hard clustering, soft clustering and GMM**

Hard clustering assigns one membership to an observation; DBSCAN may instead label it noise. Soft clustering gives degrees or probabilities of membership in different groups.

A Gaussian Mixture Model represents the data density as a weighted sum of Gaussian distributions. These distributions can overlap. For a new observation, posterior probabilities express how strongly it belongs to each component.

Use **DBSCAN** for GPS pickups along winding roads with isolated glitches, because it can represent irregular shapes and noise. Use **GMM** for viewers who may belong to two genres and need percentage memberships. Use **K-Means** for five compact round groups when simple assignment of new points is required.

**(g) One-dimensional DBSCAN example**

At ε=0.6 and MinPts=3, count the point itself and include neighbours at exactly ε:

| Position | Neighbour count | Type |
|---:|---:|---|
| 0 | 2 | Border |
| 0.6 | 3 | Core |
| 1.1 | 3 | Core |
| 1.5 | 2 | Border |
| 4.0 | 1 | Noise |
| 7.0 | 2 | Border |
| 7.4 | 3 | Core |
| 7.9 | 2 | Border |

The clusters are **{0,0.6,1.1,1.5}** and **{7.0,7.4,7.9}**. Position 4.0 is noise.

If ε increases to 2.5, position 4.0 has only itself and 1.5 in its neighbourhood, so it is still not core. However, 1.5 is now core and is exactly 2.5 units away. Therefore, **4.0 becomes a border point of the left cluster**. It does not connect to the right cluster, whose nearest point is 3 units away.

# Worked Numericals

## N1 — Scaling salaries

### Question

![N1 original question](assets/subjective_questions/N1_1.png)

### Answer

**Method.** Use the minimum and maximum for Min-Max scaling, the population mean and standard deviation for standardisation, and the median and IQR for Robust scaling. Apply the same fitted values to every salary.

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

**Method.** Fit the OLS line using centred sums, then evaluate every metric from the same residuals. Stipends and absolute prediction errors are measured in thousand rupees.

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

**Method.** Include a column of ones for the intercept. Form the normal equations, solve for the three coefficients, and verify the solution by substituting it into all four observations.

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

**Method.** Use the gradient of the stated half-squared loss. For each update, compute both gradient components from the current old parameter vector and then update them simultaneously.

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

**Method.** Take the mean and population variance of the five fitted predictions. Bias is the mean prediction minus the stated true value; expected test MSE is bias squared plus model variance plus noise variance.

Treat the five listed fitted predictions as equally likely training outcomes; divide variance by 5.

**(a)** A: mean=(8+9+10+11+12)/5=10; true value10; bias=0; bias²=0; variance=(4+1+0+1+4)/5=**2**.

B: mean=(6.5+7+7.5+7+7)/5=7; true value9; bias=−2; bias²=4; variance=(0.25+0+0.25+0+0)/5=**0.1**.

**(b)** Add noise variance1: **MSE_A=0+2+1=3**; **MSE_B=4+0.1+1=5.1**.

**(c)** A has higher variance: simplify/regularise or add representative data. B has high bias: add useful nonlinear features or increase appropriate model capacity. Each model uses its own stated true target value in this question.

## N6 — Three-class confusion matrix

### Question

![N6 original question](assets/subjective_questions/N6_1.png)

### Answer

**Method.** The rows are actual classes and the columns are predicted classes. Build a separate class-versus-rest table for each class before calculating precision, recall and F1.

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

**Method.** Centre the observations, divide cross-products by n−1 to obtain the sample covariance, and choose the unit eigenvector with the largest eigenvalue. Add the mean back during reconstruction.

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

**Method.** Centre x and y to calculate Sxx and Sxy. With an unpenalised intercept, recover the intercept as ȳ−m x̄ after finding each penalised slope.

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

**Method.** For forecasting, replace unknown future shocks by their conditional mean, zero. In a multi-step AR forecast, reuse the previous forecast whenever the actual future value is unavailable.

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

**Method.** Calculate the linear scores first, convert them to probabilities with the sigmoid, and use those same probabilities in BCE and the mean gradient. Do not round intermediate probabilities.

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

**Method.** Count the class frequencies at the root and in each child. Weight child entropy or Gini by the number of observations in that child; an unweighted average is only correct for equally sized children.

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

**Method.** For each candidate threshold, use the target mean on each side and calculate the total child SSE. The pruning part uses the separate risk values supplied in its table, not the raw SSE values.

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

**Method.** Hard voting combines predicted labels, while soft voting combines probabilities. In OOB evaluation, a row can be scored only using trees that did not train on that row.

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

**Method.** For regression, start from the target mean and fit each tree to the current residuals. For classification, work in log-odds scores and use the stated second-order leaf corrections before applying the learning rate.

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

**Method.** Use Euclidean distance for assignments and silhouette, but squared Euclidean distance for WCSS. In DBSCAN, include the point itself when counting neighbours and include distances exactly equal to ε.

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
