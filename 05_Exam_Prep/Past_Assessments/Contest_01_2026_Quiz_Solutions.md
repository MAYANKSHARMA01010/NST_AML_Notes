# AML - Contest 1 - 2024 Batch

Date: 25 September 2026 · 30 questions

Source: [Newton School quiz review](https://my.newtonschool.co/course/hw9744p7cdhu/assessment/bsny397f77pj)

Archived 11 December 2026. Original question order, options, figures and portal answers are preserved. Personal selections and scores are omitted. Additional study notes are explicitly labelled.

## Quick answer key

| Question | Answer |
| :--- | :--- |
| 1 | A |
| 2 | D |
| 3 | B |
| 4 | A |
| 5 | B |
| 6 | C |
| 7 | A |
| 8 | A |
| 9 | B |
| 10 | B |
| 11 | A |
| 12 | A |
| 13 | A |
| 14 | B |
| 15 | A |
| 16 | B |
| 17 | A |
| 18 | A |
| 19 | A |
| 20 | A |
| 21 | A |
| 22 | D |
| 23 | C |
| 24 | B |
| 25 | C |
| 26 | A |
| 27 | A |
| 28 | 90.0 |
| 29 | 203.0 |
| 30 | 78.0 |

## Question 1

For symmetric values  x∈{-2,-1,0,1,2}  and target  y=x^2 , the Pearson correlation between  x  and  y  is zero. What conclusion is justified?

**A.** Zero Pearson correlation can miss a strong nonlinear relationship, so  x  should not be discarded without further validation.

**B.** The target is independent of  x .

**C.** The feature has zero variance.

**D.** A variance threshold will always identify  x  as irrelevant.

**Correct answer: A**

### Portal explanation

Explanation: Positive and negative linear contributions cancel under symmetry, even though  y  is completely determined by  x . Pearson correlation measures linear association, not all dependence.

## Question 2

Which feature-selection family repeatedly trains and validates a chosen model on candidate feature subsets?

**A.** Scaling

**B.** Imputation

**C.** Filter methods

**D.** Wrapper methods

**Correct answer: D**

### Portal explanation

Explanation: Wrapper methods compare candidate subsets through model training and validation; filter methods screen features using simpler statistical or structural rules.

## Question 3

The four labelled points are candidate model complexities on the total expected error curve. Which represents the most optimal model complexity?  
  
![Original question figure](assets/5ee061da21dd44079fca003693aaf722.png)

**A.** Point A

**B.** Point B

**C.** Point C

**D.** Point D

**Correct answer: B**

### Portal explanation

Explanation: Point B is at the minimum of total expected error, where the reduction in squared bias is balanced against the growth in variance.

## Question 4

![Original question figure](assets/d428869ed55947bc9ab0105a16d56c78.png)Which set of matches is correct?

**A.** (i)--b--p, (ii)--c--q, (iii)--a--r

**B.** (i)--a--r, (ii)--b--p, (iii)--c--q

**C.** (i)--b--r, (ii)--c--p, (iii)--a--q

**D.** (i)--c--q, (ii)--a--r, (iii)--b--p

**Correct answer: A**

### Portal explanation

Explanation: High and similar scores indicate a good fit with low bias and variance; low and similar scores indicate underfitting with high bias; a large training-validation gap indicates overfitting and high variance.

## Question 5

How many of the following statements are correct, and which are they?  
a) The true bias and variance can always be calculated from a real-world dataset.  
b)  MSE=Bias+Variance+Irreducible Error .  
c) Very high training accuracy but low validation accuracy is evidence of high variance.  
d) Adding more data always fixes a high-bias problem.  
e) Cross-validation helps estimate the stability of model performance.

**A.** One statement: c only

**B.** Two statements: c and e

**C.** Three statements: b, c, and e

**D.** Two statements: a and d

**Correct answer: B**

### Portal explanation

Explanation: Statements c and e are correct. Exact theoretical bias and variance are generally unavailable in real problems; the correct decomposition is  MSE=Bias^2+Variance+Irreducible Error ; and more data does not necessarily repair underfitting.

## Question 6

Assertion (A): Including  x^2  as a column in the design matrix allows the model to fit a non-linear (curved) relationship with respect to the input  x , while remaining a linear model in its parameters.  
  
Reason (R): Ordinary Least Squares (OLS) requires every feature column in the design matrix to be a linear transformation of the raw input variables.

**A.** Both A and R are true, and R correctly explains A.

**B.** Both A and R are true, but R does not explain A.

**C.** A is true, but R is false.

**D.** A is false, but R is true.

**Correct answer: C**

### Portal explanation

Explanation: The assertion is true but the reason is false. OLS requires linearity in the coefficients; predictor columns may contain transformations such as  x^2 , provided the model remains linear in the unknown parameters.

## Question 7

Suppose a dataset contains 11 features. Match the requirement in Column I with the appropriate feature-selection technique in Column II.  
  
![Original question figure](assets/3dc93c8881314242981d4692f088fd5d.png)

Which of the following is the correct matching?

**A.** A–2, B–3, C–4, D–1

**B.** A–3, B–2, C–4, D–1

**C.** A–2, B–4, C–3, D–1

**D.** A–1, B–3, C–2, D–4

**Correct answer: A**

> Study explanation (added): A-2 uses forward selection to add three features; B-3 uses backward elimination to remove three; C-4 removes redundant correlated inputs; D-1 screens by variance. The portal displays the correct option but no explanation.

## Question 8

Assume an epoch visits every training example once. Which statements are correct?  
  
I. BGD forms one update from all n training examples.  
  
II. SGD forms n one-example updates.  
  
III. Mini-batch GD with batch size b forms  ⌈n/b⌉  updates.  
  
IV. Validation examples contribute to the training gradient by default.

**A.** I, II, and III only

**B.** I and IV only

**C.** II and III only

**D.** I, II, III, and IV

**Correct answer: A**

### Portal explanation

Explanation: BGD, SGD, and mini-batch GD differ in the number of training examples used per update. Validation data is not used to compute training gradients.

## Question 9

The operations below are deliberately shuffled:  
I. Initialise  θ  and choose the number of epochs.  
II. Compute  ∇L=2/mX^⊤(Xθ-y) .  
III. Update  θ←θ-α∇L .  
IV. Compute predictions  ŷ=Xθ .  
V. Compute residuals  ŷ-y .  
VI. Repeat until the chosen number of epochs is completed. Which ordering is correct?

**A.** I, IV, II, V, III, VI

**B.** I, IV, V, II, III, VI

**C.** I, V, IV, III, II, VI

**D.** I, II, IV, V, III, VI

**Correct answer: B**

### Portal explanation

Explanation: After initialisation, predictions produce residuals; residuals produce the gradient; the gradient produces the parameter update; and the loop repeats. Every option keeps the first and last stages fixed, so the middle dependencies determine the answer.

## Question 10

Which equation is the normal equation obtained by setting the gradient of the MLR squared-error loss to zero?

**A.** Xθ=X^⊤y

**B.** X^⊤Xθ=X^⊤y

**C.** θ^⊤X=y^⊤X

**D.** XX^⊤θ=y

**Correct answer: B**

### Portal explanation

Explanation: Differentiating the squared-error loss gives  X^⊤(Xθ-y)=0 , which rearranges to the normal equation.

## Question 11

Assertion (A): Even when the training, validation, and test sets are drawn from an identical distribution, scaling and imputation statistics must still be estimated from the training set alone.  
  
Reason (R): If evaluation-set statistics are used during preprocessing, the reported validation or test performance may appear better than the model's true generalisation ability, because the fitted transformations have absorbed information that should have remained unseen. Choose the correct relationship.

**A.** Both A and R are true, and R correctly explains A.

**B.** Both A and R are true, but R does not explain A.

**C.** A is true, but R is false.

**D.** A is false, but R is true.

**Correct answer: A**

### Portal explanation

Explanation: Both statements are true. The assertion holds regardless of distributional similarity - what matters is procedural separation, not distributional identity. The reason correctly explains why: using evaluation data in preprocessing causes optimistic bias in reported performance, which is precisely the definition of data leakage.

## Question 12

Match each quantity in Column I with its formula in Column II.  
  
![Original question figure](assets/6e038e4b81e040dbb1f1cba789836fcb.png)  
  
Which set of pairings is correct?

**A.** 1--c, 2--a, 3--d, 4--e, 5--b

**B.** 1--c, 2--a, 3--e, 4--d, 5--b

**C.** 1--d, 2--a, 3--c, 4--e, 5--b

**D.** 1--c, 2--b, 3--d, 4--e, 5--a

**Correct answer: A**

### Portal explanation

Explanation: 1--c: SLR slope uses the sum of products of deviations divided by the sum of squared deviations of  x . 2--a: intercept is  y̅-mx̅ . 3--d: MSE gradient is  2/nX^⊤(Xθ-y) . 4--e: BGD subtracts the scaled gradient from current parameters. 5--b: expected MSE decomposes into squared bias, variance, and irreducible noise. Option B swaps the gradient with the update rule. Option C confuses the slope formula with the gradient. Option D swaps the intercept formula with the decomposition.

## Question 13

The following workflow stages are labelled but not presented in execution order:  
I. Define a measurable target and success metric.  
II. Deploy the approved model.  
III. Acquire and inspect relevant data.  
IV. Train candidate models and validate the choices.  
V. Fit preprocessing and feature transformations on training data.  
  
Which of the following sequence is correct?

**A.** I, III, V, IV, II

**B.** I, V, III, IV, II

**C.** III, I, V, IV, II

**D.** I, III, IV, V, II

**Correct answer: A**

### Portal explanation

Explanation: Problem definition precedes data work; data is then inspected, training-fitted transformations are prepared, candidates are trained and validated, and only an approved model is deployed.

## Question 14

The three figures A, B, and C show different training-loss behaviors during gradient descent. Match each figure with the appropriate optimization method.  
  
![Original question figure](assets/6db6dcc94f06444d89bc8b56e9f3ea6c.png)

1. Stochastic Gradient Descent (SGD)  
2. Mini-Batch Gradient Descent (Mini-Batch GD)  
3. Batch Gradient Descent (BGD)

Which of the following correctly matches the figures with the optimization methods?

**A.** A-1, B-2, C-3

**B.** A-3, B-1, C-2

**C.** A-2, B-1, C-3

**D.** A-1, B-3, C-2

**Correct answer: B**

### Portal explanation

Explanation: Figure A → BGD: Uses the entire training dataset to calculate each gradient update, producing a relatively smooth loss curve.  
Figure B → SGD: Uses one training sample at a time, so the gradient estimate has high variance, producing a highly noisy and fluctuating loss curve.  
Figure C → Mini-Batch GD: Uses a small batch of samples for each update, giving a balance between the smoothness of BGD and the noise of SGD.

## Question 15

Assertion (A): A degree-3 polynomial regression model  ŷ=β\_0+β\_1 x+β\_2 x^2+β\_3 x^3  satisfies the linearity assumption of linear regression. Reason (R): The linearity assumption requires the model to be linear in its parameters  β , not in the input variable  x . Choose the correct relationship.

**A.** Both A and R are true, and R correctly explains A.

**B.** Both A and R are true, but R does not explain A.

**C.** A is true, but R is false.

**D.** A is false, but R is true.

**Correct answer: A**

### Portal explanation

Explanation: The assertion is true: despite the nonlinear features  x^2  and  x^3 , the model is a linear combination of its parameters  β\_0,β\_1,β\_2,β\_3 , so it satisfies the linearity assumption. The reason correctly explains why - linearity refers to linearity in the parameters, not in the original input.

## Question 16

Which pair of statements is false?  
a) Linearity does not require every observed point to lie exactly on the fitted line.  
b) Homoscedasticity requires the residual spread to be approximately constant across fitted values.  
c) Residual normality requires every input feature to be normally distributed.  
d) The independence assumption requires that the residual for one observation is not correlated with the residual for any other observation.  
e) The no-multicollinearity assumption means that no predictor can have any correlation at all with another predictor.

**A.** a and d

**B.** c and e

**C.** b and c

**D.** b and e

**Correct answer: B**

### Portal explanation

Explanation: Statements c and e are false. Normality concerns the residuals, not each input feature. No-multicollinearity forbids perfect or near-perfect linear dependence among predictors, not all correlation - some correlation is expected in real data. Statements a, b, and d are correct descriptions of the five linear regression assumptions.

## Question 17

A placement cell builds a multiple linear regression model to predict the annual package ( y , in Lakhs) using three features: CGPA ( x\_1 ), IQ score ( x\_2 ), and Project Score ( x\_3 ). The fitted prediction equation on the training data is:  
 ŷ = 2.5 + 1.8(CGPA) + 0.05(IQ) + 0.3(Project Score) .  
The model is trained on  n=20  students and yields  RSS (Residual Sum of Squares)=80  and  TSS (Total Sum of Squares)=400 .  
Use the formula  R^2\_adj=1-n-1/n-p-1(1-R^2)  where  p  is the number of predictors (excluding the intercept).  
Let  a=R^2  and  b=R^2\_adj . Which of the following is correct?

**A.** a+b=1.5625

**B.** a-b=0.05

**C.** 10a+10b=15.00

**D.** a×b=0.70

**Correct answer: A**

### Portal explanation

Explanation:  R^2=1-80/400=0.80 , so  a=0.80 .  R^2\_adj=1-(19/16)(0.20)=1-0.2375=0.7625 , so  b=0.7625 . Correct Option :  0.80+0.7625=1.5625 .

## Question 18

Assertion (A): On a fixed training sample, adding a predictor that produces a small positive reduction in SSE (Sum of Squared Errors) can raise ordinary  R^2  while lowering Adjusted  R^2 .  
  
Reason (R): Adjusted  R^2  scales the unexplained proportion by a degrees-of-freedom factor involving both the sample size and the number of predictors, whereas ordinary  R^2  does not penalise the predictor count. Choose the correct relationship.

**A.** Both A and R are true, and R correctly explains A.

**B.** Both A and R are true, but R does not explain A.

**C.** A is true, but R is false.

**D.** A is false, but R is true.

**Correct answer: A**

### Portal explanation

Explanation: Both statements are true, and the reason explains the apparently conflicting movement: any SSE reduction can raise ordinary  R^2 , but the adjusted measure requires enough improvement to compensate for the lost degree of freedom.

## Question 19

Consider the following five statements about regression evaluation metrics.  
  
I. Adding a predictor to an OLS (Oridinary Least Squares) model with an intercept can never decrease training  R^2 .  
  
II. Adjusted  R^2  can decrease when a new predictor does not reduce SSE (Sum of Squared Errors) enough to justify the extra degree of freedom.  
  
III. Under MSE (Mean Square Error), a residual of magnitude 10 contributes exactly twice as much loss as a residual of magnitude 5.  
  
IV. A model with  R^2=0.95  on training data is guaranteed to generalise well to unseen data.  
  
V. MSE (Mean Square Error) penalises large errors more heavily than MAE (Mean Absolute Error) because it squares each residual.  
  
Let  a  be the number of correct statements and  b  the number of false statements. Which of the following holds?

**A.** 2a+b=8

**B.** a×b=8

**C.** a-b=3

**D.** a+2b=5

**Correct answer: A**

### Portal explanation

Explanation: Statements I, II, and V are correct ( a=3 ). Statement III is false ( 10^2/5^2=4  times, not twice). Statement IV is false (high training  R^2  does not guarantee generalisation - overfitting is possible). Thus  b=2 , and  2a+b=2(3)+2=8 . Option B:  a×b=6≠8 . Option C:  a-b=1≠3 . Option D:  a+2b=3+4=7≠5 .

## Question 20

Assertion (A): In Batch Gradient Descent, if the learning rate  α  is halved while the gradient  ∇L  remains unchanged, the direction of the parameter update vector stays the same but its magnitude is halved.  
Reason (R): The BGD update rule is  θ←θ-α∇L , so the update vector  -α∇L  scales linearly with  α .  
Choose the correct relationship.

**A.** Both A and R are true, and R correctly explains A.

**B.** Both A and R are true, but R does not explain A.

**C.** A is true, but R is false.

**D.** A is false, but R is true.

**Correct answer: A**

### Portal explanation

Explanation: Both statements are true. The update vector is  -α∇L . Halving  α  multiplies every component by  1/2 , preserving direction (sign of each component unchanged) and halving magnitude. The reason directly explains this via the linear dependence on  α .

## Question 21

A model  ŷ = Xβ  is trained with an intercept. The dataset and coefficient vector are:  
  
![Original question figure](assets/038ee110b8e047d598ffa1d41c3491e4.png)  
  
Compute the predictions  ŷ\_1 ,  ŷ\_2 , and  ŷ\_3 . Which of the following is correct?

**A.** ŷ\_1^2+ŷ\_2^2+ŷ\_3^2=279.20

**B.** ŷ\_1^2+ŷ\_2^2+ŷ\_3^2=289.20

**C.** ŷ\_1^2+ŷ\_2^2+ŷ\_3^2=280.20

**D.** ŷ\_1^2+ŷ\_2^2+ŷ\_3^2=269.20

**Correct answer: A**

### Portal explanation

Explanation: Predictions:  ŷ\_1=1.5+0.7(3)+1.3(4)=8.8 ,  ŷ\_2=1.5+0.7(5)+1.3(2)=7.6 ,  ŷ\_3=1.5+0.7(2)+1.3(7)=12.0 . Sum of squares:  77.44+57.76+144.00=279.20 .

## Question 22

Fit  ŷ=mx+c  using the four observations below and the usual OLS formulas.  
  
![Original question figure](assets/2039cc428ed34a80910f9789171b3188.png)  
  
If the fitted prediction at  x=5  is  ŷ(5) , report  2ŷ(5) .

**A.** 10

**B.** 15

**C.** 18

**D.** 20

**Correct answer: D**

### Portal explanation

Explanation: Here  x̅=2.5 ,  y̅=5 ,  ∑(x\_i-x̅)(y\_i-y̅)=(-1.5)(-3)+(-0.5)(0)+(0.5)(-1)+(1.5)(4)=10 ,  ∑(x\_i-x̅)^2=2.25+0.25+0.25+2.25=5 . Thus  m=10/5=2 ,  c=5-2(2.5)=0 ,  ŷ(5)=2(5)=10 , and  2ŷ(5)=20 .

## Question 23

Consider the following statements about simple and multiple linear regression.  
  
a) Squaring the residuals before summing prevents large positive and negative errors from cancelling, which is why MSE uses squared differences rather than signed differences.  
  
b) In SLR(Simple Linear Regression), the slope formula  m=∑(x\_i-x̅)(y\_i-y̅)/∑(y\_i-y̅)^2  divides the sum of products of deviations of  x  and  y  from their means by the sum of squared deviations of  y  from its mean.  
  
c) If  X  is  n×(p+1) , then  (X^⊤X)^-1  exists only when the  (p+1)  columns of  X  are linearly independent.  
  
d) Two perfectly correlated but non-identical feature columns (e.g.,  x  and  2x+1 ) cannot cause  X^⊤X  to become singular.  
  
e) The MLR prediction equation  ŷ=Xβ  produces an  n×1  vector when  X  is  n×(p+1)  and  β  is  (p+1)×1 .  
  
Which statements are correct?

**A.** a, b, and e only

**B.** a, c, and d only

**C.** a, c, and e only

**D.** b, c, and e only

**Correct answer: C**

### Portal explanation

Explanation: Statement a is correct (squaring prevents cancellation). Statement b is false - the SLR slope denominator uses  ∑(x\_i-x̅)^2 , not  ∑(y\_i-y̅)^2 ; a subtle but critical difference. Statement c is correct (invertibility requires linearly independent columns). Statement d is false - perfectly correlated columns (one is an affine transformation of the other) are linearly dependent and do make  X^⊤X  singular. Statement e is correct (matrix dimensions match).

## Question 24

A student collects the following four observations and attempts to fit  ŷ=mx+c  using the standard OLS formulas for  m  and  c .  
  
![Original question figure](assets/31a9d05eae074ed59ef08ca4ff0cdc8e.png)  
  
Which conclusion is most accurate?

**A.** ∑\_i(x\_i-x̅)^2=0  and  ∑\_i(x\_i-x̅)(y\_i-y̅)=0 , so the slope  m=0  and the intercept  c=y̅=4 .

**B.** ∑\_i(x\_i-x̅)^2=0 , making the slope formula undefined; the only identifiable prediction is the intercept-only value  y̅=4 .

**C.** Since  x̅=4  and  y̅=4 , the line  ŷ=x  is the unique OLS solution.

**D.** The slope is identifiable because the variation in  y  ( σ\_y^2>0 ) compensates for the zero variation in  x .

**Correct answer: B**

### Portal explanation

Explanation: All  x\_i  equal  x̅=4 , so  ∑\_i(x\_i-x̅)^2=0 . The denominator of the slope formula is zero, making  m  undefined - not zero

> Study clarification: the fitted value at the observed x = 4 is uniquely 4. The coefficients are not unique: any pair with 4m + c = 4 minimizes squared error. Predictions at other x values are not identified by these data.

## Question 25

A dataset has the following columns: Age (numerical, no missing values), City (categorical with 120 unique cities), Annual\_Income (numerical, right-skewed with extreme outliers, 8% missing), and Customer\_ID (unique integer identifier for each row).  
A student proposes these preprocessing steps after splitting into train/validation/test:  
a) Mean-impute Annual\_Income using training statistics.  
b) Apply min-max scaling to Age using training statistics.  
c) One-hot encode City, fitting categories on training data.  
d) Include Customer\_ID as a numerical predictor.  
e) Apply median imputation to Annual\_Income using training statistics.  
Which combination produces a leakage-free and technically sound pipeline?

**A.** a, b, c, and d

**B.** a, b, and c only

**C.** b, c, and e only

**D.** b, c, d, and e

**Correct answer: C**

### Portal explanation

Explanation: Median imputation (e) is preferred over mean imputation (a) for skewed data with outliers. Customer\_ID is a unique identifier with no predictive value and risks overfitting, so (d) is wrong. Steps b, c, and e are leakage-free (fitted on training data) and technically appropriate.

## Question 26

A classification algorithm produces the following Multi-class Confusion Matrix:  
  
![Original question figure](assets/9909efcce7af43bcb5ce3d7cee966d60.png)  
  
For **Class 2**, calculate the **F1-score**. Which of the following is correct?

**A.** F1 = 0.667

**B.** F1 = 0.750

**C.** F1 = 0.800

**D.** F1 = 0.720

**Correct answer: A**

### Portal explanation

Explanation: For Class 2:
 TP = 30 .
 FP = 5 + 5 = 10 .
 FN = 10 + 10 = 20 .
 Precision = TP/TP + FP = 30/30 + 10 = 0.750 .
 Recall = TP/TP + FN = 30/30 + 20 = 0.600 .
 F1 = 2 ×(Precision ×Recall)/Precision + Recall .
 = 2 ×(0.750 ×0.600)/0.750 + 0.600 = 0.667 .

## Question 27

Exam score is predicted from hours studied ( x\_1 ) and attendance percentage ( x\_2 ) with an intercept,  
using the MSE loss  L=1/n∑\_i(ŷ\_i-y\_i)^2  and   
gradient  ∇L=2/nX^⊤(Xθ-y) .  
  
![Original question figure](assets/599c0c68ee284c90be73a54149976cda.png)  
  
Use  θ\_0=[0,0,0]^⊤  and  α=0.0001 . The dry-run steps for one epoch of Batch Gradient Descent are shown below with eight blanks labelled a-h.  
Step 1. Design matrix and targets:   
![Original question figure](assets/5594f27b96e44cbbafac060cb639a4e6.png)  
Step 2. Predictions:  ŷ=Xθ\_0=[0,0,0,0]^⊤ .  
Step 3. Residuals:  r=ŷ-y=[-25, a, -45, b]^⊤ .  
Step 4.  X^⊤r=[c, d, e]^⊤ .  
Step 5. Gradient:  ∇L=24 X^⊤r=[f, g, h]^⊤ .  
Step 6. Update:  θ\_1=θ\_0-α ∇L .  
  
Let  S=a+b+c+d+e+f+g+h . What is  -2S ?

**A.** 29,910

**B.** -29,910

**C.** 14,955

**D.** 29,660

**Correct answer: A**

### Portal explanation

Explanation: The blanks are  a=-35 ,  b=-55 ,  c=-160 ,  d=-450 ,  e=-9,300 ,  f=-80 ,  g=-225 ,  h=-4,650 . Thus  S=-35-55-160-450-9,300-80-225-4,650=-14,955  and  -2S=29,910 .

## Question 28

**Integrated real-world case study**

Campus placement package prediction. An engineering college’s placement cell collects data on  n = 150  graduating students over three years. Four features are recorded for each student: CGPA on a  10 -point scale ( x\_1 ), number of internships completed ( x\_2 ), coding-contest score out of  100  ( x\_3 ), and communication-skills rating on a  1–5  scale from mock interviews ( x\_4 ). The target variable is the annual package offered ( y , in Lakhs).

The data is split into  100  training students,  25  validation students, and  25  test students. Three models are fitted on the training data:  
  
![Original question figure](assets/d5d9f11d40e24545a853a36f7b1d8a7b.png)  
  
Use the Adjusted  R^2  formula:  R^2\_adj = 1 - n-1/n-p-1(1-R^2) , where  n  is the number of observations in the relevant set and  p  is the number of predictors (excluding the intercept).  
  
Q. Compute the validation  R^2  for each of the three models. Let  j ∈{1, 2, 3}  be the model number of the model with the highest validation  R^2  (i.e.,  j=1  for M1,  j=2  for M2,  j=3  for M3). Let  v = ⌊100 ×R^2\_val, j ⌋ , where  ⌊·⌋  denotes the floor function (rounding down to the nearest integer). Enter the value of  10j + v .

**Correct answer: 90.0**

### Portal explanation

Explanation:  R^2\_val,M1 = 1 - 140/300 ≈0.5333 ,  R^2\_val,M2 = 1 - 90/300 = 0.70 ,  R^2\_val,M3 = 1 - 210/300 = 0.30 . Model M2 has the highest validation  R^2  ( j = 2 ,  v = ⌊70.0 ⌋= 70 ). Answer:  10(2) + 70 = 90 . Trap: M3 has the highest training  R^2  (0.98) but the worst validation  R^2  (0.30), a classic overfitting scenario.

## Question 29

**Integrated real-world case study**

Campus placement package prediction. An engineering college’s placement cell collects data on  n = 150  graduating students over three years. Four features are recorded for each student: CGPA on a  10 -point scale ( x\_1 ), number of internships completed ( x\_2 ), coding-contest score out of  100  ( x\_3 ), and communication-skills rating on a  1–5  scale from mock interviews ( x\_4 ). The target variable is the annual package offered ( y , in Lakhs).

The data is split into  100  training students,  25  validation students, and  25  test students. Three models are fitted on the training data:  
  
![Original question figure](assets/d5d9f11d40e24545a853a36f7b1d8a7b.png)  
  
Q. Use the Adjusted  R^2  formula:  R^2\_adj = 1 - n-1/n-p-1(1-R^2) , where  n  is the number of observations in the relevant set and  p  is the number of predictors (excluding the intercept).  
For the model selected in the previous question (the model with the highest validation  R^2 ), compute its Adjusted  R^2  on the training set and on the validation set. Let  t = ⌊1000 ×R^2\_adj,train ⌋  and  v = ⌊1000 ×R^2\_adj,val ⌋ , where  ⌊·⌋  denotes the floor function (rounding down to the nearest integer).  
  
Enter the value of  t - v .

**Correct answer: 203.0**

### Portal explanation

Explanation: M2 has the highest validation  R^2 = 1 - 90/300 = 0.70  with  p = 4 . Training:  R^2 = 1 - 180/1200 = 0.85 ,  R^2\_adj = 1 - 99/95(0.15) ≈0.84368 , so  t = ⌊843.68 ⌋= 843 . Validation:  R^2 = 1 - 90/300 = 0.70 ,  R^2\_adj = 1 - 24/20(0.30) = 0.6400 , so  v = ⌊640.0 ⌋= 640 . Thus,  t - v = 843 - 640 = 203 .

## Question 30

**Integrated real-world case study**

Campus placement package prediction. An engineering college’s placement cell collects data on  n = 150  graduating students over three years. Four features are recorded for each student: CGPA on a  10 -point scale ( x\_1 ), number of internships completed ( x\_2 ), coding-contest score out of  100  ( x\_3 ), and communication-skills rating on a  1–5  scale from mock interviews ( x\_4 ). The target variable is the annual package offered ( y , in Lakhs).

The data is split into  100  training students,  25  validation students, and  25  test students. Three models are fitted on the training data:  
  
![Original question figure](assets/d5d9f11d40e24545a853a36f7b1d8a7b.png)  
  
Use the Adjusted  R^2  formula:  R^2\_adj = 1 - n-1/n-p-1(1-R^2) , where  n  is the number of observations in the relevant set and  p  is the number of predictors (excluding the intercept).  
  
Q. A model is defined as overfitting if the generalization gap satisfies the strict inequality  R^2\_train - R^2\_val > 0.15 . Compute  R^2\_train  and  R^2\_val  for each of the three models (M1, M2, and M3). Let  k  be the total number of overfitting models. Among the models that overfit, let  g = ⌊100 ×max(R^2\_train - R^2\_val) ⌋ , where  ⌊·⌋  denotes the floor function (rounding down to the nearest integer). Enter the value of  10k + g .

**Correct answer: 78.0**

### Portal explanation

Explanation: M1:  R^2\_train = 0.60 ,  R^2\_val = 0.5333 , gap = 0.0667  ≤0.15 . M2:  R^2\_train = 0.85 ,  R^2\_val = 0.70 , gap = 0.15 (not strictly > 0.15). M3:  R^2\_train = 0.98 ,  R^2\_val = 0.30 , gap = 0.68 >  0.15  ✓. Only M3 overfits ( k = 1 ),  g = ⌊68.0 ⌋= 68 . Answer:  10(1) + 68 = 78 . Trap: M2’s gap is exactly 0.15, which does not satisfy the strict inequality, so it is not classified as overfitting.
