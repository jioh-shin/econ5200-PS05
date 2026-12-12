
*Model and date:*
ChatGPT (GPT-5.6), December 11, 2026

*Version 1 prompt:*
[Prep] Act as a data scientist who has deployed uplift models for retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true response to a discount is heterogeneous and uncorrelated with churn risk, and the discount was given at random to half the customers. Implement a two-model uplift estimator (a T-learner) -- separate models for treated and control, differenced -- and a single-model S-learner alternative -- one model with the discount as a feature, scored with it switched on and off -- then produce a Qini curve comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a churn model does not, and why fitting one on purely observational data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk targeting, and do the two estimators recover the true heterogeneity or just noise?

*Reply:*
## **1. T-learner vs. S-learner**

The key distinction is that a churn model predicts **who is likely to churn**, whereas an uplift model estimates **whose probability of churning will decrease because of the discount**.

Define true uplift as:

\\[ \tau(X)=P(Y=1\mid X,T=0)-P(Y=1\mid X,T=1) \\]

where \\(Y=1\\) indicates churn and \\(T=1\\) indicates receiving the discount. Positive uplift represents a beneficial treatment effect.

**T-learner**

Two independently fitted models

**S-learner**

One model scored under two treatment states

Both estimators target the same conditional treatment effect, but they differ in how they learn it.

## **2. Implement both uplift estimators**

The implementation below reuses your existing simulated data rather than generating new customers.

I do not have your completed simulation or fitted model objects, so I use the following placeholder variable names:

| Variable            | Meaning                                 |
| ------------------- | --------------------------------------- |
| `X_train`, `X_test` | Existing behavioral feature matrices    |
| `y_train`, `y_test` | Observed churn outcomes (0 or 1)        |
| `t_train`, `t_test` | Randomized discount assignment (0 or 1) |
| `true_uplift_test`  | Recorded true uplift for test customers |
| `best_model`        | Previously fitted churn model           |

All arrays must correspond to the same train/test split. The true uplift must not be included as a training feature.

### **T-learner**

I use random forests because they can capture nonlinear treatment-effect heterogeneity and interactions between customer characteristics.

```
import numpy as npimport matplotlib.pyplot as pltfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.metrics import mean_squared_errorfrom sklearn.impute import SimpleImputer# Reuse existing data# Assumes numerical or previously encoded featuresimputer = SimpleImputer(strategy="median")X_tr = imputer.fit_transform(X_train)X_te = imputer.transform(X_test)y_tr = np.asarray(y_train).ravel()y_te = np.asarray(y_test).ravel()t_tr = np.asarray(t_train).ravel()t_te = np.asarray(t_test).ravel()tau_true = np.asarray(true_uplift_test).ravel()def make_model():    return RandomForestClassifier(        n_estimators=300,        max_depth=6,        min_samples_leaf=50,        random_state=42,        n_jobs=-1    )# Separate treatment and control modelsmodel_control = make_model()model_treated = make_model()model_control.fit(    X_tr[t_tr == 0],    y_tr[t_tr == 0])model_treated.fit(    X_tr[t_tr == 1],    y_tr[t_tr == 1])# Predict both potential churn probabilitiesp0_t = model_control.predict_proba(X_te)[:, 1]p1_t = model_treated.predict_proba(X_te)[:, 1]uplift_t = p0_t - p1_t
```

The T-learner estimates:

\\[ \hat{\tau}\_T(X)=\hat p_0(X)-\hat p_1(X) \\]

Its main weakness is that each model receives only approximately half of the training observations. Estimation errors from the two models can accumulate when their predictions are differenced.

### **S-learner**

```
# Include discount assignment as a featureX_tr_s = np.column_stack([X_tr, t_tr])model_s = make_model()model_s.fit(X_tr_s, y_tr)# Score the same customers without a discountX_te_control = np.column_stack([    X_te, np.zeros(len(X_te))])# Score the same customers with a discountX_te_treated = np.column_stack([    X_te, np.ones(len(X_te))])p0_s = model_s.predict_proba(X_te_control)[:, 1]p1_s = model_s.predict_proba(X_te_treated)[:, 1]uplift_s = p0_s - p1_s# Existing churn-risk predictionsrisk_score = best_model.predict_proba(X_test)[:, 1]
```

The S-learner uses all training observations in one model. However, when treatment effects are weak relative to the predictors of churn, the model may largely ignore the discount variable, producing uplift predictions close to zero.

The forest hyperparameters above are conservative starting choices intended to limit overfitting. They have not been optimized for your dataset.

## **3. Qini curve**

A Qini curve evaluates whether customers ranked highly by a targeting model actually exhibit larger incremental treatment benefits.

For churn outcomes, the cumulative Qini gain can be calculated as:

\\[ Q(k)=C_0(k)\frac{N_1(k)}{N_0(k)}-C_1(k) \\]

where:

- \\(N_0(k)\\), \\(N_1(k)\\): control and treated customers among the top \\(k\\) ranked customers.
- \\(C_0(k)\\), \\(C_1(k)\\): observed churn counts in those groups.

The following compares both uplift estimators against churn-risk targeting, random targeting and an oracle ranking based on the recorded true uplift.

```
def qini_curve(y, treatment, score):    # Rank highest scores first    order = np.argsort(-score, kind="stable")    y_sorted = y[order]    t_sorted = treatment[order]    n_t = np.cumsum(t_sorted)    n_c = np.cumsum(1 - t_sorted)    churn_t = np.cumsum(y_sorted * t_sorted)    churn_c = np.cumsum(y_sorted * (1 - t_sorted))    # Avoid division by zero    ratio = np.divide(        n_t,        n_c,        out=np.zeros(len(n_t), dtype=float),        where=n_c > 0    )    gain = churn_c * ratio - churn_t    # Exclude prefixes without both treatment arms    valid = (n_t > 0) & (n_c > 0)    fraction = (np.arange(1, len(y) + 1) / len(y))    fraction = np.r_[0, fraction[valid]]    gain = np.r_[0, gain[valid]]    return fraction, gainscores = {    "T-learner": uplift_t,
```

### **How to interpret the curve**

Oracle

Effective uplift model

Risk targeting

Random targeting

Illustrative Qini curves only — not measured results from your data.

An effective uplift model should generally accumulate incremental retention faster than random or risk-based targeting. However, empirical Qini curves are noisy, and even the oracle curve need not dominate every other curve at every depth in a finite test sample.

## **4. Evaluate against recorded true uplift**

A Qini curve alone is insufficient to determine whether the estimators have recovered genuine treatment-effect heterogeneity.

Since your data are simulated, we can directly compare estimated uplift with the known truth.

### **Correlation, PEHE and constant-effect benchmark**

```
def safe_corr(a, b):    if np.std(a) < 1e-12 or np.std(b) < 1e-12:        return np.nan    return np.corrcoef(a, b)[0, 1]# Constant-effect benchmark estimated on training dataate_train = (    y_tr[t_tr == 0].mean()    - y_tr[t_tr == 1].mean())constant_pred = np.full(    len(tau_true), ate_train)baseline_pehe = np.sqrt(    mean_squared_error(tau_true, constant_pred))print("True mean uplift:", tau_true.mean())print("True uplift SD:", tau_true.std())print("Constant-effect PEHE:", baseline_pehe)uplift_metrics = {}for name, pred in {    "T-learner": uplift_t,    "S-learner": uplift_s}.items():    corr = safe_corr(pred, tau_true)    pehe = np.sqrt(        mean_squared_error(tau_true, pred)    )    uplift_metrics[name] = {        "correlation": corr,        "PEHE": pehe,        "mean_uplift": pred.mean(),        "uplift_sd": pred.std()    }    print(f"\n{name}")    print(f"Correlation with truth: {corr:.4f}")    print(f"PEHE: {pehe:.4f}")    print(f"Mean predicted uplift: {pred.mean():.4f}")    print(f"Predicted uplift SD: {pred.std():.4f}")print(    "\nRisk-truth correlation:",    safe_corr(risk_score, tau_true))
```

PEHE stands for precision in estimation of heterogeneous effects:

\\[ \operatorname{PEHE} = \sqrt{ \frac{1}{n} \sum\_{i=1}^{n} (\hat\tau_i-\tau_i)^2 } \\]

| Metric                              | Evidence of successful estimation                                 |
| ----------------------------------- | ----------------------------------------------------------------- |
| Correlation with true uplift        | Positive and meaningfully above zero                              |
| PEHE                                | Lower than the constant-effect benchmark                          |
| Mean predicted uplift               | Close to mean true uplift                                         |
| Predicted uplift standard deviation | Consistent with genuine heterogeneity rather than excessive noise |
| Qini coefficient                    | Higher than risk and random targeting                             |

A model can correctly estimate the average treatment effect while completely failing to identify which customers respond more strongly.

### **Compare targeting effectiveness at equal budgets**

This is the most direct way to answer how much better uplift targeting is than risk targeting on your simulated data.

```
def true_targeting_gain(score, truth, depth):    k = max(1, int(len(truth) * depth))    selected = np.argsort(        -score, kind="stable"    )[:k]    expected_saves = truth[selected].sum()    average_uplift = truth[selected].mean()    return expected_saves, average_uplifttargeting_results = {}for depth in [0.10, 0.20, 0.30, 0.50]:    print(f"\nTargeting top {depth:.0%}")    risk_gain, _ = true_targeting_gain(        risk_score, tau_true, depth    )    targeting_results[depth] = {}    for name, score in scores.items():        gain, avg = true_targeting_gain(            score, tau_true, depth        )        improvement = gain - risk_gain        pct = (            100 * improvement / risk_gain            if risk_gain > 0            else np.nan        )        targeting_results[depth][name] = {            "expected_saves": gain,            "average_uplift": avg,            "extra_saves_vs_risk": improvement,            "improvement_pct": pct        }        print(            f"{name}: "            f"saves={gain:.2f}, "            f"mean uplift={avg:.4f}, "            f"extra saves={improvement:.2f}, "            f"improvement={pct:.2f}%"        )    k = max(1, int(len(tau_true) * depth))    random_gain = k * tau_true.mean()    print(f"Random expected saves: {random_gain:.2f}")
```

Unlike the Qini calculation, this evaluation uses the recorded true treatment effects rather than noisy observed churn outcomes.

It therefore measures the expected incremental retention generated by each targeting policy under the simulated data-generating process.

If customer values and discount costs are identical across customers, comparing expected saves at equal targeting depths also compares the incremental economic benefit at equal discount budgets.

## **5. Mechanism check: Why uplift requires different data**

A conventional churn model requires customer characteristics and observed churn outcomes:

\\[ (X_i,Y_i) \\]

An uplift model additionally requires information about treatment assignment:

\\[ (X_i,T_i,Y_i) \\]

More importantly, it needs an identification strategy that makes treated and untreated customers meaningfully comparable.

The relevant causal estimand is:

\\[ \tau(X)=E[Y(0)-Y(1)\mid X] \\]

The fundamental problem is that we cannot observe both potential outcomes for the same customer.

Random treatment assignment addresses this problem by ensuring that treatment assignment is independent of potential outcomes in expectation:

\\[ T\perp (Y(0),Y(1))\mid X \\]

Together with overlap, consistency and no interference, this allows conditional treatment effects to be identified from treated-control differences.

### **Why observational data alone do not solve the problem**

Suppose a business historically gave discounts to customers who were already considered likely to churn.

A model trained on these historical observations might find that customers receiving discounts churn more frequently. However, this could reflect their higher underlying churn risk rather than an adverse effect of the discount.

This is confounding.

In general,

\\[ \begin{aligned} &E[Y\mid X,T=0]\\\ &\quad-E[Y\mid X,T=1] \end{aligned} \\]

does not necessarily equal

\\[ E[Y(0)-Y(1)\mid X]. \\]

Neither the T-learner nor the S-learner automatically removes this identification problem. Observational uplift estimation requires additional assumptions or a credible quasi-experimental design. Predictive flexibility cannot substitute for causal identification.

## **6. Did the estimators recover heterogeneity or noise?**

There are several possible outcomes.

| Empirical result                                                        | Interpretation                                                   |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Both learners have near-zero correlation with true uplift               | Neither provides convincing evidence of recovering heterogeneity |
| T-learner has high predicted dispersion but poor PEHE                   | Likely fitting noise across independent models                   |
| S-learner predicts almost constant uplift                               | Treatment heterogeneity may have been suppressed                 |
| Oracle strongly outperforms risk targeting, but learned uplift does not | Heterogeneity exists but the estimators fail to recover it       |
| Positive truth correlation, lower PEHE and higher true targeting gains  | Evidence of genuine heterogeneity recovery                       |

With a modest treatment effect and approximately 8,000 observations, learning heterogeneous effects may be substantially harder than predicting churn. Randomization solves identification under the stated assumptions, but it does not guarantee sufficient statistical precision.

The heterogeneity must also be predictable from the available customer features. If discount responsiveness is unrelated to both churn risk and every observed feature, neither estimator can reliably identify responsive customers.

**Final assessment:** Uplift targeting is conceptually better aligned with the retention decision than churn-risk targeting. However, that does not guarantee that an estimated uplift model will outperform a risk model in practice.

I cannot yet quantify the improvement on your actual data because your completed feature matrix, fitted churn model, treatment assignments and recorded true uplift are not available here. The code above will produce those comparisons without inventing numerical results. A deployment recommendation should depend on held-out Qini performance, accuracy against the recorded truth, and incremental retention at equal targeting budgets—not merely on the existence of heterogeneous treatment effects.

*Version 2 prompt:*
Please revise your previous implementation to match my actual notebook.

[Prep] I have simulated 8,000 subscription customers, with a discount randomly assigned to 50% of them.

[Request] Adapt the T-learner, S-learner, Qini curve, and evaluation against true uplift to my existing data and model objects.

[Iterate] My notebook uses the following variables:
- X_train, X_test: pandas DataFrames containing tenure, usage, complaints, monthly_fee, and segment.
- y_train, y_test: observed binary churn outcomes.
- cust_train["discount"], cust_test["discount"]\: randomized treatment assignment.
- cust_test["effect"]\: recorded true uplift, defined as the reduction in churn probability caused by the discount.
- chosen_model: fitted logistic regression pipeline.
- risk: held-out churn probability predictions from chosen_model.
- customer_prep(): an existing ColumnTransformer that performs median imputation and scaling for numerical features and one-hot encoding for segment.
- CUSTOMER_VALUE = 500
- DISCOUNT_COST = 20
- DEPTHS = [0.1, 0.2, 0.3, 0.5]

Your previous implementation assumed numerical or already encoded features. However, my segment variable is categorical and monthly_fee contains missing values. Please use scikit-learn pipelines to handle these features without preprocessing leakage. For the S-learner, make sure the discount variable is included in the model rather than dropped by the ColumnTransformer.

Use the existing training and test split. Do not regenerate the data or include true uplift as a training feature. Use np.trapezoid instead of np.trapz for Qini integration.

[Mechanism Check] Explain why random treatment assignment is necessary for identifying treatment effects in this setup and why a predictive model alone cannot identify them.

[Evaluate] Compare the T-learner and S-learner against churn-risk targeting, random targeting, and oracle targeting. Report Qini coefficients, correlation with true uplift, PEHE, a constant-effect benchmark, and expected saves and net revenue at each targeting depth. Explain how to determine whether the estimators recover real heterogeneity or noise.

Please provide executable code for Google Colab that reuses my existing variables. Do not invent numerical results.

*Reply:*
## **1. Revised implementation**

This implementation uses your existing training and test split, customer features, preprocessing function, treatment assignments, fitted churn model, and recorded true uplift.

The main changes from the previous implementation are:

- Both uplift estimators use scikit-learn pipelines with `customer_prep()`, preserving categorical encoding and missing-value imputation.
- The S-learner explicitly passes the `discount` feature through preprocessing.
- Preprocessing is fitted exclusively on training observations.
- Qini integration uses `np.trapezoid`.
- Evaluation includes correlation, PEHE, a constant-effect benchmark, expected saves, and net revenue at your existing targeting depths.

The recorded `effect` variable is used only for evaluation and oracle targeting, never for model training.

## **2. T-learner and S-learner**

Run the following cell after your existing churn model has been fitted.

I retain the random forest specification from the previous implementation because it can capture nonlinear treatment interactions. Your fitted logistic regression pipeline remains the churn-risk benchmark.

```
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.pipeline import Pipeline# Reuse existing treatment assignments and outcomest_train = cust_train["discount"].to_numpy(dtype=int)t_test = cust_test["discount"].to_numpy(dtype=int)y_tr = np.asarray(y_train).ravel()y_te = np.asarray(y_test).ravel()# Recorded truth: evaluation onlytau_true = cust_test["effect"].to_numpy(dtype=float)# Existing held-out churn-risk predictionsrisk_score = np.asarray(risk).ravel()# Check dimensions and treatment codingassert len(X_train) == len(y_tr) == len(t_train)assert len(X_test) == len(y_te) == len(t_test)assert len(X_test) == len(tau_true) == len(risk_score)assert set(np.unique(t_train)) == {0, 1}assert set(np.unique(t_test)) == {0, 1}assert "discount" not in X_train.columnsassert "effect" not in X_train.columnsassert "discount" not in X_test.columnsassert "effect" not in X_test.columns# Common estimator specificationdef make_forest():    return RandomForestClassifier(        n_estimators=300,        max_depth=6,        min_samples_leaf=50,        random_state=42,        n_jobs=-1    )
```

### **T-learner**

Fit separate pipelines for the treated and control groups. Each pipeline receives its own independently fitted preprocessing transformer.

```
# Control model: no discountt_control = Pipeline([    ("prep", customer_prep()),    ("model", make_forest())])# Treatment model: discount receivedt_treated = Pipeline([    ("prep", customer_prep()),    ("model", make_forest())])control_mask = t_train == 0treated_mask = t_train == 1# Fit preprocessing and models only on training datat_control.fit(    X_train.iloc[control_mask],    y_tr[control_mask])t_treated.fit(    X_train.iloc[treated_mask],    y_tr[treated_mask])# Predict both potential churn probabilitiesp0_t = t_control.predict_proba(X_test)[:, 1]p1_t = t_treated.predict_proba(X_test)[:, 1]# Positive uplift means reduced churnuplift_t = p0_t - p1_tprint("T-learner fitted.")print("Mean predicted uplift:", uplift_t.mean())
```

The T-learner estimates:

\\[ \hat{\tau}\_T(X)=\hat p_0(X)-\hat p_1(X) \\]

Its principal limitation is that each model uses only half of the available training observations. Differencing two independently estimated probabilities can amplify estimation noise.

### **S-learner**

The important correction is that simply adding `discount` to the DataFrame is insufficient. If your existing `ColumnTransformer` drops unspecified columns, the treatment variable would never reach the estimator.

The following code explicitly adds a treatment transformer to your existing preprocessing specification.

```
# Add randomized discount to training featuresX_train_s = X_train.copy()X_train_s["discount"] = t_train# Reuse existing preprocessing specifications_prep = customer_prep()# Explicitly preserve the treatment variables_prep.set_params(    transformers=list(s_prep.transformers) + [        ("treatment", "passthrough", ["discount"])    ])# Single model using features and treatments_model = Pipeline([    ("prep", s_prep),    ("model", make_forest())])s_model.fit(X_train_s, y_tr)# Counterfactual test data: no discountX_test_control = X_test.copy()X_test_control["discount"] = 0# Counterfactual test data: discount receivedX_test_treated = X_test.copy()X_test_treated["discount"] = 1p0_s = s_model.predict_proba(    X_test_control)[:, 1]p1_s = s_model.predict_proba(    X_test_treated)[:, 1]uplift_s = p0_s - p1_s# Verify that discount survived preprocessingfeature_names = (    s_model.named_steps["prep"]    .get_feature_names_out())assert any(    "discount" in name for name in feature_names), "Discount was dropped during preprocessing."print("S-learner fitted.")print("Mean predicted uplift:", uplift_s.mean())print("Treatment feature successfully included.")
```

This approach ensures that `tenure`, `usage`, `complaints`, and `monthly_fee` undergo the existing numerical preprocessing, `segment` undergoes categorical encoding, and `discount` reaches the random forest as a binary treatment indicator.

The S-learner estimates:

\\[ \hat{\tau}\_S(X)=\hat p(X,0)-\hat p(X,1) \\]

Unlike the T-learner, it uses the entire training sample. However, the forest may prioritize strong churn predictors over the weaker treatment signal, potentially suppressing genuine treatment heterogeneity.

## **3. Qini curve: uplift vs. churn-risk targeting**

The Qini curve compares the cumulative incremental retention achieved by ranking customers according to different targeting strategies.

We compare five strategies:

| Strategy   | Ranking criterion                   |
| ---------- | ----------------------------------- |
| T-learner  | Estimated uplift from two models    |
| S-learner  | Estimated uplift from one model     |
| Churn risk | Existing `risk` predictions         |
| Random     | No information about responsiveness |
| Oracle     | Recorded true `effect`              |

The oracle provides a benchmark for the best achievable expected targeting performance under your simulated data-generating process. It is not a deployable model.

```
# Reproducible random tie-breakingrng = np.random.default_rng(42)tie_breaker = rng.random(len(X_test))def rank_customers(score):    return np.lexsort((        tie_breaker,        -np.asarray(score)    ))def qini_curve(y, treatment, score):    order = rank_customers(score)    y_sorted = y[order]    t_sorted = treatment[order]    n_t = np.cumsum(t_sorted)    n_c = np.cumsum(1 - t_sorted)    churn_t = np.cumsum(y_sorted * t_sorted)    churn_c = np.cumsum(y_sorted * (1 - t_sorted))    # Only evaluate prefixes containing both groups    valid = (n_t > 0) & (n_c > 0)    gain = (        churn_c[valid]        * n_t[valid]        / n_c[valid]        - churn_t[valid]    )    fraction = (        np.arange(1, len(y) + 1) / len(y)    )
```

The Qini coefficient measures the area between the targeting curve and the random-targeting baseline:

\\[ Q=\int_0^1[G(f)-G\_{\text{random}}(f)]\\,df \\]

A positive coefficient indicates better performance than the expected random-targeting baseline. A negative coefficient indicates worse performance.

This implementation uses the conventional treated-group-scaled Qini gain, rather than a normalized Qini coefficient. All strategies are evaluated on the same held-out sample, making their coefficients directly comparable.

An empirical oracle Qini curve can still fluctuate because it is evaluated using noisy realized churn outcomes, even though its ranking uses the true treatment effects.

## **4. Evaluate against recorded true uplift**

Since the simulation records the true reduction in churn probability, we can evaluate whether estimated uplift captures actual heterogeneity rather than relying exclusively on the empirical Qini curve.

### **Correlation and PEHE**

The constant-effect benchmark assigns every customer the same average treatment effect estimated from the randomized training sample.

```
def safe_corr(a, b):    a = np.asarray(a)    b = np.asarray(b)    if np.std(a) < 1e-12 or np.std(b) < 1e-12:        return np.nan    return np.corrcoef(a, b)[0, 1]def pehe(truth, prediction):    return np.sqrt(        np.mean((truth - prediction) ** 2)    )# Training-sample average treatment effectate_train = (    y_tr[t_train == 0].mean()    - y_tr[t_train == 1].mean())constant_uplift = np.full(    len(tau_true),    ate_train)predictions = {    "T-learner": uplift_t,    "S-learner": uplift_s,    "Constant effect": constant_uplift,    "Oracle": tau_true}evaluation_rows = []for name, pred in predictions.items():    evaluation_rows.append({        "Estimator": name,        "Correlation with truth": safe_corr(            pred, tau_true        ),        "PEHE": pehe(tau_true, pred),        "Mean predicted uplift": np.mean(pred),        "Predicted uplift SD": np.std(pred),        "Mean bias": np.mean(pred - tau_true)    })uplift_evaluation = pd.DataFrame(    evaluation_rows)print("True mean uplift:", tau_true.mean())print("True uplift SD:", tau_true.std())print("Training-sample ATE:", ate_train)print(    "Churn-risk correlation with true uplift:",    safe_corr(risk_score, tau_true))display(uplift_evaluation.round(4))
```

The root PEHE metric measures the error in estimated heterogeneous treatment effects:

\\[ \operatorname{PEHE}\_{\text{root}}= \sqrt{ \frac{1}{n} \sum\_{i=1}^{n} (\hat{\tau}\_i-\tau_i)^2 } \\]

Lower values indicate more accurate treatment-effect estimation.

The constant-effect benchmark has undefined correlation because its predictions have zero variance. The code correctly reports this as `NaN`, rather than artificially assigning a correlation of zero.

Churn risk is evaluated through its correlation with true uplift and its targeting performance. PEHE is not appropriate for churn-risk predictions because churn probabilities are not treatment-effect estimates.

### **Visual comparison against truth**

```
fig, axes = plt.subplots(    1, 2, figsize=(12, 5))lower = min(    tau_true.min(),    uplift_t.min(),    uplift_s.min())upper = max(    tau_true.max(),    uplift_t.max(),    uplift_s.max())for ax, name, pred in [    (axes[0], "T-learner", uplift_t),    (axes[1], "S-learner", uplift_s)]:    ax.scatter(        tau_true,        pred,        alpha=0.2,        s=10    )    ax.plot(        [lower, upper],        [lower, upper],        linestyle="--",        color="gray"    )    ax.set_xlabel("True uplift")
```

The diagonal line represents perfect treatment-effect estimation. Dispersion around it indicates estimation error.

If the true effects are segment-specific, the points may form vertical bands. This is expected and is not itself evidence of model failure.

## **5. Expected saves and net revenue at each targeting depth**

Your existing economic assumptions are:

Value per retained customer

# **$500**

Discount cost per targeted customer

# **$20**

Expected saves are calculated using the recorded true treatment effects of the selected customers:

\\[ \text{Expected saves}(k) =\sum\_{i\in S_k}\tau_i \\]

Expected net revenue is:

\\[ \begin{aligned} \text{Net revenue}(k) &=500\sum\_{i\in S_k}\tau_i-20k \end{aligned} \\]

This assumes the discount cost is incurred for every targeted customer and that each incrementally retained customer generates the same customer value.

The break-even treatment effect is therefore:

\\[ \tau\_{\text{break-even}} =\frac{20}{500}=0.04 \\]

The targeted group needs an average true uplift exceeding 4 percentage points to generate positive expected net revenue.

```
targeting_rows = []for depth in DEPTHS:    k = max(        1, int(len(tau_true) * depth)    )    # Risk-targeting benchmark    risk_selected = rank_customers(        risk_score    )[:k]    risk_saves = tau_true[risk_selected].sum()    risk_net = (        CUSTOMER_VALUE * risk_saves        - DISCOUNT_COST * k    )    for name, score in scores.items():        selected = rank_customers(score)[:k]        expected_saves = tau_true[selected].sum()        avg_uplift = tau_true[selected].mean()        discount_spend = DISCOUNT_COST * k        retained_revenue = (            CUSTOMER_VALUE * expected_saves        )        net_revenue = (            retained_revenue - discount_spend
```

Expected random-targeting performance is calculated analytically rather than using one arbitrary random draw. This prevents the random benchmark from depending on a particularly lucky or unlucky selection.

### **Summarize expected saves and net revenue**

```
saves_summary = targeting_table.pivot(    index="Depth",    columns="Strategy",    values="Expected saves")revenue_summary = targeting_table.pivot(    index="Depth",    columns="Strategy",    values="Net revenue")improvement_summary = targeting_table.pivot(    index="Depth",    columns="Strategy",    values="Extra net revenue vs. risk")print("EXPECTED SAVES")display(saves_summary.round(2))print("EXPECTED NET REVENUE ($)")display(revenue_summary.round(2))print("ADDITIONAL NET REVENUE VS. RISK ($)")display(improvement_summary.round(2))
```

### **Plot expected net revenue**

```
plt.figure(figsize=(10, 6))for name in [    "T-learner",    "S-learner",    "Churn risk",    "Random",    "Oracle"]:    subset = targeting_table[        targeting_table["Strategy"] == name    ].sort_values("Depth")    plt.plot(        subset["Depth"] * 100,        subset["Net revenue"],        marker="o",        label=name    )plt.axhline(    0,    linestyle="--",    color="gray")plt.xlabel("Customers targeted (%)")plt.ylabel("Expected net revenue ($)")plt.title("Economic Value of Retention Targeting")plt.xticks(np.asarray(DEPTHS) * 100)plt.legend()plt.grid(alpha=0.2)plt.tight_layout()plt.show()
```

The economic objective matters because a targeting policy can prevent additional churn while still losing money if its discount costs exceed the incremental retention value.

### **Targeting economics sensitivity**

Illustrative calculator, independent of your fitted models.

Customer value ($)

Discount cost ($)

Average treatment effect

**4.0 percentage points**

Break-even uplift

# **4.0%**

Net revenue per targeted customer

# **$0.00**

## **6. Check whether the models recover genuine heterogeneity**

A useful additional diagnostic is to compare predicted and true uplift across your existing customer segments.

```
segment_evaluation = pd.DataFrame({    "segment": X_test["segment"].to_numpy(),    "True uplift": tau_true,    "T-learner": uplift_t,    "S-learner": uplift_s,    "Churn risk": risk_score})segment_summary = segment_evaluation.groupby(    "segment",    observed=True).agg(    n=("True uplift", "size"),    true_uplift=("True uplift", "mean"),    t_uplift=("T-learner", "mean"),    s_uplift=("S-learner", "mean"),    churn_risk=("Churn risk", "mean"))display(segment_summary.round(4))
```

This is particularly relevant when the simulated treatment heterogeneity is determined by customer segment. A model might recover average differences between segments while producing excessive noise at the individual customer level.

### **Generate headline evaluation results**

```
baseline_error = pehe(    tau_true,    constant_uplift)for name, pred in [    ("T-learner", uplift_t),    ("S-learner", uplift_s)]:    corr = safe_corr(pred, tau_true)    error = pehe(tau_true, pred)    print(f"\n{name}")    print("-" * 45)    print(        f"Correlation with truth: {corr:.4f}"    )    print(        f"PEHE: {error:.4f}"    )    print(        f"Constant-effect PEHE: "        f"{baseline_error:.4f}"    )    print(        f"Lower PEHE than constant benchmark: "        f"{error < baseline_error}"    )    print(        f"Qini coefficient: "
```

Use the following criteria to interpret the output.

| Diagnostic                  | Genuine heterogeneity           | Noise or failed recovery                |
| --------------------------- | ------------------------------- | --------------------------------------- |
| Correlation with truth      | Meaningfully positive           | Near zero or negative                   |
| PEHE                        | Below constant-effect benchmark | Above constant-effect benchmark         |
| Segment-level predictions   | Recover true segment ordering   | Incorrect or indistinguishable ordering |
| Predicted uplift dispersion | Supported by true effects       | Excessive or nearly constant            |
| Qini coefficient            | Above risk and random targeting | Below either benchmark                  |
| Expected saves              | Higher than risk at equal depth | Similar or lower                        |
| Net revenue                 | Higher than risk at equal depth | Similar or lower                        |

These criteria should be interpreted jointly. For example, a model may recover the correct ranking of segments while estimating the magnitude of treatment effects poorly. Conversely, estimating the average treatment effect accurately does not establish that the model can identify responsive customers.

The diagnostics above are point estimates, not formal statistical significance tests.

## **7. Mechanism check: causal identification**

A churn model requires observed customer characteristics and churn outcomes:

\\[ (X_i,Y_i) \\]

An uplift model additionally requires observed treatment assignment:

\\[ (X_i,T_i,Y_i) \\]

However, recording treatment assignment is not sufficient by itself. The assignment mechanism must support causal identification.

The causal quantity required for retention targeting is the conditional average treatment effect:

\\[ \tau(X)=E[Y(0)-Y(1)\mid X] \\]

where \\(Y(0)\\) is churn without the discount and \\(Y(1)\\) is churn with the discount.

Only one potential outcome is observed for each customer.

### **Why randomization matters**

Randomly assigning discounts to half of the customers makes treatment assignment independent of underlying potential outcomes:

\\[ T\perp (Y(0),Y(1),X) \\]

Assuming consistency, overlap and no interference between customers, this identifies the conditional treatment effect through the difference in observed outcomes:

\\[ \begin{aligned} \tau(X) &=E[Y\mid X,T=0]\\\ &\quad-E[Y\mid X,T=1] \end{aligned} \\]

Randomization removes systematic treatment-selection bias in expectation. It does not eliminate finite-sample imbalance or estimation noise.

### **Why observational prediction is insufficient**

Consider historical data in which discounts are preferentially offered to customers with high churn risk.

Observational assignment: underlying churn risk can influence both treatment assignment and observed churn, creating confounding.

Discount recipients may exhibit higher observed churn even if the discount is beneficial, because they were more likely to churn in the first place.

Neither the T-learner nor the S-learner automatically resolves this problem. Both estimate conditional outcome differences, which have a causal interpretation only under an appropriate identification strategy.

Randomization is sufficient for addressing treatment-selection confounding in this setup, but it is not the only possible identification strategy. Observational studies can identify treatment effects under additional assumptions, such as conditional exchangeability given all relevant confounders, or through credible quasi-experimental designs.

Without such assumptions or designs, predictive accuracy cannot establish causal treatment effects.

## **8. Final evaluation**

The most informative comparison is between three quantities:

- **Oracle versus churn risk:** establishes how much improvement is theoretically available from targeting true responsiveness rather than churn risk.
- **Estimated uplift versus churn risk:** establishes whether the fitted models actually capture that available improvement.
- **Estimated uplift versus constant effect:** establishes whether modeling heterogeneity improves treatment-effect estimation over a simpler benchmark.

If the oracle substantially outperforms churn risk but both learned uplift estimators have weak truth correlations, high PEHE, and limited targeting gains, the appropriate conclusion is that meaningful treatment heterogeneity exists but the fitted models have not reliably recovered it.

With a modest treatment effect and 8,000 observations, this is a plausible outcome. Randomization identifies the causal quantity but does not guarantee that the available sample contains sufficient signal to estimate heterogeneous treatment effects accurately.

**Implementation limitations:** I have adapted the code to your supplied variable names and preprocessing specification, but have not executed it on your completed notebook. Consequently, no empirical Qini coefficients, correlations, PEHE values, expected saves, or revenue improvements are claimed. The random forest hyperparameters are fixed starting specifications, the arrays are assumed to retain your original row alignment, and the revenue calculation assumes a cost of $20 for every targeted customer. All empirical conclusions should be based on the generated held-out results.

## Changes made to the AI-generated code
- Reused the existing make_customer_pipe() function.
- Added assertions to check train and test index alignment.
- Completed the missing parts of the Qini, PEHE, correlation, and targeting calculations.
- Used round() for consistency with the previous targeting calculations.
- Removed redundant plots and outputs.
