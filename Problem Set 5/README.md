
# Problem Set 5: The Model They Want to Act On

## Objective
I examined whether churn prediction models can support retention discount decisions and whether uplift-based targeting improves expected net revenue compared to risk-based targeting.

## Methodology
- Simulated 8,000 subscription customers, incorporating heterogeneous treatment effects and randomized discount assignment.
- Constructed preprocessing pipelines and examined the impact of data leakage on model performance.
- Compared logistic regression and random forest using average precision and bootstrap confidence intervals.
- Evaluated predictive performance, calibration, top-decile lift, and the economic value of retention targeting.
- Implemented T-learner and S-learner uplift models and evaluated their performance using Qini curves, correlation with true uplift, and PEHE.
- Developed a reusable Python module and conducted preprocessing leakage checks.

## Key Findings
- Outcome-based feature selection leakage inflated average precision by 0.0356.
- Logistic regression outperformed random forest, with average precision scores of 0.4993 and 0.4820, respectively.
- The selected churn model achieved a ROC AUC of 0.7625 and a top-decile lift of 2.74.
- Risk-based targeting generated a predicted net revenue of 13,700 dollars but a true expected loss of 1,318.98 dollars at the 10% targeting depth.
- At the same targeting depth, the T-learner and S-learner generated expected net revenues of 12,863.67 and 12,660.93 dollars, respectively.
- The S-learner achieved a correlation of 0.826 with true uplift and a PEHE of 0.037, outperforming the constant-effect benchmark.

I found that strong predictive performance does not necessarily translate into effective retention decisions. Although both uplift models improved targeting outcomes in the simulation, their causal interpretation depends on a credible identification strategy, and their practical effectiveness should be validated through a randomized experiment.
