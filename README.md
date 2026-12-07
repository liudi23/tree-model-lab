# Tree Model Lab

**An interactive, single-file visual laboratory for tree-based machine learning** — decision trees, random forests and gradient boosting, fitted live in your browser on data with a *known* true function, so that bias and variance are not formulas but pictures.

**▶ Live demo:** https://liudi23.github.io/tree-model-lab/ *(or just open `index.html` — no server, no installation, no internet needed)*

![Tree Model Lab screenshot](docs/screenshot.png)

## Why another tree visualiser?

Excellent interactive demos exist (see [prior art](#prior-art)) — but none of them can show you **bias and variance**, because those are defined against the true function, which no real dataset reveals. This lab therefore generates house-price-style data (price vs living area, three quality bands, heteroscedastic noise, and a premium-home interaction step that only depth ≥ 2 trees can discover) from a known f(area, quality). That one design choice is what makes the bias–variance panel possible: refit the model on R fresh samples from the same world, and *watch* the decomposition.

Everything is one HTML file of vanilla JavaScript: the data generator, an exact greedy CART implementation (SSE splitting, `min_samples_leaf`, `max_depth`, per-split feature subsampling), bootstrap-averaged forests, and a residual-fitting boosting loop with shrinkage.

## What each panel teaches

| Panel | Concept made visible |
|---|---|
| **Prediction vs truth** | Piecewise-constant tree predictions per quality band against the dashed truth; train/test RMSE with the gap as an overfit indicator. |
| **Tree anatomy** | The actual fitted tree: internal nodes (split rule + sample count), leaves (constant prediction + n), depth ruler — and the model written as f(x) = Σ cₘ·1{x∈Rₘ}. In boosting mode, leaves hold signed *corrections*, not prices. |
| **Inside boosting** | The pseudo-target mechanism as a four-step story: ① each round's targets *generated* as the orange gaps y − F between data and the current ensemble (for squared loss, exactly the negative gradients); ② the gaps re-plotted as the round's training set; ③ the tree fitted to them, with its ν-shrunken contribution; ④ the train/test RMSE ledger with the early-stopping minimum marked. |
| **Price assembly** | Read a prediction the only way a boosted model allows: F₀ + ν·Σ leafₘ(x), tabulated round by round and drawn as a converging staircase. *Forest leaves are answers; boosting leaves are amendments.* |
| **Bias–variance lab** | R simulated retrainings (slider): spaghetti spread = variance, mean-curve offset from truth = bias, plus the additive bar decomposition bias² + variance + noise = test MSE — shown both for one retraining and for the averaged predictor f̄_R (same bias and noise, variance ÷ R: idealised bagging over independent worlds). |

## The controls, by the role they play

- **max_depth** — capacity per tree; also the *interaction order* (depth 1 = additive stumps).
- **min_samples_leaf** — the denoiser: a leaf's mean needs points to be stable.
- **n_estimators** — in a forest, the averaging budget (free: error plateaus); in boosting, accumulated capacity (a brake is needed: the test curve U-turns).
- **max_features** — features eligible per split: the forest's decorrelation dial.
- **learning_rate (ν)** — boosting shrinkage: each tree's step size; the throttle on how fast the residual landscape changes.
- **n_train / noise** — sample size (divides variance) and the irreducible error floor.

## Suggested experiments

1. **Tree, depth 1→8:** leaves multiply, steps shrink; in the lab, the spaghetti widens while its mean locks onto the truth — capacity trades bias for variance.
2. **Forest:** raise `n_estimators` — error falls then *plateaus* (more trees is free); drop `max_features` to 1 — trees decorrelate and the variance floor drops.
3. **Boosting, depth 1–2:** step the round slider and watch each tree eat the remaining residual; set ν = 1 and watch the test curve U-turn early, then ν = 0.05 for the smooth path with a late minimum.
4. **Bias–variance lab:** sweep R on a deep single tree — the averaged-predictor variance bar collapses like 1/R while bias² stands still: *bias is the error that survives averaging; variance is the error averaging kills.*

## Using real data

Replace `genData()` in `index.html` with a loader for your CSV — the fitting code is dataset-agnostic. The bias–variance lab will then only show variance (the spaghetti), not bias: with real data the truth is unknown, which is the point this lab was built to get around.

## Prior art

- A. Rogozhnikov — [Gradient boosting explained (interactive)](https://liudi23.github.io/tree-model-lab/06/24/gradient_boosting_explained.html) and the [GBM playground](https://arogozhnikov.github.io/2016/07/05/gradient_boosting_playground.html)
- [R2D3 — A visual introduction to machine learning](http://www.r2d3.us/)
- [dtreeviz](https://github.com/parrt/dtreeviz) — publication-quality plots of fitted sklearn/XGBoost trees
- [A decision-tree playground](https://liudi23.github.io/tree-model-lab/decisiontree.html)

## About

Built by **Di Liu** as a self-study instrument while preparing for data-science interviews — the choice of *what to visualise* (simulated retrainings against a known truth; pseudo-targets as gaps; parameter roles as budget vs brakes) was the studying. Implemented with AI pair-assistance. MIT licensed — use it, fork it, teach with it.
