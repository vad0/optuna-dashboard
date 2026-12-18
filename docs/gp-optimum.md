# The GP optimum: choosing a study's final parameters when the objective is noisy

This fork of [optuna-dashboard](https://github.com/optuna/optuna-dashboard) adds a model of the whole study to the
slice plot, and a function, `gp_optimum(study, quantile)`, that returns the model's optimum as
`study.best_trial` returns the best trial.

## The problem

With a noisy objective, the best trial is partly the luckiest one. Its value includes its noise, and the more
trials a study has, the luckier the winner is: among equally good trials the best value is 2.0 noise standard
deviations too good on average at 25 trials, 2.5 at 100 and 3.2 at 1,000. This is the optimizer's curse [4].
Re-running the best trial corrects the reported number, not the choice of parameters.

A model fitted to all the trials averages the noise out. Its optimum uses every trial, not one.

## What the fork adds

- **A Gaussian-process band on the slice plot** (single-objective studies). It shows the expected objective along
  each parameter with the other parameters held at the model's optimum, a 25–75% and a 10–90% band, and a star at
  the optimum. The table under the plot gives the model's estimate at its optimum and at the best trial.
- **"GP optimum of": the optimum of a quantile.** The median gives the optimum of the expected objective. A
  cautious quantile (10% when maximizing, 90% when minimizing) charges a point for the width of its band, which
  keeps the choice near the trials.
- **A fit per branch.** When the objective asks for a parameter only on some paths (a method, and settings that
  only that method has), each set of sampled parameters gets a fit of its own, and the plot shows every branch's
  optimum.
- **Condition parameters.** Restrict the plots to trials inside chosen ranges; the model's optimum is then the best
  point inside them.
- **The same optimum in Python:** `gp_optimum` and `gp_optima`.

The model is scikit-learn's Gaussian process with a Matérn kernel, a length scale per parameter, and a noise term.
The kernel's smoothness (0.5, 1.5 or 2.5) is chosen by marginal likelihood. It works on any study, whichever
sampler made it.

![The slice plot with the GP band](gp-optimum/slice.png)

*A made-up study: 60 TPE trials of a known function with Gaussian noise of standard deviation 0.02 on every
trial. The true optimum scores 0.900.*

| | Value it reports | True score of its parameters |
|---|---|---|
| Best trial | 0.942 | 0.889 |
| GP optimum of the 10% quantile | 0.905 ± 0.007 | 0.893 |

The best trial reports a value that no parameters can reach. The model reports 0.905, close to the truth, and
estimates the noise at 0.0204. That is one made-up case and not a proof; the next section says what to expect in
general.

![A study with two branches](gp-optimum/branches.png)

*A study with two methods, each with a setting of its own: a fit and an optimum per branch. The filled star is the
overall optimum.*

## In Python

```python
import optuna
from optuna_dashboard import gp_optimum

study = optuna.load_study(study_name="<study>", storage="<storage URL>")
optimum = gp_optimum(study, 0.1)   # 0.1: cautious for a maximized objective; 0.9 for a minimized one
optimum.params                     # the parameters, as in study.best_params
optimum.mean, optimum.sd           # the expected objective there, and how sure the model is
optimum.value                      # the chosen quantile of the expected objective there

study.enqueue_trial(optimum.params)  # the model's optimum should be run before it is relied on
```

Without a quantile, `gp_optimum` takes the median. `gp_optima(study, quantile)` gives the optimum of every branch,
the best first. Each call fits the model anew.

## What more trials buy

Notation: $n$ completed trials, $d$ parameters, noise of standard deviation $\sigma$ at fixed parameters, and an
expected objective with $\beta \ge 2$ derivatives and one optimum inside the search space. *Regret* is how much
worse the expected objective is at the chosen point than at the true optimum.

| Rule | Regret shrinks like | Notes |
|---|---|---|
| Best trial, Gaussian noise | $\dfrac{d}{2}\cdot\dfrac{\sigma}{\sqrt{2\ln n}}$ | Logarithmic, and worse with more parameters |
| Best trial, heavy-tailed noise | does not shrink | The trial with the wildest noise value wins |
| Model's optimum, trials placed blindly | $n^{-2(\beta-1)/(2\beta+d)}$ | The best any rule can do on such trials [1] |
| Model's optimum, trials placed adaptively | at best $n^{-(\beta-1)/\beta}$ | The best any sequential rule can do [1, 2]; not proven for TPE |

Where the first row comes from: the lowest of $n$ Gaussian noise values is about $\sigma\sqrt{2\ln n}$ below the
mean, and around that level a noise value becomes $e$ times rarer with every further step of
$b = \sigma/\sqrt{2\ln n}$. So the winner is a draw from the trials reweighted by

$$\exp\left(-\frac{f(x)-f(x_0)}{b}\right),$$

where $f$ is the expected objective and $x_0$ its optimum. Near the optimum $f$ is a bowl with curvature $H$, so the
winner is normal around $x_0$ with covariance $b H^{-1}$, and its regret averages $\frac{d}{2} b$.

With $d = 6$ and $\beta = 3$:

| Rule | Regret shrinks like | Trials needed to halve the regret |
|---|---|---|
| Best trial | $1/\sqrt{\ln n}$ | $n^4$: from 25 to about 390,000 |
| Model's optimum, blind placement | $n^{-1/3}$ | 8 times more |
| Model's optimum, adaptive placement at its best | $n^{-2/3}$ | 2.8 times more |

A simulation of the best trial. The objective is a bowl in 6 parameters, $\lVert x\rVert^2/2$ on $[-1,1]^6$, so a
trial placed at random has regret 1.0 on average. Trials are placed at random, with noise of scale 0.3: Gaussian,
or Student's t with 2 degrees of freedom. Each number averages 1,000 studies.

![Regret of the best trial against the number of trials](gp-optimum/more-runs.png)

| Trials | Regret, Gaussian noise | The formula above | Regret, Student's t noise |
|---|---|---|---|
| 100 | 0.427 | 0.297 | 0.846 |
| 1,000 | 0.333 | 0.242 | 0.947 |
| 10,000 | 0.271 | 0.210 | 0.981 |
| 100,000 | 0.238 | 0.188 | 1.011 |

- A thousand times more trials cut the best trial's regret 1.8 times.
- The formula is a limit that is approached slowly: the regret is 44% above it at 100 trials and 27% above it at
  100,000.
- With heavy tails the luckiest noise value among the trials grows like $\sqrt{n}$ and soon dwarfs every difference
  between trials. At 100,000 trials the winner is simply the trial with the wildest noise in 99% of the studies,
  so its regret is that of a trial at random (the last value is 1.0 within the simulation's error of 0.01).

### How sure each statement is

- **Proven in the cited papers:** the two rates of the model's optimum as the best that any rule can reach, with
  blind and with adaptive placement [1, 2]; that a Gaussian process's rate depends on how well its kernel's
  smoothness matches the objective's [3].
- **Derived here and checked by the simulation:** the best trial's behaviour.
- **Argued, not proven:** that this fit, with hyperparameters fitted by marginal likelihood, reaches those rates;
  that a fixed quantile does not change the rate; anything about TPE's rate.
- **Not done:** a comparison of the rules at small scale, 25 to 200 trials. There the ranking is a guide and not a
  measurement.

## Limits

- The model's optimum is a prediction. It can lie where no trial ran, so run it before relying on it. A cautious
  quantile makes that less likely and does not rule it out.
- A branch needs 10 completed trials for a fit.
- Trials that break the study's constraints are part of the fit.
- Single-objective studies only.

## Related work

- scikit-optimize's [`expected_minimum`](https://scikit-optimize.readthedocs.io/en/latest/modules/generated/skopt.expected_minimum.html)
  returns the minimum of its surrogate model, for its own result object and without a quantile.
- Optuna discussed documenting "the best expected parameters" through `GPSampler` in
  [optuna/optuna#5339](https://github.com/optuna/optuna/pull/5339), where a reviewer asked for a way that does
  not go through a sampler. `gp_optimum` is such a way.

## Run it

The built frontend is committed, so only Python is needed:

```
git clone -b gp-optimum https://github.com/vad0/optuna-dashboard.git
cd optuna-dashboard
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/optuna-dashboard sqlite:///study.db
```

On a study's Analytics page, turn on "GP confidence band" in the Slice card.

## References

1. E. Belitser, S. Ghosal, H. van Zanten (2012). Optimal two-stage procedures for estimating location and size of
   the maximum of a multivariate regression function. Annals of Statistics 40(6). https://arxiv.org/abs/1302.4561
2. A. Akhavan, M. Pontil, A. B. Tsybakov (2020). Exploiting higher order smoothness in derivative-free
   optimization and continuous bandits. NeurIPS 2020. https://arxiv.org/abs/2006.07862
3. A. van der Vaart, H. van Zanten (2011). Information rates of nonparametric Gaussian process methods. Journal of
   Machine Learning Research 12. https://jmlr.org/papers/v12/vandervaart11a.html
4. J. E. Smith, R. L. Winkler (2006). The optimizer's curse: skepticism and postdecision surprise in decision
   analysis. Management Science 52(3). https://ideas.repec.org/a/inm/ormnsc/v52y2006i3p311-322.html
