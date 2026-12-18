"""A Gaussian-process surrogate of a study, drawn over the slice plot.

The surrogate estimates the expected objective as a function of the searched parameters, smoothed
over the run-to-run noise that a single trial's value carries. A profile is that estimate along one
parameter, with the other parameters held at the surrogate's optimum. The optimum is the best point
of one quantile of the estimate: of the median, unless the caller chooses another.

The caller can also give conditions on the parameters, those of the Analytics page. The fit stays
the same, but the optimum is the best point that satisfies them, and the profiles are drawn only
where they hold.

A study whose objective asks for a parameter only on some of its paths has trials with different
sets of parameters: the depth of a tree is sampled only when the model is a tree. The trials of
each set are a branch of the study, with a fit, an optimum and profiles of its own, so that the
estimate of one branch never borrows the parameters of another. The best of the branches' optima
is the study's overall optimum.

This module needs scikit-learn and SciPy, which are optional dependencies of optuna-dashboard.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import importlib.util
from itertools import product
import math
from statistics import NormalDist
import threading
import time
from typing import Any
from typing import Callable
from typing import Sequence
from typing import TYPE_CHECKING
from typing import Union
import warnings

import numpy as np
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial
from optuna.trial import TrialState


if TYPE_CHECKING:
    from optuna.study import Study
    from sklearn.gaussian_process import GaussianProcessRegressor


# The Matern smoothness values the fit chooses among by marginal likelihood.
MATERN_NUS = (0.5, 1.5, 2.5)
# Quantiles of the expected objective that a profile draws.
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
# The quantile whose best point is the optimum when the caller names none: the expectation itself.
DEFAULT_OPTIMUM_QUANTILE = 0.5
# Fewer completed trials than this do not determine a length scale per parameter.
MIN_FIT_TRIALS = 10
# A fit costs O(n^3) per likelihood evaluation, so a larger study is fitted on a random subset of
# this many trials.
MAX_FIT_TRIALS = 500
RESTARTS = 2
PROFILE_POINTS = 101
# More categorical combinations than this are searched only among those of the best trials.
MAX_CATEGORY_COMBINATIONS = 64
TOP_TRIALS_FOR_COMBINATIONS = 20
OPTIMIZER_STARTS = 256
LOCAL_SEARCHES = 5
# A parameter that the caller's point does not have is encoded at the middle of its range. The
# trials of a branch all have the parameters of its fit.
MISSING_NUMERIC = 0.5
SEED = 0
# The number of studies whose profiles are kept in memory.
CACHE_SIZE = 64
# The number of quantile and condition choices whose profiles are kept per study.
RESULTS_PER_FIT = 32
# A running study gains trials all the time. It is refitted only once this many times the duration
# of its last fit has passed, which bounds the share of a server's time that fitting takes.
REFIT_PAUSE_FACTOR = 10

_NORMAL = NormalDist()


def is_available() -> bool:
    # threadpoolctl comes with scikit-learn.
    return all(
        importlib.util.find_spec(module) is not None
        for module in ("sklearn", "scipy", "threadpoolctl")
    )


def _to_search_scale(distribution: FloatDistribution | IntDistribution, value: float) -> float:
    return math.log(value) if distribution.log else float(value)


def _unit(distribution: FloatDistribution | IntDistribution, value: float) -> float:
    """The value's position in the parameter's range, on the scale the study searched.

    It is 0 at low and 1 at high.
    """
    low = _to_search_scale(distribution, distribution.low)
    high = _to_search_scale(distribution, distribution.high)
    if high == low:
        return MISSING_NUMERIC
    return (_to_search_scale(distribution, value) - low) / (high - low)


def _snap(distribution: FloatDistribution | IntDistribution, value: float) -> float:
    """The nearest value the study could have sampled."""
    value = min(max(value, distribution.low), distribution.high)
    step = distribution.step
    if step is not None:
        value = distribution.low + round((value - distribution.low) / step) * step
        value = min(max(value, distribution.low), distribution.high)
    return int(round(value)) if isinstance(distribution, IntDistribution) else float(value)


def _from_unit(distribution: FloatDistribution | IntDistribution, unit: float) -> float:
    low = _to_search_scale(distribution, distribution.low)
    high = _to_search_scale(distribution, distribution.high)
    scaled = low + min(max(unit, 0.0), 1.0) * (high - low)
    return _snap(distribution, math.exp(scaled) if distribution.log else scaled)


def _widest(known: BaseDistribution, other: BaseDistribution) -> BaseDistribution:
    """The distribution covering both; a resumed study can have widened a parameter's bounds."""
    if isinstance(known, IntDistribution) and isinstance(other, IntDistribution):
        return IntDistribution(
            low=min(known.low, other.low),
            high=max(known.high, other.high),
            log=other.log,
            step=other.step,
        )
    if isinstance(known, FloatDistribution) and isinstance(other, FloatDistribution):
        return FloatDistribution(
            low=min(known.low, other.low),
            high=max(known.high, other.high),
            log=other.log,
            step=other.step,
        )
    if isinstance(known, CategoricalDistribution) and isinstance(other, CategoricalDistribution):
        if known.choices == other.choices:
            return known
        choices = list(known.choices)
        choices.extend(c for c in other.choices if c not in known.choices)
        return CategoricalDistribution(choices=choices)
    return other


def search_space(trials: list[FrozenTrial]) -> dict[str, BaseDistribution]:
    """Every parameter any trial sampled, with the widest range the study declared for it."""
    space: dict[str, BaseDistribution] = {}
    for trial in trials:
        for name, distribution in trial.distributions.items():
            known = space.get(name)
            space[name] = distribution if known is None else _widest(known, distribution)
    return dict(sorted(space.items()))


class Encoding:
    """Maps parameter dicts to the unit-cube vectors the GP is fitted on.

    A numeric parameter takes one column, a categorical one takes a column per category.
    """

    def __init__(self, space: dict[str, BaseDistribution]) -> None:
        self.space = space
        self._columns: dict[str, slice] = {}
        start = 0
        for name, distribution in space.items():
            width = (
                len(distribution.choices)
                if isinstance(distribution, CategoricalDistribution)
                else 1
            )
            self._columns[name] = slice(start, start + width)
            start += width
        self._width = start

    def columns(self, name: str) -> slice:
        return self._columns[name]

    def width(self) -> int:
        return self._width

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        row = np.zeros(self._width)
        for name, distribution in self.space.items():
            start = self._columns[name].start
            value = params.get(name)
            if isinstance(distribution, CategoricalDistribution):
                if name in params and value in distribution.choices:
                    row[start + distribution.choices.index(value)] = 1.0
            elif isinstance(distribution, (FloatDistribution, IntDistribution)):
                # A value of another type is a parameter redefined between trials: it counts as
                # not sampled.
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    row[start] = _unit(distribution, value)
                else:
                    row[start] = MISSING_NUMERIC
        return row

    def numeric_names(self) -> list[str]:
        return [
            name
            for name, d in self.space.items()
            if isinstance(d, (FloatDistribution, IntDistribution))
        ]

    def categorical_names(self) -> list[str]:
        return [name for name, d in self.space.items() if isinstance(d, CategoricalDistribution)]


@dataclass(frozen=True)
class Estimate:
    """The expected objective at one point: the GP's noise-free posterior, which is normal."""

    mean: float
    sd: float

    def quantile(self, q: float) -> float:
        return self.mean + _NORMAL.inv_cdf(q) * self.sd


@dataclass(frozen=True)
class Surrogate:
    """A GP fitted on standardized objective values; predictions are in the objective's units."""

    encoding: Encoding
    gp: GaussianProcessRegressor
    direction: StudyDirection
    y_mean: float
    y_scale: float
    nu: float
    fitted_trials: int

    def latent(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of the noise-free objective at each row."""
        from scipy.linalg import solve_triangular

        signal = self.gp.kernel_.k1
        k_star = signal(rows, self.gp.X_train_)
        mean = k_star @ self.gp.alpha_
        v = solve_triangular(self.gp.L_, k_star.T, lower=True)
        variance = np.clip(signal.diag(rows) - np.sum(v**2, axis=0), 0, None)
        return mean * self.y_scale + self.y_mean, np.sqrt(variance) * self.y_scale

    def estimate(self, params: dict[str, Any]) -> Estimate:
        mean, sd = self.latent(self.encoding.encode(params)[None, :])
        return Estimate(float(mean[0]), float(sd[0]))

    def noise_sd(self) -> float:
        return float(np.sqrt(self.gp.kernel_.k2.noise_level)) * self.y_scale

    def log_marginal_likelihood(self) -> float:
        return float(self.gp.log_marginal_likelihood_value_)

    def better(self, value: np.ndarray) -> np.ndarray:
        """Larger is better, whatever the study's direction."""
        return value if self.direction == StudyDirection.MAXIMIZE else -value


def completed(trials: list[FrozenTrial]) -> list[FrozenTrial]:
    """The trials a single-objective GP can be fitted on."""
    return [
        t
        for t in trials
        if t.state == TrialState.COMPLETE
        and t.values is not None
        and len(t.values) == 1
        and math.isfinite(t.values[0])
    ]


def _value(trial: FrozenTrial) -> float:
    assert trial.values is not None
    return trial.values[0]


@dataclass(frozen=True)
class RangeCondition:
    """A numeric parameter between two bounds, both included. A bound that is None is open."""

    name: str
    low: float | None
    high: float | None


@dataclass(frozen=True)
class ChoicesCondition:
    """A categorical parameter at one of the choices, each written as the page writes it."""

    name: str
    values: tuple[str, ...]


Condition = Union[RangeCondition, ChoicesCondition]


def _bound(name: str, raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"The bounds of {name} are numbers or null, not {raw!r}.")
    return float(raw)


def parse_conditions(raw: Any) -> tuple[Condition, ...]:
    """The conditions as the page sends them, in an order of their own.

    The page sends a list of ``{"kind": "range", "name", "low", "high"}`` and
    ``{"kind": "choices", "name", "values"}`` objects.

    Raises:
        ValueError: the conditions are not of that form.
    """
    if not isinstance(raw, list):
        raise ValueError("The conditions are a list.")
    conditions: list[Condition] = []
    for item in raw:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str):
            raise ValueError("A condition is an object with the parameter's `name`.")
        kind = item.get("kind")
        if kind == "range":
            low, high = _bound(name, item.get("low")), _bound(name, item.get("high"))
            conditions.append(RangeCondition(name, low, high))
        elif kind == "choices":
            values = item.get("values")
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"The choices of {name} are a list of strings.")
            conditions.append(ChoicesCondition(name, tuple(sorted(set(values)))))
        else:
            raise ValueError(f"A condition is of kind `range` or `choices`, not {kind!r}.")
    return tuple(sorted(conditions, key=lambda c: (c.name, repr(c))))


def satisfies(trial: FrozenTrial, condition: Condition) -> bool:
    """Whether the trial satisfies the condition, decided as the page decides it.

    The trial has to have sampled the parameter. A range is compared with Optuna's internal
    representation of the value, the choices with the value written as the page writes it.
    """
    if condition.name not in trial.params:
        return False
    value = trial.params[condition.name]
    if isinstance(condition, ChoicesCondition):
        return str(value) in condition.values
    internal = trial.distributions[condition.name].to_internal_repr(value)
    return (condition.low is None or condition.low <= internal) and (
        condition.high is None or internal <= condition.high
    )


def _serialize_condition(condition: Condition) -> dict[str, Any]:
    if isinstance(condition, ChoicesCondition):
        return {"kind": "choices", "name": condition.name, "values": list(condition.values)}
    return {"kind": "range", "name": condition.name, "low": condition.low, "high": condition.high}


def _has_value_between(
    distribution: FloatDistribution | IntDistribution, low: float, high: float
) -> bool:
    """Whether the study can sample a value between low and high, both included."""
    if low > high:
        return False
    step = distribution.step
    if step is None:
        return True
    # The first value of the step grid at or above low.
    first = distribution.low + math.ceil((low - distribution.low) / step - 1e-9) * step
    return first <= high + 1e-9 * step


def _within(
    distribution: FloatDistribution | IntDistribution, value: float, low: float, high: float
) -> float:
    """A value the study can sample, nearest to a point between low and high, moved between them.

    The study can sample a value between them: see Region.
    """
    if low <= value <= high:
        return value
    step = distribution.step
    if step is None:
        return float(min(max(value, low), high))
    # The nearest value of the grid is outside, so the next one inwards is inside.
    return _snap(distribution, value + step if value < low else value - step)


def _check_kinds(space: dict[str, BaseDistribution], conditions: Sequence[Condition]) -> None:
    """Checks that each condition is of the kind of its parameter, and that it leaves a choice.

    Raises:
        ValueError: it is not so.
    """
    for condition in conditions:
        distribution = space.get(condition.name)
        if isinstance(distribution, CategoricalDistribution):
            if not isinstance(condition, ChoicesCondition):
                raise ValueError(f"{condition.name} is categorical: its condition is a choice.")
            if not condition.values:
                raise ValueError(f"No value of {condition.name} is chosen.")
        elif isinstance(distribution, (FloatDistribution, IntDistribution)):
            if not isinstance(condition, RangeCondition):
                raise ValueError(f"{condition.name} is numeric: its condition is a range.")


@dataclass(frozen=True)
class Region:
    """Where in the search space conditions hold.

    A numeric parameter has a range of values, a categorical one the choices that it may take.
    """

    ranges: dict[str, tuple[float, float]]
    choices: dict[str, list[Any]]

    @classmethod
    def of(
        cls,
        space: dict[str, BaseDistribution],
        conditions: Sequence[Condition] = (),
        taken: dict[str, set[Any]] | None = None,
    ) -> Region:
        """The region of a search space where the conditions hold: all of it without any.

        With `taken`, a categorical parameter keeps to the choices given for it: those that the
        trials of the fit took.

        Raises:
            ValueError: the study samples no value of a parameter that satisfies its conditions,
                or a condition is of the wrong kind for its parameter.
        """
        _check_kinds(space, conditions)
        ranges: dict[str, tuple[float, float]] = {}
        choices: dict[str, list[Any]] = {}
        for name, distribution in space.items():
            own = [c for c in conditions if c.name == name]
            if isinstance(distribution, CategoricalDistribution):
                allowed = [
                    c for c in distribution.choices if taken is None or c in taken.get(name, ())
                ]
                for condition in own:
                    assert isinstance(condition, ChoicesCondition)
                    allowed = [c for c in allowed if str(c) in condition.values]
                if not allowed:
                    raise ValueError(f"No completed trial takes a chosen value of {name}.")
                choices[name] = allowed
            elif isinstance(distribution, (FloatDistribution, IntDistribution)):
                low, high = distribution.low, distribution.high
                for condition in own:
                    assert isinstance(condition, RangeCondition)
                    if condition.low is not None:
                        low = max(low, condition.low)
                    if condition.high is not None:
                        high = min(high, condition.high)
                if not _has_value_between(distribution, low, high):
                    raise ValueError(
                        f"No value of {name} that the study samples satisfies the conditions."
                    )
                ranges[name] = (low, high)
        return cls(ranges, choices)

    def unit_bounds(self, encoding: Encoding) -> np.ndarray:
        """The lowest and the highest position of each numeric parameter: a row each."""
        rows = []
        for name in encoding.numeric_names():
            distribution = encoding.space[name]
            assert isinstance(distribution, (FloatDistribution, IntDistribution))
            low, high = self.ranges[name]
            rows.append((_unit(distribution, low), _unit(distribution, high)))
        return np.array(rows, dtype=float).reshape(len(rows), 2)


def fit_surrogate(
    trials: list[FrozenTrial],
    direction: StudyDirection,
    space: dict[str, BaseDistribution] | None = None,
) -> Surrogate:
    """Fits a Matern GP with a length scale per encoded column and a noise term.

    The smoothness nu is the one with the highest marginal likelihood. The fit is over the
    parameters of the space: over every parameter that the trials sample unless the caller gives
    one.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel
    from sklearn.gaussian_process.kernels import Matern
    from sklearn.gaussian_process.kernels import WhiteKernel

    fitted = completed(trials)
    if len(fitted) < 2:
        raise ValueError("A GP needs at least two completed single-objective trials.")
    if len(fitted) > MAX_FIT_TRIALS:
        rng = np.random.default_rng(SEED)
        chosen = sorted(rng.choice(len(fitted), size=MAX_FIT_TRIALS, replace=False))
        fitted = [fitted[i] for i in chosen]
    encoding = Encoding(search_space(fitted) if space is None else space)
    rows = np.array([encoding.encode(t.params) for t in fitted])
    values = np.array([_value(t) for t in fitted], dtype=float)
    y_mean, y_scale = float(values.mean()), float(values.std()) or 1.0
    best: GaussianProcessRegressor | None = None
    best_nu = MATERN_NUS[0]
    for nu in MATERN_NUS:
        kernel = ConstantKernel(1.0, (1e-3, 1e5)) * Matern(
            length_scale=np.full(encoding.width(), 0.5), length_scale_bounds=(1e-2, 1e2), nu=nu
        ) + WhiteKernel(0.1, (1e-6, 1e1))
        gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=RESTARTS, random_state=SEED
        )
        with warnings.catch_warnings():
            # A length scale at its upper bound is a parameter the objective does not depend on,
            # not a failed fit.
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(rows, (values - y_mean) / y_scale)
        if best is None or gp.log_marginal_likelihood_value_ > best.log_marginal_likelihood_value_:
            best, best_nu = gp, nu
    assert best is not None
    return Surrogate(encoding, best, direction, y_mean, y_scale, best_nu, len(fitted))


@dataclass(frozen=True)
class Optimum:
    """The parameters with the best quantile of the expected objective, and the estimate there."""

    params: dict[str, Any]
    estimate: Estimate
    quantile: float


def _combinations(
    surrogate: Surrogate, trials: list[FrozenTrial], region: Region
) -> list[dict[str, Any]]:
    """Categorical assignments to search: all those of the region when few, else the trials'.

    The trials are the best of those that the caller passes, which are in the region.
    """
    names = surrogate.encoding.categorical_names()
    choices = [region.choices[n] for n in names]
    if math.prod(len(c) for c in choices) <= MAX_CATEGORY_COMBINATIONS:
        return [dict(zip(names, combination)) for combination in product(*choices)]
    ranked = sorted(
        completed(trials),
        key=lambda t: float(surrogate.better(np.array([_value(t)]))[0]),
        reverse=True,
    )
    seen: list[dict[str, Any]] = []
    for trial in ranked[:TOP_TRIALS_FOR_COMBINATIONS]:
        combination = {n: trial.params[n] for n in names if n in trial.params}
        if combination not in seen:
            seen.append(combination)
    if not seen:
        raise ValueError(
            "The categorical parameters have too many combinations to search them all, and no "
            "trial satisfies the conditions."
        )
    return seen


def _rows_for(encoding: Encoding, combination: dict[str, Any], units: np.ndarray) -> np.ndarray:
    """Encoded rows with the categorical assignment fixed and the numeric columns from units."""
    numeric = encoding.numeric_names()
    base = encoding.encode(combination)
    rows = np.repeat(base[None, :], len(units), axis=0)
    for i, name in enumerate(numeric):
        rows[:, encoding.columns(name).start] = units[:, i]
    return rows


def _score(
    surrogate: Surrogate, combination: dict[str, Any], units: np.ndarray, deviations: float
) -> np.ndarray:
    """A quantile of the expected objective at each point, turned so that larger is better.

    The quantile is given as its distance from the mean, in standard deviations.
    """
    mean, sd = surrogate.latent(_rows_for(surrogate.encoding, combination, units))
    return surrogate.better(mean + deviations * sd)


def _sampled(encoding: Encoding, trials: list[FrozenTrial]) -> np.ndarray:
    """Where the trials are among the numeric parameters: a row per trial."""
    columns = [encoding.columns(name).start for name in encoding.numeric_names()]
    rows = np.array([encoding.encode(t.params) for t in completed(trials)])
    return np.clip(rows.reshape(len(rows), encoding.width())[:, columns], 0, 1)


def _check_quantile(quantile: float) -> None:
    if not 0 < quantile < 1:
        raise ValueError(f"A quantile is between 0 and 1, not {quantile}.")


def find_optimum(
    surrogate: Surrogate,
    trials: list[FrozenTrial],
    quantile: float = DEFAULT_OPTIMUM_QUANTILE,
    region: Region | None = None,
) -> Optimum:
    """The point with the best `quantile` of the expected objective in the region.

    The region is the whole search space unless the caller gives one; the trials are then those
    in it.

    At 0.5 it is the optimum of the expectation itself. Where the trials are few the surrogate is
    unsure and extrapolates, and the expectation's optimum can run off there. A quantile on the
    worse side of the expectation, above 0.5 of a minimized objective and below 0.5 of a maximized
    one, is a cautious choice: it keeps the point where the surrogate is sure. A quantile on the
    better side is an optimistic one: it is drawn to where the surrogate is unsure.

    It is a multi-start local search over the numeric parameters for each categorical assignment.
    The search starts from random points and from the trials' own. A short study's trials can lie
    in a sliver of the space with the expectation flat everywhere else: no random start falls into
    the sliver, and a search from those alone ends on a point that the surrogate itself expects
    less of than of the trials.
    """
    from scipy.optimize import minimize

    _check_quantile(quantile)
    deviations = _NORMAL.inv_cdf(quantile)
    encoding = surrogate.encoding
    numeric = encoding.numeric_names()
    if region is None:
        region = Region.of(encoding.space)
    bounds = region.unit_bounds(encoding)
    lows, highs = bounds[:, 0], bounds[:, 1]
    rng = np.random.default_rng(SEED)
    sampled = np.clip(_sampled(encoding, trials), lows, highs)
    best_params: dict[str, Any] | None = None
    best_value = -math.inf
    for combination in _combinations(surrogate, trials, region):
        if not numeric:
            value = float(_score(surrogate, combination, np.zeros((1, 0)), deviations)[0])
            if value > best_value:
                best_params, best_value = dict(combination), value
            continue
        randoms = lows + rng.random((OPTIMIZER_STARTS, len(numeric))) * (highs - lows)
        starts = np.vstack([randoms, sampled])
        scores = _score(surrogate, combination, starts, deviations)
        for start in starts[np.argsort(scores)[-LOCAL_SEARCHES:]]:
            result = minimize(
                lambda u, c=combination: -float(_score(surrogate, c, u[None, :], deviations)[0]),
                start,
                method="L-BFGS-B",
                bounds=list(zip(lows, highs)),
            )
            if -result.fun > best_value:
                best_value = -result.fun
                best_params = {**combination}
                for n, u in zip(numeric, result.x):
                    distribution = encoding.space[n]
                    assert isinstance(distribution, (FloatDistribution, IntDistribution))
                    value = _from_unit(distribution, float(u))
                    best_params[n] = _within(distribution, value, *region.ranges[n])
    assert best_params is not None
    # Snapping to the sampled grid moves the point, so the estimate is taken where the parameters
    # actually are.
    return Optimum(best_params, surrogate.estimate(best_params), quantile)


@dataclass(frozen=True)
class Profile:
    """The expected objective along one parameter, the others held at the optimum."""

    name: str
    distribution: BaseDistribution
    values: list[Any]
    quantiles: dict[float, np.ndarray]
    optimum_value: Any


def _profile_values(
    name: str, distribution: BaseDistribution, optimum_value: Any, region: Region
) -> list[Any]:
    """The values that a parameter's profile is drawn at: those of the region."""
    if isinstance(distribution, CategoricalDistribution):
        return list(region.choices[name])
    assert isinstance(distribution, (FloatDistribution, IntDistribution))
    low, high = region.ranges[name]
    units = np.linspace(_unit(distribution, low), _unit(distribution, high), PROFILE_POINTS)
    values = [_within(distribution, _from_unit(distribution, float(u)), low, high) for u in units]
    if optimum_value is not None:
        # The profile passes through the optimum itself, which an even grid steps over.
        values.append(optimum_value)
    return sorted(dict.fromkeys(values))


def profiles(
    surrogate: Surrogate, optimum: Optimum, region: Region | None = None
) -> list[Profile]:
    """The profile of each parameter through the optimum, over the region: the whole space unless
    the caller gives one."""
    if region is None:
        region = Region.of(surrogate.encoding.space)
    result = []
    for name, distribution in surrogate.encoding.space.items():
        values = _profile_values(name, distribution, optimum.params.get(name), region)
        rows = np.array([surrogate.encoding.encode({**optimum.params, name: v}) for v in values])
        mean, sd = surrogate.latent(rows)
        result.append(
            Profile(
                name=name,
                distribution=distribution,
                values=values,
                quantiles={q: mean + _NORMAL.inv_cdf(q) * sd for q in QUANTILES},
                optimum_value=optimum.params.get(name),
            )
        )
    return result


def _quantiles(estimate: Estimate) -> list[float]:
    return [estimate.quantile(q) for q in QUANTILES]


def _serialize_profile(profile: Profile) -> dict[str, Any]:
    distribution = profile.distribution
    categorical = isinstance(distribution, CategoricalDistribution)
    optimum_value = profile.optimum_value
    return {
        "name": profile.name,
        # The values are in Optuna's internal representation, as the trials' are in the slice plot:
        # the number itself, or the index of a category.
        "values": [float(distribution.to_internal_repr(v)) for v in profile.values],
        "labels": [str(v) for v in profile.values] if categorical else None,
        "quantiles": [[float(v) for v in profile.quantiles[q]] for q in QUANTILES],
        "optimum_value": (
            None if optimum_value is None else float(distribution.to_internal_repr(optimum_value))
        ),
    }


@dataclass(frozen=True)
class Branch:
    """The completed trials that sample the same parameters.

    A parameter with a single value in all of them is fixed: the fit leaves it out, and the
    branch's optimum has that value. The other parameters are the space that the fit is over.
    """

    # What sets the branch apart from the study's others: empty when the study has one branch.
    label: str
    trials: list[FrozenTrial]
    # Every parameter of the branch, with the widest range that its trials declare.
    distributions: dict[str, BaseDistribution]
    fixed: dict[str, Any]

    @property
    def space(self) -> dict[str, BaseDistribution]:
        return {n: d for n, d in self.distributions.items() if n not in self.fixed}

    def taken(self, name: str) -> set[Any]:
        """The values of the parameter that the branch's trials have."""
        return {t.params[name] for t in self.trials}


def _labels(branches: list[Branch]) -> list[str]:
    """What sets each branch apart: the values that only its trials take, or else its parameters.

    A categorical parameter tells a branch apart when no other branch takes any of the choices
    that the branch does, a numeric one when it is fixed at a different value in every branch.
    """
    if len(branches) == 1:
        return [""]
    labels = []
    for branch in branches:
        parts = []
        for name, distribution in branch.distributions.items():
            sharing = [o for o in branches if o is not branch and name in o.distributions]
            if not sharing:
                continue
            own = branch.taken(name)
            if isinstance(distribution, CategoricalDistribution):
                if all(own.isdisjoint(o.taken(name)) for o in sharing):
                    shown = " or ".join(str(c) for c in distribution.choices if c in own)
                    parts.append(f"{name} = {shown}")
            elif name in branch.fixed and all(
                name in o.fixed and o.fixed[name] != branch.fixed[name] for o in sharing
            ):
                parts.append(f"{name} = {branch.fixed[name]}")
        labels.append(", ".join(parts))
    # The parameters themselves tell apart the branches that no value does.
    common = set.intersection(*(set(b.distributions) for b in branches))
    everything = set.union(*(set(b.distributions) for b in branches))
    by_values = list(labels)
    for i, branch in enumerate(branches):
        if by_values[i] == "" or by_values.count(by_values[i]) > 1:
            own_names = sorted(set(branch.distributions) - common)
            missing = sorted(everything - set(branch.distributions))
            by_parameters = (
                f"with {', '.join(own_names)}" if own_names else f"without {', '.join(missing)}"
            )
            labels[i] = f"{by_values[i]}, {by_parameters}" if by_values[i] else by_parameters
    return labels


def branches(trials: list[FrozenTrial]) -> list[Branch]:
    """The branches of a study, in the order of their first completed trials."""
    groups: dict[tuple[str, ...], list[FrozenTrial]] = {}
    for trial in completed(trials):
        groups.setdefault(tuple(sorted(trial.params)), []).append(trial)
    found = []
    for group in groups.values():
        fixed = {
            name: group[0].params[name]
            for name in sorted(group[0].params)
            if all(t.params[name] == group[0].params[name] for t in group)
        }
        found.append(Branch("", group, search_space(group), fixed))
    return [
        Branch(label, b.trials, b.distributions, b.fixed)
        for label, b in zip(_labels(found), found)
    ]


@dataclass(frozen=True)
class BranchFit:
    """A branch and the estimate of its expected objective.

    A branch with a parameter that varies has a surrogate. One without has a level: the mean of
    its trials' values, with the standard error of that mean. A branch with fewer than
    MIN_FIT_TRIALS trials has neither.
    """

    branch: Branch
    surrogate: Surrogate | None
    level: Estimate | None

    def is_fitted(self) -> bool:
        return self.surrogate is not None or self.level is not None

    def fitted_trials(self) -> int:
        if self.surrogate is not None:
            return self.surrogate.fitted_trials
        return len(self.branch.trials) if self.level is not None else 0

    def estimate(self, params: dict[str, Any]) -> Estimate:
        """The expected objective at a point of the branch."""
        if self.surrogate is not None:
            return self.surrogate.estimate(params)
        assert self.level is not None
        return self.level


def _fit_branch(branch: Branch, direction: StudyDirection) -> BranchFit:
    if len(branch.trials) < MIN_FIT_TRIALS:
        return BranchFit(branch, None, None)
    if not branch.space:
        values = np.array([_value(t) for t in branch.trials], dtype=float)
        standard_error = float(values.std(ddof=1)) / math.sqrt(len(values))
        return BranchFit(branch, None, Estimate(float(values.mean()), standard_error))
    return BranchFit(branch, fit_surrogate(branch.trials, direction, branch.space), None)


@dataclass(frozen=True)
class StudyFit:
    """The fits of a study's branches, which the quantiles and the conditions share."""

    direction: StudyDirection
    branches: list[BranchFit]
    # The completed trials that the fits were given.
    trials: list[FrozenTrial]


def _check_drawn(quantile: float) -> None:
    if quantile not in QUANTILES:
        raise ValueError(
            f"The optimum is of one of the quantiles {', '.join(str(q) for q in QUANTILES)}, "
            f"not of {quantile}."
        )


def fit_study(trials: list[FrozenTrial], direction: StudyDirection) -> StudyFit:
    """Fits each branch of the study on its completed trials.

    Raises:
        ValueError: no branch of the study has enough completed trials for a fit.
    """
    from threadpoolctl import threadpool_limits

    fitted = completed(trials)
    found = branches(fitted)
    largest = max((len(b.trials) for b in found), default=0)
    if largest < MIN_FIT_TRIALS:
        if len(found) <= 1:
            raise ValueError(
                f"The Gaussian process needs {MIN_FIT_TRIALS} completed trials, "
                f"this study has {len(fitted)}."
            )
        raise ValueError(
            f"The Gaussian process needs {MIN_FIT_TRIALS} completed trials that sample the same "
            f"parameters: the largest such set of this study has {largest}."
        )
    # The matrices have a few hundred rows: on them more BLAS threads keep every core busy
    # without making the fit faster.
    with threadpool_limits(limits=1):
        return StudyFit(direction, [_fit_branch(b, direction) for b in found], fitted)


def _branch_region(branch: Branch, conditions: Sequence[Condition]) -> Region:
    """Where in the branch's space the conditions hold.

    Raises:
        ValueError: no point of the branch satisfies the conditions.
    """
    for condition in conditions:
        if condition.name not in branch.distributions:
            raise ValueError(f"Its trials do not sample {condition.name}.")
        if condition.name in branch.fixed and not satisfies(branch.trials[0], condition):
            raise ValueError(f"Its trials have {condition.name} = {branch.fixed[condition.name]}.")
    space = branch.space
    taken = {
        n: branch.taken(n) for n, d in space.items() if isinstance(d, CategoricalDistribution)
    }
    return Region.of(space, [c for c in conditions if c.name in space], taken)


@dataclass(frozen=True)
class BranchOptimum:
    """What a search of a branch gives: its optimum and the profiles through it.

    A branch has no optimum when it has no fit, or when no point of it satisfies the conditions:
    the note then says which.
    """

    fit: BranchFit
    # The branch's completed trials that satisfy the conditions.
    kept: list[FrozenTrial]
    optimum: Optimum | None
    profiles: list[Profile]
    note: str | None


def _search_branch(
    fit: BranchFit, quantile: float, conditions: Sequence[Condition]
) -> BranchOptimum:
    branch = fit.branch
    kept = [t for t in branch.trials if all(satisfies(t, c) for c in conditions)]
    if not fit.is_fitted():
        note = (
            f"The Gaussian process needs {MIN_FIT_TRIALS} completed trials, "
            f"this branch has {len(branch.trials)}."
        )
        return BranchOptimum(fit, kept, None, [], note)
    try:
        region = _branch_region(branch, conditions)
    except ValueError as e:
        return BranchOptimum(fit, kept, None, [], str(e))
    if fit.surrogate is None:
        assert fit.level is not None
        optimum = Optimum(dict(branch.fixed), fit.level, quantile)
        through: list[Profile] = []
    else:
        searched = find_optimum(fit.surrogate, kept, quantile, region)
        params = dict(sorted({**branch.fixed, **searched.params}.items()))
        optimum = Optimum(params, searched.estimate, quantile)
        through = profiles(fit.surrogate, optimum, region)
    # A fixed parameter has one value to draw: the optimum's own estimate stands at it.
    for name, value in branch.fixed.items():
        at_optimum = {q: np.array([optimum.estimate.quantile(q)]) for q in QUANTILES}
        through.append(Profile(name, branch.distributions[name], [value], at_optimum, value))
    return BranchOptimum(fit, kept, optimum, sorted(through, key=lambda p: p.name), None)


def _better(direction: StudyDirection, value: float) -> float:
    """Larger is better, whatever the study's direction."""
    return value if direction == StudyDirection.MAXIMIZE else -value


def _search(
    fit: StudyFit, quantile: float, conditions: Sequence[Condition]
) -> tuple[list[BranchOptimum], BranchOptimum]:
    """The optimum of each branch, and the branch whose optimum is the study's overall one.

    Raises:
        ValueError: no branch has an optimum, or a condition is of the wrong kind for its
            parameter.
    """
    _check_kinds(search_space(fit.trials), conditions)
    found = [_search_branch(b, quantile, conditions) for b in fit.branches]
    with_optimum = [b for b in found if b.optimum is not None]
    if not with_optimum:
        if len(found) == 1:
            raise ValueError(found[0].note)
        notes = " ".join(f"{b.fit.branch.label}: {b.note}" for b in found)
        raise ValueError(f"No branch of the study has an optimum. {notes}")

    def score(found_branch: BranchOptimum) -> float:
        assert found_branch.optimum is not None
        return _better(fit.direction, found_branch.optimum.estimate.quantile(quantile))

    return found, max(with_optimum, key=score)


def _serialize_branch(
    found: BranchOptimum, direction: StudyDirection, overall: bool
) -> dict[str, Any]:
    fit, branch = found.fit, found.fit.branch
    surrogate = fit.surrogate
    best_trial: dict[str, Any] | None = None
    if found.kept and fit.is_fitted():
        best_of = min if direction == StudyDirection.MINIMIZE else max
        best = best_of(found.kept, key=_value)
        best_trial = {
            "number": best.number,
            "value": _value(best),
            "quantiles": _quantiles(fit.estimate(best.params)),
        }
    noise_sd: float | None = None
    if surrogate is not None:
        noise_sd = surrogate.noise_sd()
    elif fit.level is not None:
        # Without a parameter that varies, the spread of the values is all noise.
        noise_sd = float(np.std([_value(t) for t in branch.trials], ddof=1))
    optimum = found.optimum
    return {
        "label": branch.label,
        # Every parameter that the branch's trials sample.
        "params": list(branch.distributions),
        "n_completed_trials": len(branch.trials),
        "n_fitted_trials": fit.fitted_trials(),
        # The branch's completed trials that satisfy the conditions.
        "n_conditioned_trials": len(found.kept),
        # None without a surrogate: the branch has too few trials, or no parameter that varies.
        "nu": None if surrogate is None else surrogate.nu,
        "noise_sd": noise_sd,
        "log_marginal_likelihood": (
            None if surrogate is None else surrogate.log_marginal_likelihood()
        ),
        # None when the branch has no fit, or no point that satisfies the conditions.
        "optimum": None
        if optimum is None
        else {
            "params": [{"name": name, "value": str(v)} for name, v in optimum.params.items()],
            "quantiles": _quantiles(optimum.estimate),
        },
        # The best of the branch's completed trials that satisfy the conditions.
        "best_trial": best_trial,
        "profiles": [_serialize_profile(p) for p in found.profiles],
        # Whether the branch's optimum is the best of the study's.
        "overall": overall,
        # Why the branch has no optimum.
        "note": found.note,
    }


def gp_profiles(
    fit: StudyFit,
    quantile: float = DEFAULT_OPTIMUM_QUANTILE,
    conditions: Sequence[Condition] = (),
) -> dict[str, Any]:
    """The JSON the slice plot draws: each branch's optimum of the quantile and its profiles.

    Under conditions the fits are the same, but a branch's optimum is its best point that
    satisfies them, the profiles are drawn only where they hold, and the best trial is the best
    of those that satisfy them. A branch without such a point has no optimum.

    Raises:
        ValueError: the quantile is not one of those the profiles draw, or the conditions leave
            no point that the study can sample.
    """
    from threadpoolctl import threadpool_limits

    _check_drawn(quantile)
    with threadpool_limits(limits=1):
        found, overall = _search(fit, quantile, conditions)
    return {
        "n_completed_trials": len(fit.trials),
        # The completed trials that satisfy the conditions.
        "n_conditioned_trials": sum(len(b.kept) for b in found),
        "conditions": [_serialize_condition(c) for c in conditions],
        "quantile_levels": list(QUANTILES),
        "optimum_quantile": quantile,
        # A study whose trials all sample the same parameters has one branch.
        "branches": [_serialize_branch(b, fit.direction, b is overall) for b in found],
    }


def compute_gp_profiles(
    trials: list[FrozenTrial],
    direction: StudyDirection,
    quantile: float = DEFAULT_OPTIMUM_QUANTILE,
    conditions: Sequence[Condition] = (),
) -> dict[str, Any]:
    """Fits the study's branches and returns the JSON the slice plot draws.

    Raises:
        ValueError: the study has too few completed trials for a fit, the quantile is not one of
            those the profiles draw, or the conditions leave no point that the study can sample.
    """
    _check_drawn(quantile)
    return gp_profiles(fit_study(trials, direction), quantile, conditions)


@dataclass(frozen=True)
class GPOptimum:
    """A GP optimum of a study: the best point of a quantile of the expected objective.

    It reads as a trial does: ``params`` are its parameters, with values the study can sample, and
    ``value`` is the quantile of the expected objective there.
    """

    params: dict[str, Any]
    value: float
    # The quantile that the optimum is the best point of.
    quantile: float
    # The expected objective at the optimum and its standard deviation: the GP's noise-free
    # posterior, a normal distribution, of which value is the quantile.
    mean: float
    sd: float
    # The completed trials that the GP was fitted on: the branch's, up to MAX_FIT_TRIALS of them.
    n_fitted_trials: int
    # What sets the optimum's branch apart from the study's others, such as "model = tree":
    # empty when all the study's trials sample the same parameters.
    branch: str = ""


def gp_optima(study: Study, quantile: float = DEFAULT_OPTIMUM_QUANTILE) -> list[GPOptimum]:
    """The GP optimum of each branch of the study, the best first.

    A branch is the trials that sample the same parameters: a study whose objective asks for a
    parameter only on some of its paths has several, and a GP is fitted to each. An optimum has
    the parameters of its own branch only. A branch with fewer than MIN_FIT_TRIALS completed
    trials has no optimum. Each call fits the GPs anew.

    Raises:
        ValueError: the quantile is not between 0 and 1, or the study has several objectives or
            no branch with MIN_FIT_TRIALS completed trials.
    """
    from threadpoolctl import threadpool_limits

    _check_quantile(quantile)
    if len(study.directions) != 1:
        raise ValueError("The GP optimum is of a study with a single objective.")
    fit = fit_study(study.get_trials(deepcopy=False), study.direction)
    with threadpool_limits(limits=1):
        found, _ = _search(fit, quantile, ())
    optima = [
        GPOptimum(
            params=b.optimum.params,
            value=b.optimum.estimate.quantile(quantile),
            quantile=quantile,
            mean=b.optimum.estimate.mean,
            sd=b.optimum.estimate.sd,
            n_fitted_trials=b.fit.fitted_trials(),
            branch=b.fit.branch.label,
        )
        for b in found
        if b.optimum is not None
    ]
    return sorted(optima, key=lambda o: _better(study.direction, o.value), reverse=True)


def gp_optimum(study: Study, quantile: float = DEFAULT_OPTIMUM_QUANTILE) -> GPOptimum:
    """The study's GP optimum of the quantile, as ``study.best_trial`` is its best trial.

    It is the overall optimum that the slice plot shows for the quantile: the same fits on the
    completed trials, the same search. Unlike the page, it takes any quantile, and without one the
    median, which is the optimum of the expected objective itself; see find_optimum for how the
    quantile moves the optimum. Each call fits the GPs anew.

    In a study whose trials sample different sets of parameters, it is the best of the optima of
    its branches, with the parameters of its own branch only: see gp_optima.

    Raises:
        ValueError: the quantile is not between 0 and 1, or the study has several objectives or
            fewer than MIN_FIT_TRIALS completed trials that sample the same parameters.
    """
    return gp_optima(study, quantile)[0]


@dataclass(frozen=True)
class _CachedFit:
    signature: int
    fit: StudyFit
    refit_after: float
    # What the slice plot draws, by the quantile that the optimum is of and the conditions; the
    # most recently used last.
    results: OrderedDict[tuple[float, tuple[Condition, ...]], dict[str, Any]]


class GPProfileCache:
    """Keeps the last fit of each study: a fit takes seconds to minutes, a page reload must not.

    A study is fitted by one request at a time; the others wait for its result. A study that has
    gained trials soon after its last fit gets that fit again, see REFIT_PAUSE_FACTOR: the caller
    tells from ``n_completed_trials`` which trials the profiles cover. The quantiles and the
    conditions share the fit: another choice of them costs only the search for its optimum.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._study_locks: dict[int, threading.Lock] = {}
        self._cached: OrderedDict[int, _CachedFit] = OrderedDict()

    def get(
        self,
        study_id: int,
        trials: list[FrozenTrial],
        direction: StudyDirection,
        quantile: float = DEFAULT_OPTIMUM_QUANTILE,
        conditions: Sequence[Condition] = (),
    ) -> dict[str, Any]:
        _check_drawn(quantile)
        key = (quantile, tuple(conditions))
        signature = hash(tuple((t.number, _value(t)) for t in completed(trials)))
        with self._lock:
            study_lock = self._study_locks.setdefault(study_id, threading.Lock())
        with study_lock:
            with self._lock:
                cached = self._cached.get(study_id)
                if cached is not None and (
                    cached.signature == signature or self._clock() < cached.refit_after
                ):
                    self._cached.move_to_end(study_id)
                else:
                    cached = None
            if cached is None:
                started = self._clock()
                fit = fit_study(trials, direction)
                finished = self._clock()
                refit_after = finished + REFIT_PAUSE_FACTOR * (finished - started)
                cached = _CachedFit(signature, fit, refit_after, OrderedDict())
                with self._lock:
                    self._cached[study_id] = cached
                    self._cached.move_to_end(study_id)
                    while len(self._cached) > CACHE_SIZE:
                        self._cached.popitem(last=False)
            # An entry's results are read and written under its study's lock alone.
            result = cached.results.get(key)
            if result is None:
                result = gp_profiles(cached.fit, quantile, conditions)
                cached.results[key] = result
                while len(cached.results) > RESULTS_PER_FIT:
                    cached.results.popitem(last=False)
            else:
                cached.results.move_to_end(key)
            return result

    def clear(self) -> None:
        with self._lock:
            self._cached.clear()
