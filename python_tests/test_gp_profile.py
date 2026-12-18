from __future__ import annotations

import json
import math
from statistics import NormalDist
from typing import Any
from typing import Mapping
from unittest import mock
from unittest import TestCase

import numpy as np
import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.study import StudyDirection
from optuna.trial import create_trial
from optuna.trial import FrozenTrial
from optuna.trial import TrialState
from optuna_dashboard import _gp_profile
from optuna_dashboard import gp_optima
from optuna_dashboard import gp_optimum
from optuna_dashboard._app import create_app
from optuna_dashboard._gp_profile import branches
from optuna_dashboard._gp_profile import ChoicesCondition
from optuna_dashboard._gp_profile import completed
from optuna_dashboard._gp_profile import compute_gp_profiles
from optuna_dashboard._gp_profile import Encoding
from optuna_dashboard._gp_profile import find_optimum
from optuna_dashboard._gp_profile import fit_study
from optuna_dashboard._gp_profile import fit_surrogate
from optuna_dashboard._gp_profile import gp_profiles
from optuna_dashboard._gp_profile import GPProfileCache
from optuna_dashboard._gp_profile import MIN_FIT_TRIALS
from optuna_dashboard._gp_profile import parse_conditions
from optuna_dashboard._gp_profile import QUANTILES
from optuna_dashboard._gp_profile import RangeCondition
from optuna_dashboard._gp_profile import REFIT_PAUSE_FACTOR
from optuna_dashboard._gp_profile import satisfies
from optuna_dashboard._gp_profile import search_space
from optuna_dashboard._gp_profile import Surrogate
import pytest

from .wsgi_client import send_request


pytest.importorskip("sklearn")
pytest.importorskip("scipy")


def _bowl_trials(n_trials: int = 60, noise: float = 0.05, seed: int = 0) -> list[FrozenTrial]:
    """A bowl with its minimum at x=2 and lr=1e-2; `unused` does not move the objective."""
    rng = np.random.default_rng(seed)
    distributions: dict[str, BaseDistribution] = {
        "x": FloatDistribution(-5, 5),
        "lr": FloatDistribution(1e-4, 1, log=True),
        "unused": IntDistribution(0, 10),
    }
    trials = []
    for number in range(n_trials):
        params = {
            "x": float(rng.uniform(-5, 5)),
            "lr": float(10 ** rng.uniform(-4, 0)),
            "unused": int(rng.integers(0, 11)),
        }
        value = (params["x"] - 2) ** 2 + (math.log10(params["lr"]) + 2) ** 2
        trial = create_trial(
            state=TrialState.COMPLETE,
            value=value + noise * float(rng.standard_normal()),
            params=params,
            distributions=distributions,
        )
        trial.number = number
        trials.append(trial)
    return trials


def _switch_trials(n_trials: int = 60, seed: int = 0) -> list[FrozenTrial]:
    """`depth` is sampled only when `model` is "tree", which is also where the best values are."""
    rng = np.random.default_rng(seed)
    trials = []
    for number in range(n_trials):
        model = ["linear", "tree"][number % 2]
        distributions: dict[str, BaseDistribution] = {
            "model": CategoricalDistribution(["linear", "tree"]),
        }
        params: dict[str, object] = {"model": model}
        value = 1.0
        if model == "tree":
            distributions["depth"] = IntDistribution(1, 9)
            params["depth"] = int(rng.integers(1, 10))
            value = 0.05 * (float(params["depth"]) - 6) ** 2  # type: ignore[arg-type]
        trial = create_trial(
            state=TrialState.COMPLETE,
            value=value + 0.01 * float(rng.standard_normal()),
            params=params,
            distributions=distributions,
        )
        trial.number = number
        trials.append(trial)
    return trials


def _kind_trials(n_trials: int = 40) -> list[FrozenTrial]:
    """A bowl over x that is 1 higher for the kind "foo"; no trial takes the kind "baz"."""
    rng = np.random.default_rng(0)
    distributions: dict[str, BaseDistribution] = {
        "kind": CategoricalDistribution(["foo", "bar", "baz"]),
        "x": FloatDistribution(0, 10),
    }
    trials = []
    for number in range(n_trials):
        kind = ["foo", "bar"][number % 2]
        x = float(rng.uniform(0, 10))
        value = (x - 2) ** 2 + (1 if kind == "foo" else 0)
        trial = create_trial(
            value=value + 0.01 * float(rng.standard_normal()),
            params={"kind": kind, "x": x},
            distributions=distributions,
        )
        trial.number = number
        trials.append(trial)
    return trials


def _method_trials(n_alpha: int = 60, n_power: int = 30, seed: int = 0) -> list[FrozenTrial]:
    """Two methods with a parameter of their own each and `window` in common.

    "alpha" is lowest at gain=0.3 and window=0.5, where it is 0; "power" at exponent=1 and
    window=0.2, where it is 2.
    """
    rng = np.random.default_rng(seed)
    method = CategoricalDistribution(["alpha", "power"])
    trials = []
    for number in range(n_alpha + n_power):
        window = float(rng.random())
        distributions: dict[str, BaseDistribution] = {
            "method": method,
            "window": FloatDistribution(0, 1),
        }
        params: dict[str, object] = {"window": window}
        if number < n_alpha:
            gain = float(rng.random())
            distributions["gain"] = FloatDistribution(0, 1)
            params.update(method="alpha", gain=gain)
            value = 10 * (gain - 0.3) ** 2 + 10 * (window - 0.5) ** 2
        else:
            exponent = float(rng.uniform(-3, 3))
            distributions["exponent"] = FloatDistribution(-3, 3)
            params.update(method="power", exponent=exponent)
            value = 2 + (exponent - 1) ** 2 + 10 * (window - 0.2) ** 2
        trial = create_trial(
            value=value + 0.02 * float(rng.standard_normal()),
            params=params,
            distributions=distributions,
        )
        trial.number = number
        trials.append(trial)
    return trials


def _trials_with(
    *samples: tuple[Mapping[str, object], dict[str, BaseDistribution]],
) -> list[FrozenTrial]:
    """A trial of value 0 for each pair of parameters and their distributions."""
    trials = []
    for number, (params, distributions) in enumerate(samples):
        trial = create_trial(value=0.0, params=dict(params), distributions=distributions)
        trial.number = number
        trials.append(trial)
    return trials


def _half_seen_trials(sign: float = 1.0) -> list[FrozenTrial]:
    """Trials over the lower half of x alone, of a loss that falls towards the half not seen."""
    distributions: dict[str, BaseDistribution] = {
        "x": FloatDistribution(0, 1),
        "y": FloatDistribution(0, 1),
    }
    rng = np.random.default_rng(0)
    trials = []
    for number in range(25):
        params = {"x": float(rng.uniform(0, 0.5)), "y": float(rng.random())}
        loss = 1 - 2 * params["x"] + (params["y"] - 0.5) ** 2 + float(rng.normal(0, 0.05))
        trial = create_trial(value=sign * loss, params=params, distributions=distributions)
        trial.number = number
        trials.append(trial)
    return trials


def _patch_trials() -> list[FrozenTrial]:
    """A bowl sampled only on a small patch of the search space, around its minimum."""
    distributions: dict[str, BaseDistribution] = {
        "x": FloatDistribution(0, 1),
        "y": FloatDistribution(0, 1),
    }
    rng = np.random.default_rng(0)
    trials = []
    for number in range(30):
        params = {"x": float(rng.uniform(0.300, 0.306)), "y": float(rng.uniform(0.700, 0.706))}
        value = 1e5 * ((params["x"] - 0.303) ** 2 + (params["y"] - 0.703) ** 2)
        trial = create_trial(
            value=value + 0.01 * float(rng.standard_normal()),
            params=params,
            distributions=distributions,
        )
        trial.number = number
        trials.append(trial)
    return trials


def _short_ranged_surrogate(trials: list[FrozenTrial]) -> Surrogate:
    """A surrogate that knows nothing a short way off its trials: its kernel is set, not fitted."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel
    from sklearn.gaussian_process.kernels import Matern
    from sklearn.gaussian_process.kernels import WhiteKernel

    encoding = Encoding(search_space(trials))
    rows = np.array([encoding.encode(t.params) for t in trials])
    values = np.array([_value(t) for t in trials])
    y_mean, y_scale = float(values.mean()), float(values.std())
    kernel = ConstantKernel(1.0) * Matern(length_scale=[0.003, 0.003], nu=2.5) + WhiteKernel(1e-3)
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=None)
    gp.fit(rows, (values - y_mean) / y_scale)
    return Surrogate(encoding, gp, StudyDirection.MINIMIZE, y_mean, y_scale, 2.5, len(trials))


class EncodingTestCase(TestCase):
    def test_search_space_takes_the_widest_bounds(self) -> None:
        narrow = create_trial(
            value=0.0, params={"x": 1.0}, distributions={"x": FloatDistribution(0, 2)}
        )
        wide = create_trial(
            value=0.0, params={"x": 5.0}, distributions={"x": FloatDistribution(1, 8)}
        )
        space = search_space([narrow, wide])
        self.assertEqual(space, {"x": FloatDistribution(0, 8)})

    def test_encode(self) -> None:
        encoding = Encoding(
            {
                "c": CategoricalDistribution(["a", "b", "c"]),
                "log": FloatDistribution(1e-2, 1, log=True),
                "x": FloatDistribution(0, 10),
            }
        )
        row = encoding.encode({"c": "b", "log": 0.1, "x": 2.5})
        np.testing.assert_allclose(row, [0, 1, 0, 0.5, 0.25])

    def test_encode_parameter_not_sampled(self) -> None:
        encoding = Encoding(
            {"c": CategoricalDistribution(["a", "b"]), "x": FloatDistribution(0, 10)}
        )
        np.testing.assert_allclose(encoding.encode({}), [0, 0, 0.5])

    def test_completed_skips_unusable_trials(self) -> None:
        distributions: dict[str, BaseDistribution] = {"x": FloatDistribution(0, 1)}
        usable = create_trial(value=1.0, params={"x": 0.5}, distributions=distributions)
        infinite = create_trial(value=math.inf, params={"x": 0.5}, distributions=distributions)
        failed = create_trial(
            state=TrialState.FAIL, params={"x": 0.5}, distributions=distributions
        )
        two_objectives = create_trial(
            values=[1.0, 2.0], params={"x": 0.5}, distributions=distributions
        )
        self.assertEqual(completed([usable, infinite, failed, two_objectives]), [usable])


class SurrogateTestCase(TestCase):
    def test_optimum_is_near_the_minimum_of_the_bowl(self) -> None:
        trials = _bowl_trials()
        surrogate = fit_surrogate(trials, StudyDirection.MINIMIZE)
        optimum = find_optimum(surrogate, trials)
        self.assertAlmostEqual(optimum.params["x"], 2.0, delta=0.5)
        self.assertAlmostEqual(math.log10(optimum.params["lr"]), -2.0, delta=0.5)
        self.assertIsInstance(optimum.params["unused"], int)
        # The expected objective at the optimum is the bottom of the bowl, which is 0.
        self.assertAlmostEqual(optimum.estimate.mean, 0.0, delta=0.5)
        self.assertGreater(surrogate.noise_sd(), 0.0)

    def test_maximize_finds_the_top(self) -> None:
        trials = _bowl_trials()
        for trial in trials:
            assert trial.values is not None
            trial.values = [-trial.values[0]]
        surrogate = fit_surrogate(trials, StudyDirection.MAXIMIZE)
        optimum = find_optimum(surrogate, trials)
        self.assertAlmostEqual(optimum.params["x"], 2.0, delta=0.5)

    def test_search_starts_where_the_trials_are(self) -> None:
        trials = _patch_trials()
        surrogate = _short_ranged_surrogate(trials)
        expected_of_best_trial = surrogate.estimate(min(trials, key=_value).params).mean
        optimum = find_optimum(surrogate, trials)
        self.assertAlmostEqual(optimum.params["x"], 0.303, delta=0.002)
        self.assertAlmostEqual(optimum.params["y"], 0.703, delta=0.002)
        self.assertLessEqual(optimum.estimate.mean, expected_of_best_trial)
        # No random start of the search is on the patch, and off it the expectation is flat: from
        # those starts alone the search ends on a point that the surrogate expects less of than
        # of the trials.
        no_trials = np.zeros((0, 2))
        with mock.patch.object(_gp_profile, "_sampled", return_value=no_trials):
            lost = find_optimum(surrogate, trials)
        self.assertGreater(lost.estimate.mean, expected_of_best_trial + 0.1)

    def test_cautious_optimum_keeps_to_where_the_trials_are(self) -> None:
        trials = _half_seen_trials()
        surrogate = fit_surrogate(trials, StudyDirection.MINIMIZE)
        expected = find_optimum(surrogate, trials)
        cautious = find_optimum(surrogate, trials, quantile=0.9)
        self.assertEqual((expected.quantile, cautious.quantile), (0.5, 0.9))
        # The expectation's argmin follows the trend out of the trials; the 90% quantile's stops
        # where the doubt grows.
        self.assertTrue(0.5 < cautious.params["x"] < expected.params["x"])
        self.assertLess(cautious.estimate.sd, expected.estimate.sd)
        self.assertLessEqual(expected.estimate.mean, cautious.estimate.mean)
        self.assertLess(cautious.estimate.quantile(0.9), expected.estimate.quantile(0.9))

    def test_optimum_of_each_quantile_is_the_best_of_its_own_quantile(self) -> None:
        trials = _half_seen_trials()
        surrogate = fit_surrogate(trials, StudyDirection.MINIMIZE)
        optima = {q: find_optimum(surrogate, trials, q) for q in QUANTILES}
        for q, optimum in optima.items():
            for other in optima.values():
                self.assertLessEqual(
                    optimum.estimate.quantile(q), other.estimate.quantile(q) + 1e-6
                )

    def test_maximized_study_is_cautious_downwards(self) -> None:
        minimized, maximized = _half_seen_trials(sign=1), _half_seen_trials(sign=-1)
        least = find_optimum(
            fit_surrogate(minimized, StudyDirection.MINIMIZE), minimized, quantile=0.9
        )
        most = find_optimum(
            fit_surrogate(maximized, StudyDirection.MAXIMIZE), maximized, quantile=0.1
        )
        for name, value in least.params.items():
            self.assertAlmostEqual(most.params[name], value, delta=1e-3)
        self.assertAlmostEqual(
            most.estimate.quantile(0.1), -least.estimate.quantile(0.9), delta=1e-6
        )

    def test_quantile_is_a_probability(self) -> None:
        trials = _half_seen_trials()
        surrogate = fit_surrogate(trials, StudyDirection.MINIMIZE)
        for quantile in (0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                find_optimum(surrogate, trials, quantile)

    def test_profiles(self) -> None:
        result = compute_gp_profiles(_bowl_trials(), StudyDirection.MINIMIZE)
        json.dumps(result, allow_nan=False)  # Everything is JSON serializable and finite.

        self.assertEqual(result["n_completed_trials"], 60)
        self.assertEqual(result["quantile_levels"], list(QUANTILES))
        self.assertEqual(result["optimum_quantile"], 0.5)
        # The trials all sample the same parameters: the study has one branch, with no label.
        branch = _only(result)
        self.assertEqual((branch["label"], branch["overall"], branch["note"]), ("", True, None))
        self.assertEqual(branch["params"], ["lr", "unused", "x"])
        self.assertEqual((branch["n_completed_trials"], branch["n_fitted_trials"]), (60, 60))
        self.assertEqual([p["name"] for p in branch["profiles"]], ["lr", "unused", "x"])
        self.assertEqual([p["name"] for p in branch["optimum"]["params"]], ["lr", "unused", "x"])

        by_name = {p["name"]: p for p in branch["profiles"]}
        x = by_name["x"]
        # An even grid, and the optimum's own value between two of its points.
        grid = [v for v in x["values"] if v != x["optimum_value"]]
        np.testing.assert_allclose(grid, np.linspace(-5, 5, 101), atol=1e-12)
        self.assertEqual(len(x["values"]), 102)
        self.assertEqual(x["values"], sorted(x["values"]))
        self.assertIsNone(x["labels"])
        self.assertEqual(len(x["quantiles"]), len(QUANTILES))
        for lower, upper in zip(x["quantiles"], x["quantiles"][1:]):
            self.assertTrue(all(low <= high for low, high in zip(lower, upper)))
        median = x["quantiles"][2]
        self.assertAlmostEqual(x["values"][int(np.argmin(median))], 2.0, delta=0.5)
        self.assertAlmostEqual(x["optimum_value"], 2.0, delta=0.5)
        # The edge of the range is far worse than the optimum: the profile follows the bowl.
        self.assertGreater(median[0], min(median) + 20)

        # A log parameter is profiled evenly on the log scale.
        lr = [v for v in by_name["lr"]["values"] if v != by_name["lr"]["optimum_value"]]
        self.assertAlmostEqual(lr[50], 1e-2, delta=1e-6)
        # An integer parameter is profiled at the values it can take.
        self.assertEqual(by_name["unused"]["values"], [float(v) for v in range(11)])
        # The objective does not depend on it, so its profile is flat next to the bowl's depth.
        unused_median = by_name["unused"]["quantiles"][2]
        self.assertLess(max(unused_median) - min(unused_median), 1.0)

        self.assertEqual(branch["best_trial"]["number"], min(_bowl_trials(), key=_value).number)
        self.assertEqual(len(branch["best_trial"]["quantiles"]), len(QUANTILES))

    def test_profiles_pass_through_the_optimum(self) -> None:
        for quantile in (0.5, 0.9):
            result = _only(compute_gp_profiles(_bowl_trials(), StudyDirection.MINIMIZE, quantile))
            level = QUANTILES.index(quantile)
            for profile in result["profiles"]:
                at = profile["values"].index(profile["optimum_value"])
                through = [series[at] for series in profile["quantiles"]]
                # The profile's batch of points and the optimum alone round differently, by how
                # much depends on the CPU's BLAS kernels: by 2e-9 on the CI runners.
                np.testing.assert_allclose(through, result["optimum"]["quantiles"], atol=1e-7)
                if profile["name"] != "unused":
                    # The optimum is the lowest point of its quantile along the parameter. An
                    # integer parameter is left out: its optimum is rounded to a value it takes.
                    lowest = min(profile["quantiles"][level])
                    self.assertGreaterEqual(lowest, result["optimum"]["quantiles"][level] - 1e-3)

    def test_profiles_of_a_cautious_quantile(self) -> None:
        trials = _half_seen_trials()
        whole = compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.9)
        json.dumps(whole, allow_nan=False)
        self.assertEqual(whole["optimum_quantile"], 0.9)
        expected = _only(compute_gp_profiles(trials, StudyDirection.MINIMIZE))
        cautious = _only(whole)
        # Each optimum is the best of its own quantile.
        self.assertLess(cautious["optimum"]["quantiles"][4], expected["optimum"]["quantiles"][4])
        self.assertLess(expected["optimum"]["quantiles"][2], cautious["optimum"]["quantiles"][2])
        x = {p["name"]: p for p in cautious["profiles"]}["x"]
        self.assertTrue(0.5 < x["optimum_value"] < 1.0)
        # The fit does not depend on the quantile.
        for key in ("n_completed_trials", "n_fitted_trials", "nu", "noise_sd", "best_trial"):
            self.assertEqual(cautious[key], expected[key])
        self.assertEqual(expected["log_marginal_likelihood"], cautious["log_marginal_likelihood"])

    def test_quantile_that_the_profiles_do_not_draw(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "one of the quantiles 0.1, 0.25, 0.5, 0.75, 0.9, not of 0.3"
        ):
            compute_gp_profiles(_bowl_trials(20), StudyDirection.MINIMIZE, 0.3)

    def test_too_few_trials(self) -> None:
        with self.assertRaisesRegex(ValueError, f"needs {MIN_FIT_TRIALS} completed trials"):
            compute_gp_profiles(_bowl_trials(MIN_FIT_TRIALS - 1), StudyDirection.MINIMIZE)

    def test_cache_refits_only_when_trials_change(self) -> None:
        now = 0.0
        cache = GPProfileCache(clock=lambda: now)
        trials = _bowl_trials(20)
        first = cache.get(1, trials, StudyDirection.MINIMIZE)
        self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE), first)
        more = _bowl_trials(21)
        second = cache.get(1, more, StudyDirection.MINIMIZE)
        self.assertIsNot(second, first)
        self.assertEqual(second["n_completed_trials"], 21)

    def test_cache_pauses_refits_in_proportion_to_the_fit_duration(self) -> None:
        ticks = iter([0.0, 3.0])  # The first fit starts at 0 and takes 3 seconds.
        now = 3.0

        def clock() -> float:
            return next(ticks, now)

        cache = GPProfileCache(clock=clock)
        first = cache.get(1, _bowl_trials(20), StudyDirection.MINIMIZE)
        more = _bowl_trials(21)
        now = 3.0 + REFIT_PAUSE_FACTOR * 3.0 - 0.1
        self.assertIs(cache.get(1, more, StudyDirection.MINIMIZE), first)
        now = 3.0 + REFIT_PAUSE_FACTOR * 3.0 + 0.1
        second = cache.get(1, more, StudyDirection.MINIMIZE)
        self.assertEqual(second["n_completed_trials"], 21)
        # Another study is not held back by this one's pause.
        self.assertEqual(cache.get(2, more, StudyDirection.MINIMIZE)["n_completed_trials"], 21)

    def test_cache_fits_a_study_once_for_all_quantiles(self) -> None:
        cache = GPProfileCache(clock=lambda: 0.0)
        trials = _bowl_trials(20)
        with mock.patch.object(
            _gp_profile, "fit_surrogate", wraps=_gp_profile.fit_surrogate
        ) as fit_surrogate_calls:
            expected = cache.get(1, trials, StudyDirection.MINIMIZE)
            cautious = cache.get(1, trials, StudyDirection.MINIMIZE, 0.9)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE, 0.9), cautious)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE), expected)
        self.assertEqual(fit_surrogate_calls.call_count, 1)
        self.assertEqual((expected["optimum_quantile"], cautious["optimum_quantile"]), (0.5, 0.9))

    def test_cache_gives_another_quantile_of_the_last_fit_during_the_pause(self) -> None:
        ticks = iter([0.0, 3.0])  # The fit starts at 0 and takes 3 seconds.
        now = 3.0

        def clock() -> float:
            return next(ticks, now)

        cache = GPProfileCache(clock=clock)
        cache.get(1, _bowl_trials(20), StudyDirection.MINIMIZE)
        now = 3.0 + REFIT_PAUSE_FACTOR * 3.0 - 0.1
        cautious = cache.get(1, _bowl_trials(21), StudyDirection.MINIMIZE, 0.9)
        self.assertEqual((cautious["n_completed_trials"], cautious["optimum_quantile"]), (20, 0.9))

    def test_cache_does_not_fit_for_a_quantile_that_is_not_drawn(self) -> None:
        cache = GPProfileCache()
        with mock.patch.object(_gp_profile, "fit_surrogate") as fit_surrogate_calls:
            with self.assertRaisesRegex(ValueError, "one of the quantiles"):
                cache.get(1, _bowl_trials(20), StudyDirection.MINIMIZE, 0.3)
        fit_surrogate_calls.assert_not_called()

    def test_optimum_keeps_to_a_range(self) -> None:
        # The bowl is lowest at x=2: with x at least 3, the best point is on that edge.
        trials = _bowl_trials()
        conditions = (RangeCondition("x", 3.0, None),)
        result = compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.5, conditions)
        json.dumps(result, allow_nan=False)
        branch = _only(result)
        optimum = {p["name"]: float(p["value"]) for p in branch["optimum"]["params"]}
        self.assertAlmostEqual(optimum["x"], 3.0, delta=0.05)
        self.assertAlmostEqual(math.log10(optimum["lr"]), -2, delta=0.5)

        by_name = {p["name"]: p for p in branch["profiles"]}
        x = by_name["x"]
        self.assertAlmostEqual(min(x["values"]), 3.0, places=9)
        self.assertAlmostEqual(max(x["values"]), 5.0, places=9)
        self.assertIn(x["optimum_value"], x["values"])
        # The other parameters keep their whole range, through the optimum in the range.
        self.assertAlmostEqual(min(by_name["lr"]["values"]), 1e-4, places=9)
        self.assertAlmostEqual(max(by_name["lr"]["values"]), 1.0, places=9)

        kept = [t for t in trials if t.params["x"] >= 3]
        self.assertEqual(result["n_completed_trials"], len(trials))
        self.assertEqual(result["n_conditioned_trials"], len(kept))
        self.assertEqual(branch["n_conditioned_trials"], len(kept))
        self.assertEqual(branch["best_trial"]["number"], min(kept, key=_value).number)
        self.assertEqual(
            result["conditions"], [{"kind": "range", "name": "x", "low": 3.0, "high": None}]
        )

    def test_optimum_keeps_to_the_chosen_categories(self) -> None:
        trials = _kind_trials()
        whole = _only(compute_gp_profiles(trials, StudyDirection.MINIMIZE))
        self.assertEqual(_optimum_params(whole)["kind"], "bar")
        conditions = (ChoicesCondition("kind", ("baz", "foo")),)
        result = _only(compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.5, conditions))
        # The best values are those of "bar", and no trial took "baz".
        self.assertEqual(_optimum_params(result)["kind"], "foo")
        kind = {p["name"]: p for p in result["profiles"]}["kind"]
        self.assertEqual(kind["labels"], ["foo"])
        self.assertEqual(kind["values"], [0.0])
        self.assertEqual(kind["optimum_value"], 0.0)

    def test_choices_are_those_that_the_trials_took(self) -> None:
        trials = _kind_trials()
        result = _only(compute_gp_profiles(trials, StudyDirection.MINIMIZE))
        kind = {p["name"]: p for p in result["profiles"]}["kind"]
        # "baz" is a choice that no trial took: the fit knows nothing of it.
        self.assertEqual(kind["labels"], ["foo", "bar"])
        with self.assertRaisesRegex(ValueError, "No completed trial takes a chosen value of kind"):
            conditions = (ChoicesCondition("kind", ("baz",)),)
            compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.5, conditions)

    def test_integer_parameter_keeps_to_the_values_in_its_range(self) -> None:
        conditions = (RangeCondition("unused", 2.5, 7.5),)
        result = _only(
            compute_gp_profiles(_bowl_trials(), StudyDirection.MINIMIZE, 0.5, conditions)
        )
        unused = {p["name"]: p for p in result["profiles"]}["unused"]
        self.assertEqual(unused["values"], [3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertIn(int(_optimum_params(result)["unused"]), range(3, 8))

    def test_conditions_that_no_trial_satisfies(self) -> None:
        # The trials have x below 0.5.
        trials = _half_seen_trials()
        conditions = (RangeCondition("x", 0.6, None),)
        result = compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.9, conditions)
        self.assertEqual(result["n_conditioned_trials"], 0)
        self.assertIsNone(_only(result)["best_trial"])
        x = {p["name"]: p for p in _only(result)["profiles"]}["x"]
        self.assertGreaterEqual(min(x["values"]), 0.6)
        self.assertGreaterEqual(x["optimum_value"], 0.6)

    def test_conditions_without_a_restriction_change_nothing(self) -> None:
        fit = fit_study(_bowl_trials(), StudyDirection.MINIMIZE)
        whole = gp_profiles(fit, 0.9)
        # Every trial sampled x, so an open range keeps them all.
        open_range = gp_profiles(fit, 0.9, (RangeCondition("x", None, None),))
        for key in ("branches", "n_completed_trials"):
            self.assertEqual(open_range[key], whole[key])
        self.assertEqual(whole["conditions"], [])
        self.assertEqual(whole["n_conditioned_trials"], whole["n_completed_trials"])

    def test_conditions_that_leave_no_point(self) -> None:
        fit = fit_study(_bowl_trials(20), StudyDirection.MINIMIZE)
        for conditions, message in (
            ((RangeCondition("x", 6.0, None),), "No value of x that the study samples"),
            ((RangeCondition("x", 2.0, 1.0),), "No value of x that the study samples"),
            ((RangeCondition("unused", 2.2, 2.8),), "No value of unused that the study samples"),
            ((ChoicesCondition("x", ("1.0",)),), "x is numeric: its condition is a range"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                gp_profiles(fit, 0.5, conditions)
        switch = fit_study(_switch_trials(), StudyDirection.MINIMIZE)
        with self.assertRaisesRegex(ValueError, "No value of model is chosen"):
            gp_profiles(switch, 0.5, (ChoicesCondition("model", ()),))
        with self.assertRaisesRegex(ValueError, "model is categorical"):
            gp_profiles(switch, 0.5, (RangeCondition("model", 0.0, 1.0),))

    def test_satisfies_as_the_page_does(self) -> None:
        trial = create_trial(
            value=1.0,
            params={"x": 2.0, "kind": "foo", "flag": True},
            distributions={
                "x": FloatDistribution(0, 10),
                "kind": CategoricalDistribution(["foo", "bar"]),
                "flag": CategoricalDistribution([True, False]),
            },
        )
        # Both bounds are included, and a bound that is None is open.
        self.assertTrue(satisfies(trial, RangeCondition("x", 2.0, 2.0)))
        self.assertTrue(satisfies(trial, RangeCondition("x", None, None)))
        self.assertFalse(satisfies(trial, RangeCondition("x", None, 1.9)))
        self.assertFalse(satisfies(trial, RangeCondition("x", 2.1, None)))
        # A trial that did not sample the parameter does not satisfy a condition on it.
        self.assertFalse(satisfies(trial, RangeCondition("y", None, None)))
        self.assertTrue(satisfies(trial, ChoicesCondition("kind", ("bar", "foo"))))
        self.assertFalse(satisfies(trial, ChoicesCondition("kind", ())))
        # A choice is written as Python writes it, which is how the page gets it.
        self.assertTrue(satisfies(trial, ChoicesCondition("flag", ("True",))))

    def test_parse_conditions(self) -> None:
        parsed = parse_conditions(
            [
                {"kind": "range", "name": "x", "low": 1, "high": None},
                {"kind": "choices", "name": "kind", "values": ["foo", "bar", "foo"]},
            ]
        )
        self.assertEqual(
            parsed,
            (ChoicesCondition("kind", ("bar", "foo")), RangeCondition("x", 1.0, None)),
        )
        for malformed, message in (
            ({}, "a list"),
            ([{"kind": "range"}], "`name`"),
            ([{"kind": "range", "name": "x", "low": "1"}], "numbers or null"),
            ([{"kind": "range", "name": "x", "high": True}], "numbers or null"),
            ([{"kind": "choices", "name": "kind", "values": [1]}], "list of strings"),
            ([{"kind": "between", "name": "x"}], "`range` or `choices`"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                parse_conditions(malformed)

    def test_cache_fits_a_study_once_for_all_conditions(self) -> None:
        cache = GPProfileCache(clock=lambda: 0.0)
        trials = _bowl_trials(20)
        conditions = (RangeCondition("x", 3.0, None),)
        with mock.patch.object(
            _gp_profile, "fit_surrogate", wraps=_gp_profile.fit_surrogate
        ) as fit_surrogate_calls:
            whole = cache.get(1, trials, StudyDirection.MINIMIZE)
            trimmed = cache.get(1, trials, StudyDirection.MINIMIZE, 0.5, conditions)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE, 0.5, conditions), trimmed)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE), whole)
            with self.assertRaisesRegex(ValueError, "No value of x"):
                cache.get(1, trials, StudyDirection.MINIMIZE, 0.5, (RangeCondition("x", 6, None),))
        self.assertEqual(fit_surrogate_calls.call_count, 1)
        self.assertNotEqual(_only(trimmed)["optimum"], _only(whole)["optimum"])

    def test_cache_keeps_the_latest_results_of_a_fit(self) -> None:
        cache = GPProfileCache(clock=lambda: 0.0)
        trials = _bowl_trials(20)
        with mock.patch.object(_gp_profile, "RESULTS_PER_FIT", 2):
            first = cache.get(1, trials, StudyDirection.MINIMIZE, 0.1)
            median = cache.get(1, trials, StudyDirection.MINIMIZE, 0.5)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE, 0.1), first)
            cache.get(1, trials, StudyDirection.MINIMIZE, 0.9)
            self.assertIs(cache.get(1, trials, StudyDirection.MINIMIZE, 0.1), first)
            # The median's were the least recently used, so they are computed again.
            again = cache.get(1, trials, StudyDirection.MINIMIZE, 0.5)
            self.assertIsNot(again, median)
            self.assertEqual(again, median)


class BranchTestCase(TestCase):
    def test_branches_are_the_trials_with_the_same_parameters(self) -> None:
        linear, tree = branches(_switch_trials())
        self.assertEqual((linear.label, tree.label), ("model = linear", "model = tree"))
        self.assertEqual((len(linear.trials), len(tree.trials)), (30, 30))
        self.assertEqual((linear.fixed, tree.fixed), ({"model": "linear"}, {"model": "tree"}))
        self.assertEqual((list(linear.space), list(tree.space)), ([], ["depth"]))
        # A study whose trials all sample the same parameters has one branch, with no label.
        (bowl,) = branches(_bowl_trials())
        self.assertEqual((bowl.label, bowl.fixed), ("", {}))
        self.assertEqual(list(bowl.space), ["lr", "unused", "x"])

    def test_labels(self) -> None:
        layers: BaseDistribution = IntDistribution(1, 2)
        units: BaseDistribution = IntDistribution(4, 64)
        shallow = ({"n_layers": 1, "units_0": 8}, {"n_layers": layers, "units_0": units})
        deep = (
            {"n_layers": 2, "units_0": 8, "units_1": 16},
            {"n_layers": layers, "units_0": units, "units_1": units},
        )
        # A numeric parameter that is fixed at another value in each branch tells them apart.
        self.assertEqual(
            [b.label for b in branches(_trials_with(shallow, deep, shallow, deep))],
            ["n_layers = 1", "n_layers = 2"],
        )
        # Several choices can share a branch.
        algorithm: BaseDistribution = CategoricalDistribution(["a", "b", "c"])
        rate: BaseDistribution = FloatDistribution(0, 1)
        plain = [({"algorithm": choice}, {"algorithm": algorithm}) for choice in "ab"]
        tuned = ({"algorithm": "c", "rate": 0.5}, {"algorithm": algorithm, "rate": rate})
        self.assertEqual(
            [b.label for b in branches(_trials_with(*plain, tuned))],
            ["algorithm = a or b", "algorithm = c"],
        )
        # Without a value that tells the branches apart, their parameters do.
        x: BaseDistribution = FloatDistribution(0, 1)
        before, after = ({"x": 0.1}, {"x": x}), ({"x": 0.2, "extra": 0.5}, {"x": x, "extra": x})
        later = ({"x": 0.3, "extra": 0.7}, {"x": x, "extra": x})
        self.assertEqual(
            [b.label for b in branches(_trials_with(before, after, later))],
            ["without extra", "with extra"],
        )

    def test_each_branch_has_a_fit_and_an_optimum_of_its_own(self) -> None:
        trials = _method_trials()
        result = compute_gp_profiles(trials, StudyDirection.MINIMIZE)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["n_completed_trials"], 90)
        alpha, power = result["branches"]
        self.assertEqual((alpha["label"], power["label"]), ("method = alpha", "method = power"))
        self.assertEqual((alpha["overall"], power["overall"]), (True, False))
        self.assertEqual(alpha["params"], ["gain", "method", "window"])
        self.assertEqual(power["params"], ["exponent", "method", "window"])
        self.assertEqual((alpha["n_fitted_trials"], power["n_fitted_trials"]), (60, 30))

        # An optimum has the parameters of its branch, and the level of its branch.
        best_of_alpha, best_of_power = _optimum_params(alpha), _optimum_params(power)
        self.assertEqual(list(best_of_alpha), ["gain", "method", "window"])
        self.assertEqual(list(best_of_power), ["exponent", "method", "window"])
        self.assertAlmostEqual(float(best_of_alpha["gain"]), 0.3, delta=0.1)
        self.assertAlmostEqual(float(best_of_power["exponent"]), 1.0, delta=0.5)
        self.assertAlmostEqual(float(best_of_power["window"]), 0.2, delta=0.1)
        self.assertAlmostEqual(alpha["optimum"]["quantiles"][2], 0.0, delta=0.3)
        self.assertAlmostEqual(power["optimum"]["quantiles"][2], 2.0, delta=0.3)

        # A parameter is profiled in the branches that sample it. The profile of "exponent" keeps
        # to the values of "power", which are 2 and more: it does not show the level of "alpha".
        self.assertEqual([p["name"] for p in alpha["profiles"]], ["gain", "method", "window"])
        of_power = {p["name"]: p for p in power["profiles"]}
        self.assertEqual(list(of_power), ["exponent", "method", "window"])
        self.assertGreater(min(of_power["exponent"]["quantiles"][2]), 1.5)
        # A parameter with one value in the branch is drawn at it, with the optimum's estimate.
        method = of_power["method"]
        self.assertEqual((method["labels"], method["values"]), (["power"], [1.0]))
        self.assertEqual(method["optimum_value"], 1.0)
        self.assertEqual([q[0] for q in method["quantiles"]], power["optimum"]["quantiles"])

        # The best trial of a branch is the best of its own.
        own = [t for t in trials if t.params["method"] == "power"]
        self.assertEqual(power["best_trial"]["number"], min(own, key=_value).number)

    def test_condition_on_the_value_of_a_branch_leaves_the_others_out(self) -> None:
        conditions = (ChoicesCondition("method", ("power",)),)
        result = compute_gp_profiles(_method_trials(), StudyDirection.MINIMIZE, 0.5, conditions)
        alpha, power = result["branches"]
        self.assertEqual(result["n_conditioned_trials"], 30)
        self.assertEqual((alpha["n_conditioned_trials"], power["n_conditioned_trials"]), (0, 30))
        self.assertEqual(
            (alpha["optimum"], alpha["profiles"], alpha["best_trial"]), (None, [], None)
        )
        self.assertEqual(alpha["note"], "Its trials have method = alpha.")
        # The branch keeps its fit: it is the conditions that leave it out.
        self.assertEqual(alpha["n_fitted_trials"], 60)
        self.assertEqual((alpha["overall"], power["overall"]), (False, True))
        self.assertIsNone(power["note"])
        self.assertAlmostEqual(power["optimum"]["quantiles"][2], 2.0, delta=0.3)

    def test_condition_on_a_parameter_leaves_out_the_branches_without_it(self) -> None:
        trials = _method_trials()
        conditions = (RangeCondition("exponent", 2.0, None),)
        result = compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.5, conditions)
        alpha, power = result["branches"]
        self.assertEqual(alpha["note"], "Its trials do not sample exponent.")
        self.assertIsNone(alpha["optimum"])
        self.assertGreaterEqual(float(_optimum_params(power)["exponent"]), 2.0)
        self.assertTrue(power["overall"])
        with self.assertRaisesRegex(
            ValueError,
            "No branch of the study has an optimum. "
            "method = alpha: Its trials do not sample exponent. "
            "method = power: No value of exponent that the study samples satisfies",
        ):
            conditions = (RangeCondition("exponent", 4.0, None),)
            compute_gp_profiles(trials, StudyDirection.MINIMIZE, 0.5, conditions)

    def test_branch_with_too_few_trials_has_no_fit(self) -> None:
        few = MIN_FIT_TRIALS - 1
        result = compute_gp_profiles(_method_trials(n_power=few), StudyDirection.MINIMIZE)
        alpha, power = result["branches"]
        self.assertEqual(result["n_completed_trials"], 60 + few)
        self.assertEqual((power["n_completed_trials"], power["n_fitted_trials"]), (few, 0))
        self.assertEqual(
            (power["optimum"], power["profiles"], power["best_trial"]), (None, [], None)
        )
        self.assertEqual((power["nu"], power["noise_sd"]), (None, None))
        self.assertEqual(
            power["note"],
            f"The Gaussian process needs {MIN_FIT_TRIALS} completed trials, "
            f"this branch has {few}.",
        )
        self.assertTrue(alpha["overall"])
        with self.assertRaisesRegex(
            ValueError,
            f"needs {MIN_FIT_TRIALS} completed trials that sample the same parameters: "
            f"the largest such set of this study has {few}",
        ):
            compute_gp_profiles(_method_trials(few, few - 1), StudyDirection.MINIMIZE)

    def test_branch_without_a_parameter_that_varies_has_the_mean_of_its_values(self) -> None:
        trials = _switch_trials()
        result = compute_gp_profiles(trials, StudyDirection.MINIMIZE)
        json.dumps(result, allow_nan=False)
        linear, tree = result["branches"]
        values = [_value(t) for t in trials if t.params["model"] == "linear"]
        self.assertEqual(_optimum_params(linear), {"model": "linear"})
        self.assertEqual((linear["nu"], linear["log_marginal_likelihood"]), (None, None))
        self.assertEqual(linear["n_fitted_trials"], 30)
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
        self.assertAlmostEqual(linear["noise_sd"], sd)
        # The expected objective is the mean of the values, as sure as the mean of 30 values is.
        expected = [mean + NormalDist().inv_cdf(q) * sd / math.sqrt(30) for q in QUANTILES]
        np.testing.assert_allclose(linear["optimum"]["quantiles"], expected)
        np.testing.assert_allclose(linear["best_trial"]["quantiles"], expected)
        self.assertEqual([p["name"] for p in linear["profiles"]], ["model"])

        # The best values are those of "tree", at a depth of 6.
        self.assertEqual((linear["overall"], tree["overall"]), (False, True))
        self.assertEqual(_optimum_params(tree)["model"], "tree")
        self.assertAlmostEqual(float(_optimum_params(tree)["depth"]), 6, delta=1)
        depth = {p["name"]: p for p in tree["profiles"]}["depth"]
        self.assertEqual(depth["values"], [float(v) for v in range(1, 10)])

    def test_overall_optimum_is_the_best_of_the_quantile(self) -> None:
        # Of a maximized study, the best branch is the one with the highest values.
        trials = [
            create_trial(value=-_value(t), params=t.params, distributions=t.distributions)
            for t in _method_trials()
        ]
        for number, trial in enumerate(trials):
            trial.number = number
        alpha, power = compute_gp_profiles(trials, StudyDirection.MAXIMIZE, 0.1)["branches"]
        self.assertEqual((alpha["overall"], power["overall"]), (True, False))
        self.assertGreater(alpha["optimum"]["quantiles"][0], power["optimum"]["quantiles"][0])

    def test_cache_fits_each_branch_once(self) -> None:
        cache = GPProfileCache(clock=lambda: 0.0)
        trials = _method_trials()
        conditions = (ChoicesCondition("method", ("power",)),)
        with mock.patch.object(
            _gp_profile, "fit_surrogate", wraps=_gp_profile.fit_surrogate
        ) as fit_surrogate_calls:
            whole = cache.get(1, trials, StudyDirection.MINIMIZE)
            under = cache.get(1, trials, StudyDirection.MINIMIZE, 0.9, conditions)
        self.assertEqual(fit_surrogate_calls.call_count, 2)
        self.assertEqual([b["optimum"] is None for b in whole["branches"]], [False, False])
        self.assertEqual([b["optimum"] is None for b in under["branches"]], [True, False])


def _value(trial: FrozenTrial) -> float:
    assert trial.values is not None
    return trial.values[0]


def _only(result: dict[str, Any]) -> dict[str, Any]:
    """The one branch of a study whose trials all sample the same parameters."""
    (branch,) = result["branches"]
    return branch


def _optimum_params(branch: dict[str, Any]) -> dict[str, str]:
    return {p["name"]: p["value"] for p in branch["optimum"]["params"]}


class GPProfileAPITestCase(TestCase):
    def _storage_with(
        self, trials: list[FrozenTrial], n_objectives: int = 1
    ) -> optuna.storages.InMemoryStorage:
        storage = optuna.storages.InMemoryStorage()
        study = optuna.create_study(storage=storage, directions=["minimize"] * n_objectives)
        study.add_trials(trials)
        return storage

    def test_meta_reports_availability(self) -> None:
        app = create_app(optuna.storages.InMemoryStorage())
        status, _, body = send_request(app, "/api/meta", "GET")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["gp_is_available"])
        self.assertEqual(json.loads(body)["gp_quantile_levels"], list(QUANTILES))

    def test_get_gp_profiles(self) -> None:
        storage = self._storage_with(_bowl_trials(30))
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        status, _, body = send_request(
            app,
            f"/api/studies/{study_id}/gp_profiles",
            "GET",
            content_type="application/json",
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["n_completed_trials"], 30)
        self.assertEqual(payload["optimum_quantile"], 0.5)
        (branch,) = payload["branches"]
        self.assertEqual([p["name"] for p in branch["profiles"]], ["lr", "unused", "x"])

    def test_get_gp_profiles_of_a_quantile(self) -> None:
        storage = self._storage_with(_bowl_trials(30))
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        path = f"/api/studies/{study_id}/gp_profiles"
        status, _, body = send_request(app, path, "GET", queries={"quantile": "0.9"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["optimum_quantile"], 0.9)

        status, _, body = send_request(app, path, "GET", queries={"quantile": "0.3"})
        self.assertEqual(status, 400)
        self.assertIn("one of the quantiles 0.1, 0.25, 0.5, 0.75, 0.9", json.loads(body)["reason"])

        status, _, body = send_request(app, path, "GET", queries={"quantile": "high"})
        self.assertEqual(status, 400)
        self.assertIn("`quantile` should be a number", json.loads(body)["reason"])

    def test_get_gp_profiles_under_conditions(self) -> None:
        storage = self._storage_with(_bowl_trials(30))
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        path = f"/api/studies/{study_id}/gp_profiles"
        conditions = json.dumps([{"kind": "range", "name": "x", "low": 3, "high": None}])
        status, _, body = send_request(
            app, path, "GET", queries={"quantile": "0.9", "conditions": conditions}
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(
            payload["conditions"], [{"kind": "range", "name": "x", "low": 3.0, "high": None}]
        )
        x = {p["name"]: p for p in _only(payload)["profiles"]}["x"]
        self.assertGreaterEqual(min(x["values"]), 3.0)

        for malformed, message in (
            ("[", "`conditions`: Expecting value"),
            (json.dumps({"x": 3}), "`conditions`: The conditions are a list"),
            (
                json.dumps([{"kind": "range", "name": "x", "low": 6, "high": None}]),
                "No value of x that the study samples satisfies the conditions",
            ),
        ):
            status, _, body = send_request(app, path, "GET", queries={"conditions": malformed})
            self.assertEqual(status, 400)
            self.assertIn(message, json.loads(body)["reason"])

    def test_get_gp_profiles_of_a_study_with_branches(self) -> None:
        storage = self._storage_with(_method_trials())
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        path = f"/api/studies/{study_id}/gp_profiles"
        status, _, body = send_request(app, path, "GET")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(
            [(b["label"], b["overall"]) for b in payload["branches"]],
            [("method = alpha", True), ("method = power", False)],
        )
        conditions = json.dumps([{"kind": "choices", "name": "method", "values": ["power"]}])
        status, _, body = send_request(app, path, "GET", queries={"conditions": conditions})
        self.assertEqual(status, 200)
        alpha, power = json.loads(body)["branches"]
        self.assertEqual(
            (alpha["optimum"], alpha["note"]), (None, "Its trials have method = alpha.")
        )
        self.assertTrue(power["overall"])

    def test_get_gp_profiles_with_too_few_trials(self) -> None:
        storage = self._storage_with(_bowl_trials(3))
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        status, _, body = send_request(app, f"/api/studies/{study_id}/gp_profiles", "GET")
        self.assertEqual(status, 400)
        self.assertIn("completed trials", json.loads(body)["reason"])

    def test_get_gp_profiles_of_multi_objective_study(self) -> None:
        distributions: dict[str, BaseDistribution] = {"x": FloatDistribution(0, 1)}
        trials = [
            create_trial(values=[i, -i], params={"x": i / 20}, distributions=distributions)
            for i in range(20)
        ]
        storage = self._storage_with(trials, n_objectives=2)
        study_id = storage.get_all_studies()[0]._study_id
        app = create_app(storage)
        status, _, body = send_request(app, f"/api/studies/{study_id}/gp_profiles", "GET")
        self.assertEqual(status, 400)
        self.assertIn("single-objective", json.loads(body)["reason"])

    def test_get_gp_profiles_of_unknown_study(self) -> None:
        app = create_app(optuna.storages.InMemoryStorage())
        status, _, _ = send_request(app, "/api/studies/42/gp_profiles", "GET")
        self.assertEqual(status, 404)


def _study_of(
    trials: list[FrozenTrial], direction: StudyDirection = StudyDirection.MINIMIZE
) -> optuna.Study:
    study = optuna.create_study(direction=direction)
    study.add_trials(trials)
    return study


class GPOptimumTestCase(TestCase):
    def test_is_the_optimum_that_the_slice_plot_shows(self) -> None:
        study = _study_of(_bowl_trials())
        for quantile in (0.5, 0.9):
            optimum = gp_optimum(study, quantile)
            shown = _only(compute_gp_profiles(study.trials, StudyDirection.MINIMIZE, quantile))
            self.assertEqual(
                {name: str(value) for name, value in optimum.params.items()},
                {p["name"]: p["value"] for p in shown["optimum"]["params"]},
            )
            level = QUANTILES.index(quantile)
            self.assertAlmostEqual(optimum.value, shown["optimum"]["quantiles"][level])
            self.assertEqual(optimum.quantile, quantile)
            self.assertEqual(optimum.n_fitted_trials, shown["n_fitted_trials"])

    def test_reads_as_the_best_trial_does(self) -> None:
        study = _study_of(_bowl_trials())
        optimum = gp_optimum(study)
        self.assertEqual(set(optimum.params), set(study.best_params))
        self.assertIsInstance(optimum.params["unused"], int)
        self.assertAlmostEqual(optimum.params["x"], 2, delta=0.5)
        self.assertAlmostEqual(math.log10(optimum.params["lr"]), -2, delta=0.5)
        # Without a quantile, the median: the expected objective itself.
        self.assertEqual(optimum.quantile, 0.5)
        self.assertAlmostEqual(optimum.value, optimum.mean)

    def test_any_quantile(self) -> None:
        optimum = gp_optimum(_study_of(_bowl_trials()), 0.8)
        self.assertGreater(optimum.sd, 0)
        self.assertAlmostEqual(
            optimum.value, optimum.mean + NormalDist().inv_cdf(0.8) * optimum.sd
        )

    def test_maximized_study(self) -> None:
        trials = [
            create_trial(value=-_value(t), params=t.params, distributions=t.distributions)
            for t in _bowl_trials()
        ]
        optimum = gp_optimum(_study_of(trials, StudyDirection.MAXIMIZE))
        self.assertAlmostEqual(optimum.params["x"], 2, delta=0.5)
        self.assertAlmostEqual(math.log10(optimum.params["lr"]), -2, delta=0.5)

    def test_categorical_parameter_takes_one_of_its_choices(self) -> None:
        optimum = gp_optimum(_study_of(_switch_trials()))
        self.assertEqual(optimum.params["model"], "tree")
        self.assertIn(optimum.params["depth"], (5, 6, 7))

    def test_optima_of_the_branches(self) -> None:
        study = _study_of(_method_trials())
        best, other = gp_optima(study)
        self.assertEqual((best.branch, other.branch), ("method = alpha", "method = power"))
        self.assertLess(best.value, other.value)
        # Each optimum has the parameters of its own branch, as a trial of the branch has.
        self.assertEqual(set(best.params), {"gain", "method", "window"})
        self.assertEqual(set(other.params), {"exponent", "method", "window"})
        self.assertEqual(other.params["method"], "power")
        self.assertAlmostEqual(other.mean, 2.0, delta=0.3)
        self.assertEqual((best.n_fitted_trials, other.n_fitted_trials), (60, 30))
        # The study's optimum is the best of them.
        self.assertEqual(gp_optimum(study), best)

        # A study of one branch has one optimum, and no branch to name.
        (only,) = gp_optima(_study_of(_bowl_trials()))
        self.assertEqual(only.branch, "")
        self.assertEqual(only, gp_optimum(_study_of(_bowl_trials())))

    def test_optima_of_a_maximized_study_are_the_highest_first(self) -> None:
        trials = [
            create_trial(value=-_value(t), params=t.params, distributions=t.distributions)
            for t in _method_trials()
        ]
        best, other = gp_optima(_study_of(trials, StudyDirection.MAXIMIZE), 0.1)
        self.assertEqual((best.branch, other.branch), ("method = alpha", "method = power"))
        self.assertGreater(best.value, other.value)

    def test_quantile_is_checked_before_the_fit(self) -> None:
        study = _study_of(_bowl_trials())
        with mock.patch.object(_gp_profile, "fit_study") as fit:
            for quantile in (0.0, 1.0, 1.5):
                with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                    gp_optimum(study, quantile)
        fit.assert_not_called()

    def test_studies_without_an_optimum(self) -> None:
        with self.assertRaisesRegex(ValueError, "completed trials"):
            gp_optimum(_study_of(_bowl_trials(MIN_FIT_TRIALS - 1)))
        distributions: dict[str, BaseDistribution] = {"x": FloatDistribution(0, 1)}
        multi = optuna.create_study(directions=["minimize", "minimize"])
        multi.add_trials(
            [
                create_trial(values=[i, -i], params={"x": i / 20}, distributions=distributions)
                for i in range(20)
            ]
        )
        with self.assertRaisesRegex(ValueError, "single objective"):
            gp_optimum(multi)
