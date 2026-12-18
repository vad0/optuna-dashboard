import re

import optuna
from playwright.sync_api import expect
from playwright.sync_api import Locator
from playwright.sync_api import Page
import pytest

from ...test_server import make_test_server


N_TRIALS = 40
N_TRIALS_OF_SMALL_STUDY = 3
# The trials of the "branched" study: every third takes the method "power".
N_TRIALS_OF_ALPHA = 30
N_TRIALS_OF_POWER = 15


def make_test_storage() -> optuna.storages.InMemoryStorage:
    storage = optuna.storages.InMemoryStorage()

    def objective(trial: optuna.Trial) -> float:
        x1 = trial.suggest_float("x1", 0, 10)
        kind = trial.suggest_categorical("kind", ["foo", "bar"])
        return (x1 - 2) ** 2 + (1 if kind == "foo" else 0)

    study = optuna.create_study(
        study_name="single", storage=storage, sampler=optuna.samplers.RandomSampler(seed=0)
    )
    study.optimize(objective, n_trials=N_TRIALS)

    small_study = optuna.create_study(
        study_name="small", storage=storage, sampler=optuna.samplers.RandomSampler(seed=0)
    )
    small_study.optimize(objective, n_trials=N_TRIALS_OF_SMALL_STUDY)

    maximized_study = optuna.create_study(
        study_name="maximized",
        storage=storage,
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )
    maximized_study.optimize(lambda trial: -objective(trial), n_trials=N_TRIALS)

    def branched_objective(trial: optuna.Trial) -> float:
        # Each method has a parameter of its own, and both have the window. The method "alpha"
        # has the lowest values.
        method = trial.suggest_categorical("method", ["alpha", "power"])
        window = trial.suggest_float("window", 0, 1)
        if method == "alpha":
            gain = trial.suggest_float("gain", 0, 1)
            return 10 * (gain - 0.3) ** 2 + 10 * (window - 0.5) ** 2
        exponent = trial.suggest_float("exponent", -3, 3)
        return 2 + (exponent - 1) ** 2 + 10 * (window - 0.2) ** 2

    branched_study = optuna.create_study(
        study_name="branched", storage=storage, sampler=optuna.samplers.RandomSampler(seed=0)
    )
    n_branched = N_TRIALS_OF_ALPHA + N_TRIALS_OF_POWER
    for number in range(n_branched):
        branched_study.enqueue_trial({"method": "power" if number % 3 == 2 else "alpha"})
    branched_study.optimize(branched_objective, n_trials=n_branched)

    return storage


@pytest.fixture
def storage() -> optuna.storages.InMemoryStorage:
    storage = make_test_storage()
    return storage


@pytest.fixture
def server_url(request: pytest.FixtureRequest, storage: optuna.storages.InMemoryStorage) -> str:
    return make_test_server(request, storage)


def open_analytics(
    page: Page, storage: optuna.storages.InMemoryStorage, server_url: str, study_name: str
) -> optuna.Study:
    study = optuna.load_study(study_name=study_name, storage=storage)
    page.goto(f"{server_url}/studies/{study._study_id}/analytics")
    return study


def slice_card(page: Page) -> Locator:
    return page.locator(".MuiCard-root", has=page.locator("#plot-slice"))


def test_condition_parameters_narrow_the_trials(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    study = open_analytics(page, storage, server_url, "single")
    card = page.locator(".MuiCard-root", has_text="Condition parameters")
    points = slice_card(page).locator("#plot-slice .scatterlayer path.point")
    expect(points).to_have_count(N_TRIALS)

    card.get_by_label("Parameters").click()
    page.get_by_role("option", name="x1").click()
    page.keyboard.press("Escape")
    card.get_by_label("max").fill("5")
    kept = [t for t in study.trials if t.params["x1"] <= 5]
    assert 0 < len(kept) < N_TRIALS
    expect(
        card.get_by_text(f"{len(kept)} of {N_TRIALS} trials satisfy the conditions.")
    ).to_be_visible()
    expect(points).to_have_count(len(kept))

    card.get_by_label("Parameters").click()
    page.get_by_role("option", name="kind").click()
    page.keyboard.press("Escape")
    card.get_by_role("button", name="foo").locator("svg").click()
    kept = [t for t in kept if t.params["kind"] == "bar"]
    assert len(kept) > 0
    expect(
        card.get_by_text(f"{len(kept)} of {N_TRIALS} trials satisfy the conditions.")
    ).to_be_visible()
    expect(points).to_have_count(len(kept))

    card.get_by_role("button", name="Clear conditions").click()
    expect(points).to_have_count(N_TRIALS)


def test_gp_confidence_band(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    open_analytics(page, storage, server_url, "single")
    card = slice_card(page)
    legend = card.locator("#plot-slice .legendtext")
    expect(legend).to_have_count(0)

    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param x1").click()
    card.get_by_label("GP confidence band").check()
    expect(legend.filter(has_text="GP median")).to_have_count(1, timeout=60_000)
    expect(legend.filter(has_text="GP 10-90%")).to_have_count(1)
    expect(legend.filter(has_text="GP optimum")).to_have_count(1)
    expect(
        card.get_by_text(f"fitted to {N_TRIALS} of {N_TRIALS} completed trials")
    ).to_be_visible()
    expect(card.get_by_role("cell", name="GP optimum", exact=True).first).to_be_visible()

    # A categorical parameter gets a box per category.
    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param kind").click()
    expect(legend.filter(has_text="GP 10/25/50/75/90%")).to_have_count(1)
    expect(card.locator("#plot-slice .boxlayer path.box")).to_have_count(2)

    card.get_by_label("GP confidence band").uncheck()
    expect(legend).to_have_count(0)


def choose_gp_optimum_of(page: Page, card: Locator, quantile: str) -> None:
    card.get_by_role("combobox", name="GP optimum of").click()
    page.get_by_role("option", name=quantile, exact=True).click()


def test_gp_optimum_of_a_quantile(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    open_analytics(page, storage, server_url, "single")
    card = slice_card(page)
    legend = card.locator("#plot-slice .legendtext")
    upper, lower = re.compile(r"^GP 90%$"), re.compile(r"^GP 10%$")
    # The choice is offered with the band.
    expect(card.get_by_role("combobox", name="GP optimum of")).to_have_count(0)

    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param x1").click()
    card.get_by_label("GP confidence band").check()
    expect(legend.filter(has_text="GP median")).to_have_count(1, timeout=60_000)
    expect(card.get_by_role("combobox", name="GP optimum of")).to_have_text("Median")
    expect(card.get_by_text("the point with the lowest median of the expected")).to_be_visible()
    expect(legend.filter(has_text=upper)).to_have_count(0)

    choose_gp_optimum_of(page, card, "90% quantile")
    expect(legend.filter(has_text=upper)).to_have_count(1, timeout=60_000)
    expect(legend.filter(has_text="GP median")).to_have_count(1)
    expect(
        card.get_by_text("the point with the lowest 90% quantile of the expected")
    ).to_be_visible()
    expect(card.get_by_text("A cautious optimum")).to_be_visible()

    choose_gp_optimum_of(page, card, "10% quantile")
    expect(legend.filter(has_text=lower)).to_have_count(1, timeout=60_000)
    expect(legend.filter(has_text=upper)).to_have_count(0)
    expect(card.get_by_text("An optimistic optimum")).to_be_visible()

    # The browser keeps the choice.
    page.reload()
    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param x1").click()
    expect(legend.filter(has_text=lower)).to_have_count(1, timeout=60_000)
    expect(card.get_by_role("combobox", name="GP optimum of")).to_have_text("10% quantile")


def test_gp_optimum_of_a_quantile_of_a_maximized_study(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    open_analytics(page, storage, server_url, "maximized")
    card = slice_card(page)
    card.get_by_label("GP confidence band").check()
    choose_gp_optimum_of(page, card, "10% quantile")
    # The lower quantiles are the worse side of an objective to maximize.
    expect(
        card.get_by_text("the point with the highest 10% quantile of the expected")
    ).to_be_visible(timeout=60_000)
    expect(card.get_by_text("A cautious optimum")).to_be_visible()
    choose_gp_optimum_of(page, card, "90% quantile")
    expect(card.get_by_text("An optimistic optimum")).to_be_visible()


def test_gp_keeps_to_the_condition_parameters(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    study = open_analytics(page, storage, server_url, "single")
    conditions = page.locator(".MuiCard-root", has_text="Condition parameters")
    conditions.get_by_label("Parameters").click()
    page.get_by_role("option", name="x1").click()
    page.keyboard.press("Escape")
    # The objective is lowest at x1=2: with x1 at least 5, its best point is on that edge.
    conditions.get_by_label("min").fill("5")
    kept = [t for t in study.trials if t.params["x1"] >= 5]
    best = min(kept, key=lambda t: t.values[0])

    card = slice_card(page)
    legend = card.locator("#plot-slice .legendtext")
    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param x1").click()
    card.get_by_label("GP confidence band").check()
    expect(legend.filter(has_text=re.compile(r"^GP optimum 5$"))).to_have_count(1, timeout=60_000)
    expect(card.get_by_role("row", name="x1 5", exact=True)).to_be_visible()
    expect(
        card.get_by_text(f"which {len(kept)} of the {N_TRIALS} completed trials satisfy.")
    ).to_be_visible()
    best_row = card.get_by_role("cell", name=re.compile(rf"^Best trial #{best.number} "))
    expect(best_row).to_be_visible()

    # Without the conditions, the optimum is the whole range's again.
    conditions.get_by_role("button", name="Clear conditions").click()
    expect(legend.filter(has_text=re.compile(r"^GP optimum 5$"))).to_have_count(0, timeout=60_000)
    expect(legend.filter(has_text="GP optimum")).to_have_count(1)
    expect(card.get_by_text("completed trials satisfy.")).to_have_count(0)


def test_gp_fits_each_branch_of_a_study(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    open_analytics(page, storage, server_url, "branched")
    card = slice_card(page)
    legend = card.locator("#plot-slice .legendtext")
    overall, other = re.compile(r"^Overall GP optimum "), re.compile(r"^GP optimum ")

    # Both methods sample the window: each has a band, its own trials and a star at its optimum.
    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param window").click()
    card.get_by_label("GP confidence band").check()
    expect(legend.filter(has_text="GP median")).to_have_count(2, timeout=60_000)
    expect(legend.filter(has_text="Feasible Trial")).to_have_count(2)
    expect(legend.filter(has_text=overall)).to_have_count(1)
    expect(legend.filter(has_text=other)).to_have_count(1)
    expect(card.locator("#plot-slice .scatterlayer path.point")).to_have_count(
        N_TRIALS_OF_ALPHA + N_TRIALS_OF_POWER + 2
    )
    expect(
        card.get_by_text("each set, a branch of the study, has a fit of its own")
    ).to_be_visible()
    # The lowest values are those of "alpha": its optimum is the overall one.
    alpha = card.get_by_role("cell", name=re.compile(r"^★ method = alpha"))
    power = card.get_by_role("cell", name=re.compile(r"^method = power"))
    expect(alpha.first).to_contain_text(
        f"fitted to {N_TRIALS_OF_ALPHA} of {N_TRIALS_OF_ALPHA} completed trials"
    )
    expect(power.first).to_contain_text(
        f"fitted to {N_TRIALS_OF_POWER} of {N_TRIALS_OF_POWER} completed trials"
    )
    # A branch does not have the parameters of the others: "alpha", whose trial is the first,
    # has the first column.
    expect(card.get_by_role("row", name=re.compile(r"^exponent – \S+$"))).to_be_visible()
    expect(card.get_by_role("row", name=re.compile(r"^gain \S+ –$"))).to_be_visible()

    # Only "power" samples the exponent: its band is drawn alone, and a line shows the level of
    # the overall optimum, which has no place along the exponent.
    card.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Param exponent").click()
    expect(legend.filter(has_text="GP median")).to_have_count(1)
    expect(legend.filter(has_text="Feasible Trial")).to_have_count(1)
    expect(legend.filter(has_text=other)).to_have_count(1)
    expect(legend.filter(has_text=overall)).to_have_count(1)
    expect(card.locator("#plot-slice .scatterlayer path.point")).to_have_count(
        N_TRIALS_OF_POWER + 1
    )

    # Under a condition that only "power" satisfies, its optimum is the overall one.
    conditions = page.locator(".MuiCard-root", has_text="Condition parameters")
    conditions.get_by_label("Parameters").click()
    page.get_by_role("option", name="method").click()
    page.keyboard.press("Escape")
    conditions.get_by_role("button", name="alpha").locator("svg").click()
    expect(card.get_by_role("cell", name=re.compile(r"^★ method = power"))).to_be_visible(
        timeout=60_000
    )
    expect(card.get_by_role("cell", name="Its trials have method = alpha.")).to_be_visible()
    expect(legend.filter(has_text=overall)).to_have_count(1)
    expect(legend.filter(has_text=other)).to_have_count(0)
    expect(
        card.get_by_text(
            f"which {N_TRIALS_OF_POWER} of the {N_TRIALS_OF_ALPHA + N_TRIALS_OF_POWER} "
            "completed trials satisfy."
        )
    ).to_be_visible()


def test_gp_confidence_band_needs_enough_trials(
    page: Page,
    storage: optuna.storages.InMemoryStorage,
    server_url: str,
) -> None:
    pytest.importorskip("sklearn")
    open_analytics(page, storage, server_url, "small")
    card = slice_card(page)
    card.get_by_label("GP confidence band").check()
    expect(
        card.get_by_text(
            "The Gaussian process needs 10 completed trials, "
            f"this study has {N_TRIALS_OF_SMALL_STUDY}."
        )
    ).to_be_visible()
    expect(card.locator("#plot-slice .legendtext")).to_have_count(0)
