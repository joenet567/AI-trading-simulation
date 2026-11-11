"""Strategy interface and baselines. Strategies see only the snapshot."""

from __future__ import annotations

from datetime import date

import pytest

from papertrade.config import (
    BuyHoldParams, EqualWeightParams, MomentumParams, RiskConfig, Settings, SnapshotFlags, StrategyConfig,
)  # fmt: skip
from papertrade.features import LastDecision, portfolio_state
from papertrade.strategies import (
    Proposal, ProposalError, build_strategies, strategy_from_description, validate_proposal,
)  # fmt: skip
from papertrade.strategies.baselines import BuyHold, EqualWeight, Momentum, RandomAgent, RandomSeedParams
from tests.helpers import make_snapshot

MON, TUE, WED, FRI = date(2026, 11, 9), date(2026, 11, 10), date(2026, 11, 11), date(2026, 11, 13)
NEXT_MON, NEXT_TUE = date(2026, 11, 16), date(2026, 11, 17)
UNIVERSE = ("AAA", "BBB", "CCC", "SPY")
FLAGS, RISK = SnapshotFlags(), RiskConfig()
HELD = {"AAA": 0.25, "BBB": 0.25, "CCC": 0.25, "SPY": 0.25}


def last(day, weights, capped=False):
    return LastDecision(
        trading_date=day, target_weights=weights, cash_weight=round(1 - sum(weights.values()), 6),
        turnover_capped=capped, interventions=["turnover_cap"] if capped else [],
    )  # fmt: skip


# ------------------------------------------------------------------ proposal


def test_proposal_must_be_weights_plus_cash_summing_to_one():
    Proposal(target_weights={"AAA": 0.6}, cash_weight=0.4)
    for bad in (
        dict(target_weights={"AAA": 0.6}, cash_weight=0.5),  # sums to 1.1
        dict(target_weights={"AAA": 0.6}, cash_weight=0.3),  # sums to 0.9
        dict(target_weights={"AAA": -0.1}, cash_weight=1.1),  # short
        dict(target_weights={"AAA": 1.2}, cash_weight=-0.2),  # leverage
        dict(target_weights={"AAA": float("nan")}, cash_weight=1.0),
    ):
        with pytest.raises(ValueError):
            Proposal(**bad)


def test_proposal_from_weights_puts_the_remainder_in_cash():
    p = Proposal.from_weights({"AAA": 0.2, "BBB": 0.3, "CCC": 0.0})
    assert (p.target_weights, p.cash_weight, p.is_hold) == ({"AAA": 0.2, "BBB": 0.3}, 0.5, False)
    thirds = Proposal.from_weights({s: 1 / 3 for s in ("AAA", "BBB", "CCC")})
    assert sum(thirds.target_weights.values()) + thirds.cash_weight == pytest.approx(1.0, abs=1e-9)
    assert Proposal.all_cash().cash_weight == 1.0
    with pytest.raises(ValueError):
        Proposal.from_weights({"AAA": 0.7, "BBB": 0.7})


def test_validator_rejects_unknown_tickers():
    validate_proposal(Proposal.from_weights({"AAA": 0.5}), ["AAA", "BBB"])
    with pytest.raises(ProposalError, match="TSLA"):
        validate_proposal(Proposal.from_weights({"AAA": 0.5, "TSLA": 0.5}), ["AAA", "BBB"])


def test_hold_never_fails_even_when_rounded_weights_overshoot():
    # Regression: 7 positions of 14.2857% each round to 0.1429 and sum to 1.0003.
    portfolio = portfolio_state(0.0, {f"S{i}": 100.0 for i in range(7)}, 700.0, 700.0)
    assert portfolio.cash_weight == 0.0
    assert sum(portfolio.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert Proposal.hold(portfolio).is_hold

    crooked = portfolio.model_copy(update={"weights": {f"S{i}": 0.1429 for i in range(7)}, "cash_weight": -0.0003})
    held = Proposal.hold(crooked)
    assert held.is_hold and held.cash_weight == pytest.approx(0.0, abs=1e-9) and sum(held.target_weights.values()) == pytest.approx(1.0)


# ------------------------------------------------------------------ rebalancing rule


def test_buy_hold_buys_once_then_holds():
    strategy = BuyHold("bh", FLAGS, RISK, BuyHoldParams(symbol="SPY"))
    first = strategy.decide(make_snapshot(MON))
    assert (first.target_weights, first.cash_weight, first.is_hold) == ({"SPY": 1.0}, 0.0, False)

    invested = make_snapshot(NEXT_MON, weights={"SPY": 0.999}, last=last(FRI, {"SPY": 1.0}))
    assert strategy.decide(invested).is_hold  # even in a new week


def test_equal_weight_rebalances_on_the_first_decision_of_each_week():
    strategy = EqualWeight("ew", FLAGS, RISK, EqualWeightParams())
    target = {s: 0.25 for s in UNIVERSE}

    first = strategy.decide(make_snapshot(WED))  # the experiment can start mid-week
    assert first.target_weights == target and not first.is_hold

    same_week = make_snapshot(FRI, weights=HELD, last=last(WED, target))
    assert strategy.decide(same_week).is_hold

    new_week = make_snapshot(NEXT_MON, weights=HELD, last=last(FRI, HELD))
    assert strategy.decide(new_week).target_weights == target and not strategy.decide(new_week).is_hold

    # Monday was a holiday: Tuesday is the first decision of the week.
    after_holiday = make_snapshot(NEXT_TUE, weights=HELD, last=last(FRI, HELD))
    assert not strategy.decide(after_holiday).is_hold


def test_daily_rebalance_option():
    strategy = EqualWeight("ew", FLAGS, RISK, EqualWeightParams(rebalance="daily"))
    same_week = make_snapshot(FRI, weights=HELD, last=last(WED, HELD))
    assert not strategy.decide(same_week).is_hold


def test_weekly_strategy_resumes_a_target_the_turnover_cap_cut_short():
    strategy = EqualWeight("ew", FLAGS, RISK, EqualWeightParams())
    target = {s: 0.25 for s in UNIVERSE}
    partly = {s: 0.075 for s in UNIVERSE}

    capped = make_snapshot(TUE, weights=partly, last=last(MON, target, capped=True))
    proposal = strategy.decide(capped)
    assert proposal.target_weights == target and not proposal.is_hold and "catch-up" in proposal.note

    done = make_snapshot(WED, weights=HELD, last=last(TUE, target, capped=False))
    assert strategy.decide(done).is_hold


def test_an_all_cash_account_is_invested_whatever_the_weekday():
    # e.g. after a kill-switch reset mid-week, or after a day held for stale data.
    strategy = EqualWeight("ew", FLAGS, RISK, EqualWeightParams())
    snapshot = make_snapshot(WED, weights={}, last=last(TUE, {}))
    assert strategy.decide(snapshot).target_weights == {s: 0.25 for s in UNIVERSE}


def test_equal_weight_leaves_out_tickers_without_data():
    strategy = EqualWeight("ew", FLAGS, RISK, EqualWeightParams())
    proposal = strategy.decide(make_snapshot(MON, no_data=("CCC",)))
    assert proposal.target_weights == {"AAA": 0.25, "BBB": 0.25, "SPY": 0.25} and proposal.cash_weight == 0.25


# ------------------------------------------------------------------ momentum


RETURNS = {"AAA": 5.0, "BBB": 12.0, "CCC": -3.0, "SPY": 8.0}


def test_momentum_picks_the_top_n_by_60_day_return_at_equal_weight():
    strategy = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=3))
    proposal = strategy.decide(make_snapshot(MON, returns=RETURNS))
    assert set(proposal.target_weights) == {"BBB", "SPY", "AAA"}
    assert all(w == pytest.approx(1 / 3, abs=1e-6) for w in proposal.target_weights.values())
    assert proposal.cash_weight == pytest.approx(0.0, abs=1e-5)


def test_momentum_top_n_is_configurable():
    one = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=1)).decide(make_snapshot(MON, returns=RETURNS))
    assert one.target_weights == {"BBB": 1.0}
    two = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=2)).decide(make_snapshot(MON, returns=RETURNS))
    assert two.target_weights == {"BBB": 0.5, "SPY": 0.5}


def test_momentum_ties_missing_data_and_lookback():
    strategy = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=2))
    tied = strategy.decide(make_snapshot(MON, returns={"AAA": 4.0, "BBB": 4.0, "CCC": 4.0, "SPY": 1.0}))
    assert set(tied.target_weights) == {"AAA", "BBB"}  # ties go to the alphabetically first

    sparse = strategy.decide(make_snapshot(MON, returns={"AAA": None, "BBB": None, "CCC": 2.0, "SPY": None}))
    assert sparse.target_weights == {"CCC": 0.5} and sparse.cash_weight == 0.5  # 1/top_n each, rest in cash

    nothing = strategy.decide(make_snapshot(MON, returns=dict.fromkeys(UNIVERSE)))
    assert nothing.is_hold

    # make_snapshot sets the 20-day return to minus the 60-day one, so the ranking flips.
    short = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=1, lookback_days=20))
    assert short.decide(make_snapshot(MON, returns=RETURNS)).target_weights == {"CCC": 1.0}


def test_momentum_is_weekly_with_catch_up():
    strategy = Momentum("mom", FLAGS, RISK, MomentumParams(top_n=2))
    held = {"BBB": 0.2, "SPY": 0.2}
    monday_target = {"BBB": 0.5, "SPY": 0.5}
    # Rankings changed since Monday, but it is still the same week: no new target.
    flipped = {"AAA": 50.0, "BBB": 0.0, "CCC": 40.0, "SPY": 0.0}
    assert strategy.decide(make_snapshot(WED, returns=flipped, weights=held, last=last(MON, monday_target))).is_hold
    # Catch-up re-proposes Monday's target, not a fresh ranking.
    capped = strategy.decide(make_snapshot(TUE, returns=flipped, weights=held, last=last(MON, monday_target, capped=True)))
    assert capped.target_weights == monday_target
    assert set(strategy.decide(make_snapshot(NEXT_MON, returns=flipped, weights=held, last=last(FRI, held))).target_weights) == {"AAA", "CCC"}


# ------------------------------------------------------------------ random agents


def agent(seed=0, fraction=0.25, full_first_step=True, alpha=1.0):
    return RandomAgent(f"r{seed}", FLAGS, RISK, RandomSeedParams(seed=seed, fraction=fraction, alpha=alpha, full_first_step=full_first_step))


def test_random_agent_is_reproducible_per_seed_and_date():
    snapshot = make_snapshot(MON, weights=HELD)
    assert agent(3).decide(snapshot) == agent(3).decide(snapshot)
    assert agent(3).decide(snapshot) != agent(4).decide(snapshot)
    assert agent(3).decide(snapshot) != agent(3).decide(make_snapshot(TUE, weights=HELD))


def test_random_agent_moves_a_fraction_of_the_way_to_a_dirichlet_sample():
    current = {"AAA": 0.4, "BBB": 0.1, "CCC": 0.0, "SPY": 0.3}  # 20% cash
    snapshot = make_snapshot(MON, weights={s: w for s, w in current.items() if w})
    sample = agent(7, fraction=1.0).decide(snapshot)  # a full step lands on the sample itself
    assert sum(sample.target_weights.values()) + sample.cash_weight == pytest.approx(1.0, abs=1e-6)
    assert all(0 <= w <= 1 for w in sample.target_weights.values())

    quarter = agent(7, fraction=0.25).decide(snapshot)
    for symbol in UNIVERSE:
        expected = current[symbol] + 0.25 * (sample.target_weights.get(symbol, 0.0) - current[symbol])
        assert quarter.target_weights.get(symbol, 0.0) == pytest.approx(expected, abs=2e-6)
    assert quarter.cash_weight == pytest.approx(0.2 + 0.25 * (sample.cash_weight - 0.2), abs=1e-5)


def test_random_agent_first_step_from_cash():
    snapshot = make_snapshot(MON)
    full = agent(1, fraction=0.25).decide(snapshot)
    creeping = agent(1, fraction=0.25, full_first_step=False).decide(snapshot)
    for symbol in UNIVERSE:
        assert creeping.target_weights.get(symbol, 0.0) == pytest.approx(0.25 * full.target_weights.get(symbol, 0.0), abs=2e-6)


def test_random_samples_cover_cash_and_every_ticker():
    totals = dict.fromkeys([*UNIVERSE, "cash"], 0.0)
    for seed in range(300):
        p = agent(seed, fraction=1.0).decide(make_snapshot(MON))
        for symbol in UNIVERSE:
            totals[symbol] += p.target_weights.get(symbol, 0.0)
        totals["cash"] += p.cash_weight
    # Dirichlet(1,...,1) over 4 tickers + cash: each slot averages 1/5.
    assert all(abs(total / 300 - 0.2) < 0.03 for total in totals.values()), totals


# ------------------------------------------------------------------ registry


def test_default_config_builds_benchmark_baselines_and_ten_random_agents():
    strategies = build_strategies(Settings())
    names = [s.name for s in strategies]
    assert names == ["buy_hold_spy", "equal_weight", "momentum", *[f"random_s{i}" for i in range(10)]]
    by_name = {s.name: s for s in strategies}
    # Only the benchmark is exempt from the single-ticker cap and the kill switch.
    assert (by_name["buy_hold_spy"].risk.max_weight_per_ticker, by_name["buy_hold_spy"].risk.kill_switch_drawdown) == (1.0, 1.0)
    assert all(s.risk == Settings().risk for s in strategies if s.name != "buy_hold_spy")
    assert by_name["momentum"].params.top_n == 3
    assert by_name["random_s4"].params.seed == 4 and by_name["random_s4"].params.fraction == 0.25


def test_strategy_config_validation():
    base = dict(universe=["AAA", "BBB", "SPY"])
    with pytest.raises(ValueError, match="top_nn"):
        Settings(**base, strategies=[StrategyConfig(name="m", type="momentum", params={"top_nn": 2})])
    with pytest.raises(ValueError, match="top_n exceeds"):
        Settings(**base, strategies=[StrategyConfig(name="m", type="momentum", params={"top_n": 4})])
    with pytest.raises(ValueError, match="must be in the universe"):
        Settings(**base, strategies=[StrategyConfig(name="b", type="buy_hold", params={"symbol": "QQQ"})])
    with pytest.raises(ValueError, match="duplicate strategy names"):
        Settings(**base, strategies=[StrategyConfig(name="x", type="equal_weight"), StrategyConfig(name="x", type="equal_weight")])
    with pytest.raises(ValueError):
        Settings(**base, strategies=[StrategyConfig(name="e", type="equal_weight", risk_overrides={"max_gross_exposure": 2.0})])
    with pytest.raises(ValueError, match="invalid strategy name"):
        StrategyConfig(name="Bad Name", type="equal_weight")
    with pytest.raises(ValueError):
        StrategyConfig(name="r", type="random", params={"seeds": 0})

    settings = Settings(**base, strategies=[
        StrategyConfig(name="r", type="random", params={"seeds": [3, 11], "fraction": 0.5}),
        StrategyConfig(name="off", type="equal_weight", enabled=False),
        StrategyConfig(name="lagged", type="equal_weight", flags={"data_delay_days": 2, "include_news": False}),
    ])  # fmt: skip
    built = build_strategies(settings)
    assert [s.name for s in built] == ["r_s3", "r_s11", "lagged"]
    assert built[2].flags == SnapshotFlags(include_news=False, data_delay_days=2)


def test_strategy_can_be_rebuilt_from_its_stored_description():
    snapshot = make_snapshot(MON, universe=tuple(Settings().universe), returns={"NVDA": 9.0, "AAPL": 7.0, "XOM": 5.0})
    for strategy in build_strategies(Settings()):
        clone = strategy_from_description(strategy.name, strategy.describe())
        assert type(clone) is type(strategy) and clone.describe() == strategy.describe()
        assert clone.decide(snapshot) == strategy.decide(snapshot)
