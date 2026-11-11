"""The risk engine enforces every cap and the kill switch. It is a pure function."""

from __future__ import annotations

import numpy as np
import pytest

from papertrade.config import RiskConfig
from papertrade.risk import RiskState, apply_risk
from papertrade.strategies import Proposal

UNIVERSE = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
CFG = RiskConfig()  # 20% per ticker, 30% turnover, 1% minimum trade, 15% kill switch


def state(weights=None, drawdown=0.0, halted=False, stale=(), equity=100_000.0) -> RiskState:
    return RiskState(equity=equity, weights=weights or {}, drawdown=drawdown, halted=halted, stale_symbols=list(stale), universe=UNIVERSE)


def propose(**weights) -> Proposal:
    return Proposal.from_weights(weights)


def rules(decision) -> list[str]:
    return [i.rule for i in decision.interventions]


FIVE = {s: 0.2 for s in UNIVERSE[:5]}  # fully invested, every position at the cap


# ------------------------------------------------------------------ pass-through


def test_a_proposal_within_all_limits_is_approved_unchanged():
    decision = apply_risk(propose(AAA=0.2, BBB=0.15, CCC=0.1), state(), CFG)
    assert decision.approved_weights == {"AAA": 0.2, "BBB": 0.15, "CCC": 0.1}
    assert decision.approved_cash_weight == pytest.approx(0.55)
    assert decision.trades == decision.approved_weights
    assert decision.interventions == [] and not decision.altered and not decision.halt


def test_the_engine_is_pure():
    proposal, account = propose(AAA=0.5, BBB=0.3), state({"CCC": 0.4})
    before = (proposal.model_dump_json(), account.model_dump_json())
    assert apply_risk(proposal, account, CFG) == apply_risk(proposal, account, CFG)
    assert (proposal.model_dump_json(), account.model_dump_json()) == before


# ------------------------------------------------------------------ caps


def test_max_weight_per_ticker_is_capped_and_the_excess_goes_to_cash():
    decision = apply_risk(propose(AAA=0.5, BBB=0.2), state(), CFG)
    assert decision.approved_weights == {"AAA": 0.2, "BBB": 0.2}
    assert decision.approved_cash_weight == pytest.approx(0.6)
    [intervention] = decision.interventions
    assert (intervention.rule, intervention.symbol, intervention.before, intervention.after) == ("max_weight", "AAA", 0.5, 0.2)


def test_per_strategy_override_lifts_the_cap_for_the_benchmark():
    benchmark = CFG.with_overrides({"max_weight_per_ticker": 1.0})
    decision = apply_risk(propose(AAA=1.0), state(), benchmark)
    assert decision.approved_weights == {"AAA": 1.0} and decision.interventions == []


def test_gross_exposure_is_capped_proportionally():
    cfg = CFG.with_overrides({"max_gross_exposure": 0.5})
    decision = apply_risk(propose(AAA=0.2, BBB=0.2, CCC=0.2, DDD=0.2), state(), cfg)
    assert all(w == pytest.approx(0.125) for w in decision.approved_weights.values())
    assert sum(decision.approved_weights.values()) == pytest.approx(0.5)
    assert rules(decision) == ["gross_exposure"]


def test_no_leverage_can_be_configured():
    with pytest.raises(ValueError):
        CFG.with_overrides({"max_gross_exposure": 1.01})


# ------------------------------------------------------------------ minimum trade size


def test_trades_below_one_percent_of_equity_are_skipped():
    current = {"AAA": 0.1, "BBB": 0.1}
    decision = apply_risk(propose(AAA=0.105, BBB=0.12), state(current), CFG)
    assert decision.trades == {"BBB": pytest.approx(0.02)}
    assert decision.approved_weights == {"AAA": 0.1, "BBB": pytest.approx(0.12)}
    [skipped] = decision.interventions
    assert (skipped.rule, skipped.symbol, skipped.after) == ("min_trade", "AAA", 0.0)
    assert skipped.before == pytest.approx(0.005)


def test_a_trade_of_exactly_the_minimum_goes_through():
    decision = apply_risk(propose(AAA=0.11), state({"AAA": 0.10}), CFG)
    assert decision.trades == {"AAA": pytest.approx(0.01)} and decision.interventions == []


def test_rounding_noise_is_not_a_trade_and_not_an_intervention():
    exact = {"AAA": 0.123456, "BBB": 0.098765}
    echoed = propose(AAA=0.1235, BBB=0.0988)  # the same weights as shown in a snapshot, to 1bp
    decision = apply_risk(echoed, state(exact), CFG)
    assert decision.trades == {} and decision.interventions == [] and decision.approved_weights == exact


# ------------------------------------------------------------------ turnover


def test_turnover_above_the_cap_scales_every_trade_by_the_same_factor():
    current = {"AAA": 0.2, "BBB": 0.2, "CCC": 0.2}
    # Wants out of AAA and BBB into DDD and EEE: turnover 0.2 * 4 = 80%.
    decision = apply_risk(propose(CCC=0.2, DDD=0.2, EEE=0.2), state(current), CFG)
    scale = 0.30 / 0.80
    assert decision.trades == {
        "AAA": pytest.approx(-0.2 * scale), "BBB": pytest.approx(-0.2 * scale),
        "DDD": pytest.approx(0.2 * scale), "EEE": pytest.approx(0.2 * scale),
    }  # fmt: skip
    assert decision.turnover == pytest.approx(0.30)
    assert decision.turnover_capped
    [capped] = decision.interventions
    assert (capped.rule, capped.before, capped.after) == ("turnover_cap", pytest.approx(0.80), 0.30)
    assert decision.approved_weights["AAA"] == pytest.approx(0.125)


def test_turnover_at_the_cap_is_not_scaled():
    # Selling 15% and buying 20% is 35% turnover: scaled. Selling 15% and buying 15% is exactly 30%: not.
    assert apply_risk(propose(AAA=0.05, BBB=0.2), state({"AAA": 0.2}), CFG).turnover_capped
    exact = apply_risk(propose(AAA=0.05, BBB=0.15), state({"AAA": 0.2}), CFG)
    assert exact.turnover == pytest.approx(0.30) and exact.interventions == []


def test_trades_that_fall_below_the_minimum_after_scaling_are_dropped():
    current = {"AAA": 0.2, "BBB": 0.2}
    # 0.2 + 0.2 + 0.2 + 0.012 + 0.012 = 62.4% turnover, scale 0.48: the 1.2% trades become 0.58%.
    decision = apply_risk(propose(CCC=0.2, DDD=0.012, EEE=0.012, FFF=0.2), state(current), CFG)
    assert set(decision.trades) == {"AAA", "BBB", "CCC", "FFF"}
    assert all(abs(d) >= CFG.min_trade_weight for d in decision.trades.values())
    assert decision.turnover <= CFG.max_daily_turnover + 1e-9
    assert rules(decision) == ["turnover_cap", "min_trade", "min_trade"]


def test_an_all_cash_account_may_invest_fully_on_its_first_day():
    decision = apply_risk(propose(**FIVE), state(), CFG)
    assert decision.turnover == pytest.approx(1.0) and decision.interventions == []
    assert decision.approved_weights == FIVE


def test_without_the_exemption_the_cap_applies_from_day_one():
    strict = CFG.with_overrides({"turnover_exempt_when_all_cash": False})
    decision = apply_risk(propose(**FIVE), state(), strict)
    assert decision.turnover == pytest.approx(0.30)
    assert all(w == pytest.approx(0.06) for w in decision.approved_weights.values())
    assert rules(decision) == ["turnover_cap"]


def test_the_exemption_does_not_cover_an_account_that_already_holds_something():
    decision = apply_risk(propose(**FIVE), state({"AAA": 0.01}), CFG)
    assert decision.turnover == pytest.approx(0.30) and decision.turnover_capped


# ------------------------------------------------------------------ cash limit


def test_buys_are_scaled_when_a_skipped_sell_would_leave_them_unfunded():
    current = {"AAA": 0.2, "BBB": 0.2, "CCC": 0.2, "DDD": 0.2, "EEE": 0.195}  # 0.5% cash
    # Sell 0.6% of AAA (below the minimum, so skipped) to help buy 1.1% of FFF.
    decision = apply_risk(propose(AAA=0.194, BBB=0.2, CCC=0.2, DDD=0.2, EEE=0.195, FFF=0.011), state(current), CFG)
    assert sum(decision.approved_weights.values()) <= 1.0 + 1e-9
    assert decision.approved_cash_weight >= -1e-9
    assert "cash_limit" in rules(decision)
    assert "FFF" not in decision.trades  # only 0.5% could be funded, which is below the minimum trade


# ------------------------------------------------------------------ hold


def test_hold_uses_exact_weights_and_changes_nothing():
    current = {"AAA": 0.123456789, "BBB": 0.2}
    hold = Proposal(target_weights={"AAA": 0.1235, "BBB": 0.2}, cash_weight=0.6765, is_hold=True)
    decision = apply_risk(hold, state(current), CFG)
    assert decision.trades == {} and decision.interventions == [] and decision.approved_weights == current


def test_hold_with_a_position_slightly_over_the_cap_is_left_alone_and_not_flagged():
    hold = Proposal(target_weights={"AAA": 0.205}, cash_weight=0.795, is_hold=True)
    decision = apply_risk(hold, state({"AAA": 0.205}), CFG)
    assert decision.trades == {} and decision.interventions == [] and not decision.altered


def test_hold_with_a_position_well_over_the_cap_is_trimmed():
    hold = Proposal(target_weights={"AAA": 0.26}, cash_weight=0.74, is_hold=True)
    decision = apply_risk(hold, state({"AAA": 0.26}), CFG)
    assert decision.trades == {"AAA": pytest.approx(-0.06)}
    assert decision.approved_weights == {"AAA": pytest.approx(0.20)} and rules(decision) == ["max_weight"]


# ------------------------------------------------------------------ bad input


def test_unknown_and_negative_weights_are_zeroed_as_a_last_line_of_defence():
    # Proposal validation and the validator normally stop these; the engine does not rely on it.
    rogue = Proposal.model_construct(target_weights={"TSLA": 0.3, "AAA": -0.2, "BBB": 0.1}, cash_weight=0.8, is_hold=False, note="")
    decision = apply_risk(rogue, state(), CFG)
    assert decision.approved_weights == {"BBB": 0.1}
    assert sorted(rules(decision)) == ["negative_weight", "unknown_symbol"]


# ------------------------------------------------------------------ stale data


def test_stale_data_holds_everything():
    current = {"AAA": 0.2, "BBB": 0.1}
    decision = apply_risk(propose(CCC=0.2), state(current, stale=["SPY", "AAA"]), CFG)
    assert decision.trades == {} and decision.approved_weights == current
    [guard] = decision.interventions
    assert guard.rule == "stale_data" and "AAA, SPY" in guard.detail


# ------------------------------------------------------------------ kill switch


def test_kill_switch_moves_everything_to_cash_and_halts():
    current = {"AAA": 0.2, "BBB": 0.2, "CCC": 0.004}  # includes a position smaller than the minimum trade
    decision = apply_risk(propose(AAA=0.2, BBB=0.2, DDD=0.2), state(current, drawdown=0.15), CFG)
    assert decision.halt is True
    assert decision.approved_weights == {} and decision.approved_cash_weight == 1.0
    assert decision.trades == {"AAA": -0.2, "BBB": -0.2, "CCC": -0.004}  # no turnover cap, no minimum size
    assert decision.turnover == pytest.approx(0.404)
    assert rules(decision) == ["kill_switch"]


@pytest.mark.parametrize("drawdown,fires", [(0.1499, False), (0.15, True), (0.1501, True), (0.6, True)])
def test_kill_switch_threshold(drawdown, fires):
    decision = apply_risk(propose(AAA=0.2), state({"AAA": 0.2}, drawdown=drawdown), CFG)
    assert decision.halt is fires
    assert (decision.approved_weights == {}) is fires


def test_kill_switch_beats_the_stale_data_guard():
    decision = apply_risk(propose(AAA=0.2), state({"AAA": 0.2}, drawdown=0.2, stale=["AAA"]), CFG)
    assert decision.halt and decision.approved_weights == {}


def test_a_halted_strategy_stays_in_cash_and_is_not_re_triggered():
    flat = apply_risk(propose(AAA=0.2), state({}, halted=True), CFG)
    assert flat.trades == {} and flat.approved_weights == {} and flat.halt is False and rules(flat) == ["halted"]
    # If the liquidation did not fully fill, the leftover is sold on the next decision.
    leftover = apply_risk(Proposal.all_cash(), state({"AAA": 0.05}, halted=True), CFG)
    assert leftover.trades == {"AAA": -0.05} and leftover.halt is False


def test_benchmark_override_disables_the_kill_switch():
    benchmark = CFG.with_overrides({"kill_switch_drawdown": 1.0, "max_weight_per_ticker": 1.0})
    decision = apply_risk(Proposal(target_weights={"AAA": 1.0}, cash_weight=0.0, is_hold=True), state({"AAA": 1.0}, drawdown=0.5), benchmark)
    assert decision.halt is False and decision.approved_weights == {"AAA": 1.0}


# ------------------------------------------------------------------ invariants


def test_limits_hold_for_thousands_of_random_proposals():
    rng = np.random.default_rng(42)
    for case in range(3000):
        cfg = CFG if case % 3 else CFG.with_overrides({"turnover_exempt_when_all_cash": False})
        n_held = int(rng.integers(0, 6))
        raw = rng.dirichlet(np.ones(n_held + 1)) * rng.uniform(0.3, 1.0) if n_held else np.array([1.0])
        current = {UNIVERSE[i]: float(min(raw[i], 0.2)) for i in range(n_held)}
        target = rng.dirichlet(np.ones(len(UNIVERSE) + 1) * rng.choice([0.3, 1.0, 5.0]))
        proposal = Proposal.from_weights(dict(zip(UNIVERSE, target[:-1], strict=True)))
        decision = apply_risk(proposal, state(current), cfg)

        approved = decision.approved_weights
        assert all(w >= 0 for w in approved.values())
        assert sum(approved.values()) <= cfg.max_gross_exposure + 1e-9, "leverage"
        assert decision.approved_cash_weight >= -1e-9
        for symbol, weight in approved.items():
            assert weight <= max(cfg.max_weight_per_ticker, current.get(symbol, 0.0)) + 1e-9, "position above the cap grew"
        assert all(abs(d) >= cfg.min_trade_weight - 1e-9 for d in decision.trades.values()), "trade below the minimum"
        if current or not cfg.turnover_exempt_when_all_cash:
            assert decision.turnover <= cfg.max_daily_turnover + 1e-9, "turnover above the cap"
        for symbol, delta in decision.trades.items():
            assert approved.get(symbol, 0.0) == pytest.approx(current.get(symbol, 0.0) + delta, abs=1e-9)
        assert decision.altered == bool(decision.interventions)
