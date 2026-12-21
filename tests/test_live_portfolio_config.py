"""Tests for the user-editable live strategy config."""
from pathlib import Path

import pytest

from quant_research.live.portfolio_config import (
    CONFIG_PATH,
    STRATEGY_SPECS,
    default_live_config,
    load_live_config,
    normalize_enabled_weights,
    resolve_live_config,
    save_live_config,
    validate_live_config,
)


def test_default_config_is_valid_and_has_all_eight_strategies():
    config = default_live_config()
    assert validate_live_config(config) == []
    assert list(config["strategies"]) == [spec.internal for spec in STRATEGY_SPECS]
    assert len(config["strategies"]) == 8
    assert CONFIG_PATH.exists()


def test_save_load_roundtrip(tmp_path):
    config = default_live_config()
    config["strategies"]["ma_crossover"]["enabled"] = True
    config["strategies"]["ma_crossover"]["capital_weight"] = 0.2
    clean = normalize_enabled_weights(config)
    path = tmp_path / "live.yaml"
    save_live_config(clean, path)
    loaded = load_live_config(path)
    assert loaded["strategies"]["buy_hold"]["enabled"] is True
    assert loaded["strategies"]["ma_crossover"]["capital_weight"] == pytest.approx(0.2)
    assert sum(entry["capital_weight"] for entry in loaded["strategies"].values()
               if entry["enabled"]) == pytest.approx(0.325)


def test_validation_rejects_bad_ma_and_bad_weights():
    config = default_live_config()
    config["strategies"]["ma_crossover"]["params"]["short_ma"] = 60
    config["strategies"]["ma_crossover"]["params"]["long_ma"] = 50
    errors = validate_live_config(config)
    assert any("short_ma" in error for error in errors)

    config = default_live_config()
    config["strategies"]["buy_hold"]["capital_weight"] = 1.2
    errors = validate_live_config(config)
    assert any("<= 1.0" in error for error in errors)


def test_resolve_exposes_composite_weights_to_long_short():
    enabled, capital, params = resolve_live_config(default_live_config())
    assert enabled == ["buy_hold"]
    assert capital["buy_hold"] == pytest.approx(0.125)
    assert sum(capital.values()) == pytest.approx(0.125)
    weights = {"ma_crossover": 2.0, "rsi_strategy": 0.0, "mean_reversion": 0.0,
               "momentum": 0.0, "macd_crossover": 0.0}
    cfg = default_live_config()
    cfg["strategies"]["composite"]["params"]["component_weights"] = weights
    _, _, resolved = resolve_live_config(cfg)
    assert resolved["composite"]["component_weights"] == weights
    assert resolved["long_short"]["component_weights"] == weights
