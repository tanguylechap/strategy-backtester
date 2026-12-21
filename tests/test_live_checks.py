"""Tests for read-only paper-account checks."""
from types import SimpleNamespace

from quant_research.live import checks
from quant_research.live.config import PAPER_BASE_URL, AlpacaPaperSettings


class FakeBroker:
    def __init__(self, account, config, positions=None, orders=None):
        self.account = account
        self.config = config
        self.positions = positions or []
        self.orders = orders or []

    def get_account(self):
        return self.account

    def get_configurations(self):
        return self.config

    def get_positions(self):
        return self.positions

    def get_open_orders(self):
        return self.orders

    def get_clock(self):
        return SimpleNamespace(
            is_open=False,
            next_open="2026-12-21T09:30:00-05:00",
            next_close="2026-12-21T16:00:00-05:00",
        )


def _account(**overrides):
    values = dict(
        account_number="PA123456K3B1",
        status="ACTIVE",
        equity="1000000",
        cash="1000000",
        buying_power="4000000",
        regt_buying_power="2000000",
        multiplier="4",
        shorting_enabled=True,
        trading_blocked=False,
        account_blocked=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _config(**overrides):
    values = dict(
        max_margin_multiplier="4",
        fractional_trading=True,
        no_shorting=False,
        ptp_no_exception_entry=False,
        disable_overnight_trading=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_account_report_clean_account():
    settings = AlpacaPaperSettings("dev", "K", "S", PAPER_BASE_URL)
    fake = FakeBroker(_account(), _config())
    report = checks._account_report(fake, settings)
    assert report["account"] == "DEV"
    assert report["account_number_suffix"] == "K3B1"
    assert report["multiplier"] == "4"
    assert report["open_positions"] == 0
    assert report["open_orders"] == 0
    assert report["warnings"] == []


def test_account_report_flags_multiplier_mismatch_and_dirty_account():
    settings = AlpacaPaperSettings("fund", "K", "S", PAPER_BASE_URL)
    fake = FakeBroker(
        _account(multiplier="2"),
        _config(),
        positions=[SimpleNamespace(symbol="AAPL")],
        orders=[SimpleNamespace(symbol="SPY")],
    )
    report = checks._account_report(fake, settings)
    assert report["account"] == "FUND"
    assert any("multiplier" in warning for warning in report["warnings"])
    assert any("open position" in warning for warning in report["warnings"])
    assert any("open order" in warning for warning in report["warnings"])


def test_run_read_only_checks_does_not_require_market(monkeypatch):
    settings = AlpacaPaperSettings("dev", "K", "S", PAPER_BASE_URL)
    fake = FakeBroker(_account(), _config())
    monkeypatch.setattr(checks, "AlpacaPaperBroker", lambda _settings: fake)
    report = checks.run_read_only_checks(settings, include_market=False)
    assert report["account"]["status"] == "ACTIVE"
    assert "market" not in report
