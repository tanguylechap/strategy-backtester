"""Tests for paper-only Alpaca settings loading and safety guards."""
import pytest

from quant_research.live.config import (
    PAPER_BASE_URL,
    AlpacaPaperSettings,
    LiveConfigError,
    load_paper_settings,
)
from quant_research.live.broker import AlpacaPaperBroker


def test_load_paper_settings_from_env_file(tmp_path):
    env_file = tmp_path / "alpaca.env"
    env_file.write_text(
        "ALPACA_PAPER_DEV_KEY_ID=PK_DEV\n"
        "ALPACA_PAPER_DEV_SECRET_KEY='dev-secret'\n"
        "ALPACA_PAPER_FUND_KEY_ID=PK_FUND\n"
        "ALPACA_PAPER_FUND_SECRET_KEY=fund-secret\n"
        "ALPACA_PAPER_BASE_URL=https://paper-api.alpaca.markets\n"
    )
    dev = load_paper_settings("dev", env_file=env_file, environ={})
    fund = load_paper_settings("FUND", env_file=env_file, environ={})
    assert dev.key_id == "PK_DEV"
    assert dev.secret_key == "dev-secret"
    assert dev.base_url == PAPER_BASE_URL
    assert fund.key_id == "PK_FUND"
    assert fund.secret_key == "fund-secret"
    assert "dev-secret" not in repr(dev)


def test_environment_overrides_env_file(tmp_path):
    env_file = tmp_path / "alpaca.env"
    env_file.write_text(
        "ALPACA_PAPER_DEV_KEY_ID=FILE_KEY\n"
        "ALPACA_PAPER_DEV_SECRET_KEY=FILE_SECRET\n"
        "ALPACA_PAPER_BASE_URL=https://paper-api.alpaca.markets\n"
    )
    settings = load_paper_settings(
        "dev",
        env_file=env_file,
        environ={"ALPACA_PAPER_DEV_KEY_ID": "ENV_KEY"},
    )
    assert settings.key_id == "ENV_KEY"
    assert settings.secret_key == "FILE_SECRET"


def test_rejects_live_base_url(tmp_path):
    env_file = tmp_path / "alpaca.env"
    env_file.write_text(
        "ALPACA_PAPER_DEV_KEY_ID=PK_DEV\n"
        "ALPACA_PAPER_DEV_SECRET_KEY=dev-secret\n"
        "ALPACA_PAPER_BASE_URL=https://api.alpaca.markets\n"
    )
    with pytest.raises(LiveConfigError, match="non-paper"):
        load_paper_settings("dev", env_file=env_file, environ={})


def test_missing_credentials_raises_clear_error(tmp_path):
    env_file = tmp_path / "missing.env"
    with pytest.raises(LiveConfigError, match="Missing paper credentials"):
        load_paper_settings("dev", env_file=env_file, environ={})


def test_unknown_account_rejected(tmp_path):
    with pytest.raises(LiveConfigError, match="Unknown paper account"):
        load_paper_settings("live", env_file=tmp_path / "x.env", environ={})


def test_broker_rejects_non_paper_settings():
    settings = AlpacaPaperSettings(
        account="dev",
        key_id="K",
        secret_key="S",
        base_url="https://api.alpaca.markets",
    )
    with pytest.raises(LiveConfigError, match="non-paper"):
        AlpacaPaperBroker(settings)
