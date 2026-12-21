"""Paper-only Alpaca configuration.

The loader accepts credentials from the process environment or from a simple
KEY=value file outside the repository. It hard-fails unless the configured
trading host is Alpaca's paper endpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
DEFAULT_ENV_FILE = Path.home() / ".config" / "quant_research" / "alpaca_paper.env"
ACCOUNTS = ("dev", "fund")


class LiveConfigError(RuntimeError):
    """Raised when the live/paper configuration is missing or unsafe."""


@dataclass(frozen=True)
class AlpacaPaperSettings:
    """Resolved credentials for one Alpaca paper account."""

    account: str
    key_id: str
    secret_key: str = field(repr=False)
    base_url: str = PAPER_BASE_URL

    @property
    def is_paper(self) -> bool:
        return self.base_url.rstrip("/") == PAPER_BASE_URL

    @property
    def account_label(self) -> str:
        return self.account.upper()


def read_env_file(path: Path) -> dict[str, str]:
    """Read a minimal ``KEY=value`` env file (comments and blank lines ignored)."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _account_keys(account: str) -> tuple[str, str]:
    prefix = f"ALPACA_PAPER_{account.upper()}"
    return f"{prefix}_KEY_ID", f"{prefix}_SECRET_KEY"


def load_paper_settings(
    account: str = "dev",
    *,
    env_file: Optional[os.PathLike[str] | str] = None,
    environ: Optional[Mapping[str, str]] = None,
    required_keys: Optional[Iterable[str]] = None,
) -> AlpacaPaperSettings:
    """Load and validate paper credentials for ``dev`` or ``fund``.

    Environment variables override values read from the env file. The base URL
    is always checked against the paper host; live credentials are rejected.
    """
    normalized = (account or "").strip().lower()
    if normalized not in ACCOUNTS:
        raise LiveConfigError(
            f"Unknown paper account {account!r}. Expected one of: {', '.join(ACCOUNTS)}."
        )

    source = dict(os.environ if environ is None else environ)
    path = Path(
        env_file
        if env_file is not None
        else source.get("ALPACA_PAPER_ENV_FILE") or DEFAULT_ENV_FILE
    )
    file_values = read_env_file(path)
    needed = tuple(required_keys) if required_keys is not None else (
        *_account_keys(normalized),
        "ALPACA_PAPER_BASE_URL",
    )

    merged = {key: file_values.get(key, "") for key in needed}
    for key in needed:
        if key in source and source[key] != "":
            merged[key] = source[key]

    key_name, secret_name = _account_keys(normalized)
    key_id = merged.get(key_name, "").strip()
    secret_key = merged.get(secret_name, "").strip()
    base_url = (merged.get("ALPACA_PAPER_BASE_URL") or PAPER_BASE_URL).strip().rstrip("/")

    missing = [name for name, value in ((key_name, key_id), (secret_name, secret_key)) if not value]
    if missing:
        raise LiveConfigError(
            "Missing paper credentials: " + ", ".join(missing) +
            f". Expected env file at {path} or matching environment variables."
        )

    if base_url != PAPER_BASE_URL:
        raise LiveConfigError(
            f"Refusing non-paper Alpaca base URL {base_url!r}. "
            f"Only {PAPER_BASE_URL} is allowed."
        )

    return AlpacaPaperSettings(
        account=normalized,
        key_id=key_id,
        secret_key=secret_key,
        base_url=base_url,
    )
