"""Locations and credentials shared by every worktree.

All worktrees resolve to the *main checkout* root, so there is one `data/`
and one `.env` no matter which branch an agent works on.
Overrides: TCN_ALPHA_ROOT (repo root), TCN_ALPHA_DATA (data directory); legacy SMC_ML_* names are still read.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

OANDA_BASE_URLS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}


def repo_root(start: Path | None = None) -> Path:
    """Main checkout root, also when called from inside a git worktree."""
    if env := (os.environ.get("TCN_ALPHA_ROOT") or os.environ.get("SMC_ML_ROOT")):
        return Path(env).resolve()
    here = (start or Path(__file__)).resolve()
    for d in [here, *here.parents]:
        git = d / ".git"
        if git.is_dir():
            return d
        if git.is_file():
            # worktree: ".git" holds "gitdir: <common>/.git/worktrees/<name>"
            text = git.read_text().strip()
            if not text.startswith("gitdir:"):
                raise RuntimeError(f"unrecognized .git file at {git}")
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (d / gitdir).resolve()
            commondir = gitdir / "commondir"
            common = (gitdir / commondir.read_text().strip()).resolve() if commondir.exists() else gitdir
            return common.parent
    raise RuntimeError(f"no git repository above {here}")


def data_dir() -> Path:
    if env := (os.environ.get("TCN_ALPHA_DATA") or os.environ.get("SMC_ML_DATA")):
        return Path(env).resolve()
    return repo_root() / "data"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines. Comments and blank lines are ignored."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key.strip()] = value
    return out


@dataclass(frozen=True)
class OandaSettings:
    token: str = field(repr=False)  # never printed
    account_id: str
    env: str = "practice"

    @property
    def base_url(self) -> str:
        return OANDA_BASE_URLS[self.env]

    @classmethod
    def load(cls, env_path: Path | None = None) -> "OandaSettings":
        """Process environment wins over the .env file."""
        values = read_env_file(env_path or repo_root() / ".env")
        values.update({k: v for k, v in os.environ.items() if k.startswith("OANDA_")})
        token = values.get("OANDA_API_TOKEN", "")
        account = values.get("OANDA_ACCOUNT_ID", "")
        env = values.get("OANDA_ENV", "practice") or "practice"
        if not token or not account:
            raise RuntimeError("OANDA_API_TOKEN and OANDA_ACCOUNT_ID must be set (see .env.template)")
        if env not in OANDA_BASE_URLS:
            raise RuntimeError(f"OANDA_ENV must be one of {sorted(OANDA_BASE_URLS)}, got {env!r}")
        return cls(token=token, account_id=account, env=env)
