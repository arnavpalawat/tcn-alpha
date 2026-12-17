from pathlib import Path

import pytest

from tcn_alpha import config


def test_repo_root_plain_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("TCN_ALPHA_ROOT", raising=False)
    (tmp_path / ".git").mkdir()
    sub = tmp_path / "src" / "pkg"
    sub.mkdir(parents=True)
    assert config.repo_root(sub) == tmp_path.resolve()


def test_repo_root_from_worktree_points_at_main_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("TCN_ALPHA_ROOT", raising=False)
    main = tmp_path / "main"
    wt_meta = main / ".git" / "worktrees" / "data"
    wt_meta.mkdir(parents=True)
    (wt_meta / "commondir").write_text("../..\n")
    wt = main / ".worktrees" / "data"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {wt_meta}\n")
    assert config.repo_root(wt) == main.resolve()


def test_data_dir_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TCN_ALPHA_DATA", str(tmp_path))
    assert config.data_dir() == tmp_path.resolve()


def test_read_env_file(tmp_path):
    p = tmp_path / ".env"
    p.write_text("# comment\n\nA=1\nB = 'two'\nC=\"x=y\"\nnot a pair\n")
    assert config.read_env_file(p) == {"A": "1", "B": "two", "C": "x=y"}


def test_oanda_settings_masks_token(tmp_path, monkeypatch):
    for k in ("OANDA_API_TOKEN", "OANDA_ACCOUNT_ID", "OANDA_ENV"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / ".env"
    p.write_text("OANDA_API_TOKEN=secret-token\nOANDA_ACCOUNT_ID=101-001-1-001\n")
    s = config.OandaSettings.load(p)
    assert s.base_url == "https://api-fxpractice.oanda.com"
    assert "secret-token" not in repr(s)


def test_oanda_settings_missing_or_bad(tmp_path, monkeypatch):
    for k in ("OANDA_API_TOKEN", "OANDA_ACCOUNT_ID", "OANDA_ENV"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError):
        config.OandaSettings.load(tmp_path / "missing.env")
    p = tmp_path / ".env"
    p.write_text("OANDA_API_TOKEN=t\nOANDA_ACCOUNT_ID=a\nOANDA_ENV=prod\n")
    with pytest.raises(RuntimeError):
        config.OandaSettings.load(p)
