import importlib.util
import os
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


@pytest.fixture
def panel_builder(tmp_path, monkeypatch):
    dates = pd.bdate_range("2019-01-02", periods=6)
    tickers = [f"T{i:02d}" for i in range(30)]
    prices = []
    f0_rows = []
    f0_raw_rows = []
    f1_rows = []
    tone_rows = []
    for date_index, date in enumerate(dates):
        for ticker_index, ticker in enumerate(tickers):
            prices.append({
                "date": date,
                "ticker": ticker,
                "close": 100 + 2 * ticker_index + date_index * (1 + ticker_index / 10),
            })
            f0_row = {
                "date": date,
                "ticker": ticker,
                **{
                    name: float(date_index + ticker_index + feature_index)
                    for feature_index, name in enumerate([
                        "ret_1", "ret_5", "ret_10", "ret_20", "ret_60",
                        "sma20_ratio", "sma50_ratio", "macd_norm", "rsi14",
                        "vol20", "logvol_ratio", "beta60",
                    ])
                },
            }
            f0_rows.append(f0_row)
            f0_raw_rows.append({
                "date": date, "ticker": ticker, "vol20": 0.1 + ticker_index / 100,
            })
            sentiments = {
                "sent_mean": ticker_index / 100,
                "sent_ewm5": ticker_index / 200,
                "sent_mom": ticker_index / 300,
                "abn_count": ticker_index / 400,
                "days_since_news": float(ticker_index % 11),
                "has_news": float(ticker_index % 2),
            }
            f1_rows.append({"date": date, "ticker": ticker, **sentiments})
            tone_rows.append({
                "date": date, "ticker": ticker,
                **{name: value + 1 for name, value in sentiments.items()},
            })

    pd.DataFrame(prices).to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame(f0_rows).to_parquet(tmp_path / "f0_ranked.parquet", index=False)
    pd.DataFrame(f0_raw_rows).to_parquet(tmp_path / "f0_raw.parquet", index=False)
    pd.DataFrame(f1_rows).to_parquet(tmp_path / "f1_sent_ranked.parquet", index=False)
    pd.DataFrame(tone_rows).to_parquet(
        tmp_path / "f1_sent_ranked_tone.parquet", index=False
    )
    pd.DataFrame({"date": dates, "macro": np.arange(len(dates), dtype=float)}).to_parquet(
        tmp_path / "f2_macro_raw.parquet", index=False
    )

    config = types.ModuleType("config")
    config.FEATURES_OUT = tmp_path
    config.OHLCV = tmp_path / "prices.csv"
    config.FIRST_MODEL_DATE = dates[0]
    config.FIRST_LSTM_INPUT_DATE = dates[0]
    config.trading_dates = lambda: pd.DatetimeIndex(dates)
    monkeypatch.setitem(sys.modules, "config", config)
    script = Path(__file__).resolve().parents[1] / "features" / "06_targets_panel.py"
    spec = importlib.util.spec_from_file_location("targets_panel_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tmp_path, dates, tickers


def legacy_panel_golden(root, dates):
    """Reference the pre-change panel calculations for the synthetic fixture."""
    h = 5
    p = pd.read_csv(root / "prices.csv", parse_dates=["date"]).sort_values(
        ["ticker", "date"]
    )
    px = p.pivot(index="date", columns="ticker", values="close").sort_index()
    t = (px.shift(-h) / px - 1).unstack().rename("target_ret5").reset_index()
    f0 = pd.read_parquet(root / "f0_ranked.parquet")
    vol = pd.read_parquet(root / "f0_raw.parquet", columns=["date", "ticker", "vol20"]).rename(
        columns={"vol20": "vol20_raw"}
    )
    f1 = pd.read_parquet(root / "f1_sent_ranked.parquet")
    panel = (
        f0.merge(f1, on=["date", "ticker"], validate="1:1")
        .merge(t, on=["date", "ticker"], how="left", validate="1:1")
        .merge(vol, on=["date", "ticker"], validate="1:1")
    )
    g = panel.groupby("date")["target_ret5"]
    valid = g.transform("count") == 30
    panel["target_ret5"] = panel["target_ret5"].where(valid)
    rk = (panel.groupby("date")["target_ret5"].rank(method="average") - 0.5) / 30 - 0.5
    panel["target_rank"] = rk.where(valid)
    xm = panel.groupby("date")["target_ret5"].transform("mean")
    panel["target_ret5_xs"] = (
        (panel["target_ret5"] - xm) / (panel["vol20_raw"] * np.sqrt(h))
    ).where(valid)
    panel["model_row"] = (panel["date"] >= dates[0]) & panel["target_rank"].notna()
    return panel.drop(columns="vol20_raw").sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)


def test_default_panel_path_and_values_match_legacy_golden(panel_builder):
    module, root, dates, _ = panel_builder
    module.main([])

    default_path = root / "panel_phase2.parquet"
    assert default_path.exists()
    assert_frame_equal(
        pd.read_parquet(default_path),
        legacy_panel_golden(root, dates),
    )


def test_suffix_builds_separate_panel_from_suffixed_sentiment(panel_builder):
    module, root, _, _ = panel_builder
    primary = root / "panel_phase2.parquet"
    primary.write_bytes(b"primary panel")
    output = root / "panel_tone.parquet"

    module.main([
        "--sentiment-suffix", "tone",
        "--output-panel", str(output),
    ])

    panel = pd.read_parquet(output)
    assert panel.loc[0, "sent_mean"] == pytest.approx(1.0)
    assert primary.read_bytes() == b"primary panel"


@pytest.mark.parametrize("kind", ["file", "symlink", "dangling_symlink", "hardlink"])
def test_existing_panel_output_is_never_overwritten_or_removed(panel_builder, kind):
    module, root, _, _ = panel_builder
    output = root / "panel_tone.parquet"
    original = root / "keep"
    original.write_bytes(b"keep")
    if kind == "file":
        output.write_bytes(b"keep")
    elif kind == "symlink":
        output.symlink_to(original)
    elif kind == "dangling_symlink":
        output.symlink_to(root / "missing")
    else:
        os.link(original, output)

    with pytest.raises(SystemExit):
        module.main([
            "--sentiment-suffix", "tone",
            "--output-panel", str(output),
        ])

    assert original.read_bytes() == b"keep"
    if "symlink" in kind:
        assert output.is_symlink()
    else:
        assert output.read_bytes() == b"keep"


def test_variant_output_cannot_be_primary_panel_path(panel_builder):
    module, root, _, _ = panel_builder
    primary = root / "panel_phase2.parquet"

    with pytest.raises(SystemExit):
        module.main([
            "--sentiment-suffix", "tone",
            "--output-panel", str(primary),
        ])

    assert not primary.exists()


def test_default_output_refuses_existing_primary_panel(panel_builder):
    module, root, _, _ = panel_builder
    primary = root / "panel_phase2.parquet"
    primary.write_bytes(b"primary panel")

    with pytest.raises(SystemExit):
        module.main([])

    assert primary.read_bytes() == b"primary panel"


@pytest.mark.parametrize("suffix", ["", ".", "../other", "two words", "töne"])
def test_invalid_sentiment_suffix_is_refused(panel_builder, suffix):
    module, root, _, _ = panel_builder
    with pytest.raises(SystemExit):
        module.main([
            "--sentiment-suffix", suffix,
            "--output-panel", str(root / "panel_tone.parquet"),
        ])
    assert not (root / "panel_tone.parquet").exists()


def test_failed_panel_write_removes_created_output(panel_builder, monkeypatch):
    module, root, _, _ = panel_builder
    output = root / "panel_tone.parquet"

    def fail_write(panel, file, *args, **kwargs):
        file.write(b"partial")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        module.main([
            "--sentiment-suffix", "tone",
            "--output-panel", str(output),
        ])
    assert not output.exists()


def test_write_collision_does_not_remove_other_process_file(
    panel_builder, monkeypatch
):
    module, root, _, _ = panel_builder
    output = root / "panel_tone.parquet"
    original_open = Path.open

    def collide(path, mode="r", *args, **kwargs):
        if path == output and mode == "xb":
            path.write_bytes(b"other process")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", collide)
    with pytest.raises(FileExistsError):
        module.main([
            "--sentiment-suffix", "tone",
            "--output-panel", str(output),
        ])
    assert output.read_bytes() == b"other process"


def test_cleanup_preserves_file_replaced_after_exclusive_create(
    panel_builder, monkeypatch
):
    module, root, _, _ = panel_builder

    output = root / "panel_tone.parquet"

    def replace_and_fail(panel, file, *args, **kwargs):
        output.unlink()
        output.write_bytes(b"other process")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", replace_and_fail)
    with pytest.raises(OSError, match="synthetic write failure"):
        module.main([
            "--sentiment-suffix", "tone",
            "--output-panel", str(output),
        ])
    assert output.read_bytes() == b"other process"
