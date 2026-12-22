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
    dates = pd.bdate_range("2020-06-26", periods=12)
    tickers = ["NVDA", "META"] + [f"T{i:02d}" for i in range(28)]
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
    assert panel.loc[panel["ticker"] == "NVDA", "sent_mean"].iloc[0] == pytest.approx(1.0)
    assert primary.read_bytes() == b"primary panel"


def test_exclude_ticker_recomputes_ranks_and_preserves_dates(panel_builder):
    module, root, dates, _ = panel_builder
    output = root / "panel_no_meta.parquet"
    primary = root / "panel_phase2.parquet"
    primary.write_bytes(b"primary panel")

    module.main(["--exclude-ticker", "META", "--output-panel", str(output)])

    panel = pd.read_parquet(output)
    baseline = legacy_panel_golden(root, dates)
    assert primary.read_bytes() == b"primary panel"
    assert "META" not in set(panel["ticker"])
    assert set(panel["date"]) == set(baseline["date"])
    assert panel.groupby("date")["ticker"].nunique().eq(29).all()
    rows = panel[panel["model_row"]]
    ranks = rows.groupby("date")["target_ret5"].rank(method="average")
    np.testing.assert_allclose(rows["target_rank"], (ranks - 0.5) / 29 - 0.5)
    assert_frame_equal(
        panel[["date", "ticker", "target_ret5"]],
        baseline[baseline["ticker"] != "META"][
            ["date", "ticker", "target_ret5"]
        ].reset_index(drop=True),
    )


def test_exclusion_does_not_add_dates_with_a_missing_meta_label(panel_builder):
    module, root, dates, _ = panel_builder
    price_path = root / "prices.csv"
    prices = pd.read_csv(price_path, parse_dates=["date"])
    prices.loc[
        (prices["ticker"] == "META") & (prices["date"] == dates[7]), "close"
    ] = np.nan
    prices.to_csv(price_path, index=False)
    baseline = legacy_panel_golden(root, dates)
    output = root / "panel_no_meta.parquet"

    module.main(["--exclude-ticker", "META", "--output-panel", str(output)])

    panel = pd.read_parquet(output)
    assert set(panel.loc[panel["model_row"], "date"]) == set(
        baseline.loc[baseline["model_row"], "date"]
    )
    assert dates[2] not in set(panel.loc[panel["model_row"], "date"])


def test_mask_nvda_gap_changes_only_six_sentiment_features(panel_builder):
    module, root, dates, _ = panel_builder
    output = root / "panel_nvda_gap.parquet"
    module.main(["--mask-nvda-gap", "--output-panel", str(output)])

    panel = pd.read_parquet(output)
    baseline = legacy_panel_golden(root, dates)
    gap = panel["ticker"].eq("NVDA") & (panel["date"].dt.month == 7)
    assert gap.any()
    assert (gap & panel["model_row"]).any()
    assert panel.loc[gap, module.F1].isna().all().all()
    assert_frame_equal(panel.loc[~gap], baseline.loc[~gap])
    assert_frame_equal(
        panel.loc[gap].drop(columns=module.F1),
        baseline.loc[gap].drop(columns=module.F1),
    )


def test_nvda_gap_mask_covers_registered_months_only(panel_builder):
    module, _, _, _ = panel_builder
    months = pd.date_range("2020-06-01", "2021-08-01", freq="MS")
    frame = pd.DataFrame({
        "date": list(months) + [pd.Timestamp("2020-07-01")],
        "ticker": ["NVDA"] * len(months) + ["META"],
    })

    selected = module.nvda_gap_mask(frame)
    assert set(frame.loc[selected, "date"].dt.strftime("%Y-%m")) == set(
        ["2020-07", "2020-08", "2020-10", "2020-12",
         "2021-01", "2021-02", "2021-03", "2021-04",
         "2021-05", "2021-06", "2021-07"]
    )
    assert not selected.iloc[-1]


@pytest.mark.parametrize("option", ["--exclude-ticker", "--mask-nvda-gap"])
def test_new_variants_cannot_write_primary_panel(panel_builder, option):
    module, root, _, _ = panel_builder
    args = [option, "META"] if option == "--exclude-ticker" else [option]
    with pytest.raises(SystemExit):
        module.main(args)
    assert not (root / "panel_phase2.parquet").exists()


def test_exclude_unknown_ticker_is_rejected(panel_builder):
    module, root, _, _ = panel_builder
    output = root / "panel_missing.parquet"
    with pytest.raises(SystemExit):
        module.main(["--exclude-ticker", "UNKNOWN", "--output-panel", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("args", [
    ["--exclude-ticker", "META"],
    ["--mask-nvda-gap"],
])
def test_new_variants_preserve_existing_output(panel_builder, args):
    module, root, _, _ = panel_builder
    output = root / "variant.parquet"
    output.write_bytes(b"existing")
    with pytest.raises(SystemExit):
        module.main([*args, "--output-panel", str(output)])
    assert output.read_bytes() == b"existing"


@pytest.mark.parametrize("args", [
    ["--exclude-ticker", "META"],
    ["--mask-nvda-gap"],
])
def test_new_variants_clean_up_failed_write(panel_builder, monkeypatch, args):
    module, root, _, _ = panel_builder
    output = root / "variant.parquet"

    def fail_write(panel, file, *args, **kwargs):
        file.write(b"partial")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        module.main([*args, "--output-panel", str(output)])
    assert not output.exists()


def test_mask_without_gap_rows_is_rejected(panel_builder):
    module, root, _, _ = panel_builder
    output = root / "panel_no_nvda.parquet"
    with pytest.raises(SystemExit):
        module.main([
            "--exclude-ticker", "NVDA", "--mask-nvda-gap",
            "--output-panel", str(output),
        ])
    assert not output.exists()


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
