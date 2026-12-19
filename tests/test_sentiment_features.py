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
def sentiment(tmp_path, monkeypatch):
    dates = pd.bdate_range("2019-03-04", periods=8)
    tickers = [f"T{i:02d}" for i in range(30)]
    rows = [
        (f"{i}-{j}", date, ticker)
        for i, date in enumerate(dates)
        for j, ticker in enumerate(tickers)
        if i % 2 == 0 or j < 15
    ]
    news = pd.DataFrame(rows, columns=["news_id", "feature_date", "ticker"])
    news_path = tmp_path / "news.parquet"
    news.to_parquet(news_path, index=False)
    scores = pd.DataFrame({"news_id": news["news_id"], "score": 0.5})
    scores.to_parquet(tmp_path / "finbert_scores.parquet", index=False)
    pd.DataFrame(
        [(date, ticker) for date in dates for ticker in tickers],
        columns=["date", "ticker"],
    ).to_parquet(tmp_path / "f0_ranked.parquet", index=False)
    coverage = pd.DataFrame(
        [
            (date, ticker, int(i % 2 == 0 or j < 15))
            for i, date in enumerate(dates)
            for j, ticker in enumerate(tickers)
        ],
        columns=["trading_day", "ticker", "has_news"],
    )
    coverage.to_csv(tmp_path / "coverage.csv", index=False)

    config = types.ModuleType("config")
    config.FEATURES_OUT = tmp_path
    config.NEWS = news_path
    config.NEWS_COVERAGE = tmp_path / "coverage.csv"
    config.FIRST_LSTM_INPUT_DATE = dates[0]
    config.FIRST_MODEL_DATE = dates[0]
    config.SENT_WINDOW = 60
    config.SENT_MIN_PERIODS = 20
    config.trading_dates = lambda: dates
    monkeypatch.setitem(sys.modules, "config", config)
    script = Path(__file__).resolve().parents[1] / "features" / "04_sentiment_features.py"
    spec = importlib.util.spec_from_file_location("sentiment_feature_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tmp_path, dates, tickers, scores


def test_default_outputs_match_pre_change_golden(sentiment):
    module, root, dates, tickers, _ = sentiment
    module.main([])

    # Golden rows captured from the pre-change script on these synthetic inputs.
    raw_rows = []
    ranked_rows = []
    for i, date in enumerate(dates):
        for j, ticker in enumerate(tickers):
            has_news = float(i % 2 == 0 or j < 15)
            days = float(not has_news)
            undefined = int(has_news and (i < 4 if j < 15 else i < 8))
            common = [ticker, date, 0.0, 0.0, 0.0, 0.0]
            raw_rows.append(common + [days, has_news, undefined])
            rank_days = 0.0 if i % 2 == 0 else (-0.25 if j < 15 else 0.25)
            ranked_rows.append(common + [rank_days, has_news])
    columns = [
        "ticker", "date", "sent_mean", "sent_ewm5", "sent_mom", "abn_count",
        "days_since_news", "has_news",
    ]
    expected_raw = pd.DataFrame(raw_rows, columns=columns + ["z_undefined"])
    expected_ranked = pd.DataFrame(ranked_rows, columns=columns)
    assert_frame_equal(pd.read_parquet(root / "f1_sent_raw.parquet"), expected_raw)
    assert_frame_equal(pd.read_parquet(root / "f1_sent_ranked.parquet"), expected_ranked)


def test_suffix_uses_alternate_scores_and_preserves_primary_files(sentiment):
    module, root, _, _, scores = sentiment
    primary = [root / "f1_sent_raw.parquet", root / "f1_sent_ranked.parquet"]
    for path in primary:
        path.write_bytes(b"primary")
    alternate = root / "alternate.parquet"
    scores["score"] = np.arange(len(scores), dtype=float) / len(scores)
    scores.to_parquet(alternate, index=False)

    module.main(["--scores-file", str(alternate), "--output-suffix", "tone"])

    raw = pd.read_parquet(root / "f1_sent_raw_tone.parquet")
    ranked = pd.read_parquet(root / "f1_sent_ranked_tone.parquet")
    assert len(raw) == len(ranked) == 240
    assert (raw["sent_mean"] != 0).any()
    assert [path.read_bytes() for path in primary] == [b"primary", b"primary"]


@pytest.mark.parametrize("output", ["raw", "ranked"])
@pytest.mark.parametrize("kind", ["file", "symlink", "dangling_symlink", "hardlink"])
@pytest.mark.parametrize("suffix", ["", "_tone"])
def test_existing_output_is_never_overwritten_or_deleted(sentiment, output, kind, suffix):
    module, root, _, _, _ = sentiment
    target = root / f"f1_sent_{output}{suffix}.parquet"
    original = root / "original"
    original.write_bytes(b"keep")
    if kind == "file":
        target.write_bytes(b"keep")
    elif kind == "symlink":
        target.symlink_to(original)
    elif kind == "dangling_symlink":
        target.symlink_to(root / "missing")
    else:
        os.link(original, target)

    with pytest.raises(SystemExit):
        module.main(["--output-suffix", "tone"] if suffix else [])

    assert original.read_bytes() == b"keep"
    if "symlink" in kind:
        assert target.is_symlink()
    else:
        assert target.read_bytes() == b"keep"
    other = "ranked" if output == "raw" else "raw"
    assert not (root / f"f1_sent_{other}{suffix}.parquet").exists()


def test_suffixed_symlink_to_primary_is_refused(sentiment):
    module, root, _, _, _ = sentiment
    primary = root / "f1_sent_raw.parquet"
    primary.write_bytes(b"primary")
    (root / "f1_sent_raw_tone.parquet").symlink_to(primary)

    with pytest.raises(SystemExit):
        module.main(["--output-suffix", "tone"])

    assert primary.read_bytes() == b"primary"
    assert (root / "f1_sent_raw_tone.parquet").is_symlink()
    assert not (root / "f1_sent_ranked_tone.parquet").exists()


def test_alternate_scores_require_suffix(sentiment):
    module, root, _, _, _ = sentiment
    with pytest.raises(SystemExit):
        module.main(["--scores-file", str(root / "alternate.parquet")])
    assert not (root / "f1_sent_raw.parquet").exists()
    assert not (root / "f1_sent_ranked.parquet").exists()


@pytest.mark.parametrize("suffix", ["", ".", "../other", "two words", "töne"])
def test_invalid_suffix_is_refused(sentiment, suffix):
    module, root, _, _, _ = sentiment
    with pytest.raises(SystemExit):
        module.main(["--output-suffix", suffix])
    assert not (root / "f1_sent_raw.parquet").exists()
    assert not (root / "f1_sent_ranked.parquet").exists()


@pytest.mark.parametrize("failed_write", [1, 2])
def test_failed_write_removes_created_outputs(sentiment, monkeypatch, failed_write):
    module, root, _, _, _ = sentiment
    original = pd.DataFrame.to_parquet
    calls = 0

    def fail_write(frame, file, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failed_write:
            file.write(b"partial")
            raise OSError("synthetic write failure")
        return original(frame, file, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        module.main(["--output-suffix", "tone"])
    assert not (root / "f1_sent_raw_tone.parquet").exists()
    assert not (root / "f1_sent_ranked_tone.parquet").exists()


def test_collision_during_creation_preserves_other_file(sentiment, monkeypatch):
    module, root, _, _, _ = sentiment
    ranked = root / "f1_sent_ranked_tone.parquet"
    original = Path.open

    def collide(path, mode="r", *args, **kwargs):
        if path == ranked and mode == "xb":
            path.write_bytes(b"other process")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", collide)
    with pytest.raises(FileExistsError):
        module.main(["--output-suffix", "tone"])
    assert ranked.read_bytes() == b"other process"
    assert not (root / "f1_sent_raw_tone.parquet").exists()


def test_cleanup_does_not_remove_replaced_output(sentiment, monkeypatch):
    module, root, _, _, _ = sentiment
    raw = root / "f1_sent_raw_tone.parquet"

    def replace_and_fail(frame, file, *args, **kwargs):
        raw.unlink()
        raw.write_bytes(b"other process")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", replace_and_fail)
    with pytest.raises(OSError, match="synthetic write failure"):
        module.main(["--output-suffix", "tone"])
    assert raw.read_bytes() == b"other process"
    assert not (root / "f1_sent_ranked_tone.parquet").exists()
