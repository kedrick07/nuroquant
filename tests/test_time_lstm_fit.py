import pandas as pd

from models import time_lstm_fit
from models.runner import F0


def small_panel():
    dates = pd.bdate_range("2019-01-01", periods=120)
    tickers = [f"T{i:02}" for i in range(30)]
    rows = []
    for date_idx, date in enumerate(dates):
        for ticker_idx, ticker in enumerate(tickers):
            rank = (ticker_idx - 14.5) / 30
            row = {
                "date": date,
                "ticker": ticker,
                "model_row": date_idx >= 20,
                "target_rank": rank if date_idx >= 20 else float("nan"),
            }
            row.update({feature: 0.01 * date_idx for feature in F0})
            rows.append(row)
    return pd.DataFrame(rows)


def test_timing_helper_invokes_one_fit_without_tracking(tmp_path, monkeypatch, capsys):
    panel = small_panel()
    panel_path = tmp_path / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    calls = []

    def fake_fit(train, validation, config, seed, **kwargs):
        calls.append((train, validation, config, seed))
        return None, {"fit_time_seconds": 1.25, "epochs_used": 3}

    monkeypatch.setattr(time_lstm_fit, "fit_lstm", fake_fit)
    result = time_lstm_fit.time_one_fit(
        "F0",
        panel_path=panel_path,
        device="cpu",
        first_input_date=pd.Timestamp(panel["date"].min()),
    )

    assert result["fit_time_seconds"] == 1.25
    assert len(calls) == 1
    assert "fit_seconds=1.250" in capsys.readouterr().out
