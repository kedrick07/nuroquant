NVDA_GAP_MONTHS = (
    "2020-07", "2020-08", "2020-10", "2020-12",
    "2021-01", "2021-02", "2021-03", "2021-04",
    "2021-05", "2021-06", "2021-07",
)


def nvda_gap_mask(panel):
    return (panel["ticker"].eq("NVDA")
            & panel["date"].dt.strftime("%Y-%m").isin(NVDA_GAP_MONTHS))
