"""Score the registered FNSPID summary variant without changing primary outputs."""

import hashlib
import json
import os
import re
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEWS = ROOT / "data/news/news_final30.parquet"
EXTRACT = ROOT / "data/news/fnspid/processed/fnspid_final30.csv"
SCORES = ROOT / "data/features/finbert_scores_summary_extra.parquet"
METADATA = ROOT / "results/finbert_summary_extra_run.json"
PRIMARY_SCORES = ROOT / "data/features/finbert_scores.parquet"
PRIMARY_METADATA = ROOT / "results/finbert_run.json"
MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
MAX_LENGTH = 160
EXPECTED_FNSPID_ROWS = 139_075
BATCH_SIZE = 128


def _normalized_title(value):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(value).lower())).strip()


def prepare_news(news, extract, expected_fnspid_rows=EXPECTED_FNSPID_ROWS):
    """Recover summaries with the original cleaning and retained article keys."""
    news = news.copy()
    if news["news_id"].isna().any() or not news["news_id"].is_unique:
        raise ValueError("news_id must be non-null and unique")
    if news[["feature_date", "ticker", "published_utc", "text"]].isna().any().any():
        raise ValueError("news dates, tickers and texts must be non-null")
    if not news["source"].isin(["fnspid", "nyt"]).all():
        raise ValueError("news contains an unsupported source")
    news["published_utc"] = pd.to_datetime(news["published_utc"])
    if news["published_utc"].isna().any():
        raise ValueError("news contains invalid publication dates")
    fnspid = news["source"].eq("fnspid")
    if int(fnspid.sum()) != expected_fnspid_rows:
        raise ValueError(f"expected {expected_fnspid_rows} retained FNSPID rows")
    news["primary_text"] = news["text"].astype(str).str.strip()
    if news["primary_text"].eq("").any():
        raise ValueError("news contains empty text")

    extract = extract.copy()
    extract["published_utc"] = pd.to_datetime(extract["published_utc"])
    if extract[["ticker", "published_utc"]].isna().any().any():
        raise ValueError("extract contains missing tickers or publication dates")
    extract["title"] = extract["title"].astype(str).str.strip()
    extract = extract[extract["title"].str.len() >= 15].copy()
    if extract["url"].notna().any():
        extract = extract.drop_duplicates(["ticker", "url"], keep="first")
    extract["day"] = extract["published_utc"].dt.normalize()
    extract["normalized_title"] = extract["title"].map(_normalized_title)
    extract = extract.drop_duplicates(
        ["ticker", "day", "normalized_title"], keep="first"
    ).rename(columns={"title": "text"})

    keys = ["ticker", "published_utc", "text"]
    matched = news.loc[fnspid, keys].merge(
        extract[keys + ["summary_extra"]], on=keys, how="left",
        validate="one_to_one", indicator=True, sort=False,
    )
    if not matched["_merge"].eq("both").all():
        raise ValueError("not every retained FNSPID article matched the extract")
    summary = matched["summary_extra"].fillna("").astype(str).str.strip()
    has_summary = summary.ne("").to_numpy()
    titles = news.loc[fnspid, "primary_text"].to_numpy()
    texts = titles.copy()
    texts[has_summary] = titles[has_summary] + ". " + summary.to_numpy()[has_summary]
    news.loc[fnspid, "text"] = texts
    return news, int(has_summary.sum())


def score_news(news, tokenizer, model, device="cuda", batch_size=BATCH_SIZE):
    """Run the pinned model and preserve input identifiers and feature dates."""
    import torch

    titles = news.loc[news["source"].eq("fnspid"), "primary_text"].tolist()
    for i in range(0, len(titles), batch_size):
        encoded = tokenizer(titles[i:i + batch_size], truncation=False,
                            add_special_tokens=True)["input_ids"]
        if any(len(ids) > MAX_LENGTH for ids in encoded):
            raise ValueError("an FNSPID title would be truncated")

    labels = {value.lower(): key for key, value in model.config.id2label.items()}
    if set(labels) != {"positive", "negative", "neutral"}:
        raise ValueError("model labels do not match positive, negative and neutral")
    enc = tokenizer(news["text"].astype(str).str.strip().tolist(), truncation=True,
                    max_length=MAX_LENGTH, add_special_tokens=True)["input_ids"]
    if len(enc) != len(news):
        raise ValueError("tokenizer returned the wrong number of inputs")
    order = np.argsort([len(ids) for ids in enc])
    probs = np.zeros((len(enc), 3), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            batch = tokenizer.pad(
                {"input_ids": [enc[j] for j in idx]}, return_tensors="pt"
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            values = torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy()
            probs[idx] = values[:, [labels["positive"], labels["negative"], labels["neutral"]]]
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-2):
        raise ValueError("model produced invalid probabilities")
    scores = news[["news_id", "feature_date"]].copy()
    scores["p_pos"], scores["p_neg"], scores["p_neu"] = probs.T
    scores["score"] = scores["p_pos"] - scores["p_neg"]
    return scores


def _sha256(file):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def check_output_paths(scores_path, metadata_path, protected_paths):
    outputs = [Path(scores_path), Path(metadata_path)]
    resolved = [path.resolve() for path in outputs]
    if len(set(resolved)) != len(outputs) or set(resolved) & {
        Path(path).resolve() for path in protected_paths
    }:
        raise ValueError("outputs must be separate from each other and primary files")
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"output already exists: {path}")


def write_outputs(scores, metadata, scores_path, metadata_path, protected_paths):
    """Create both outputs exclusively and remove only files created on failure."""
    check_output_paths(scores_path, metadata_path, protected_paths)
    created = []
    try:
        with ExitStack() as stack:
            files = []
            for path in (scores_path, metadata_path):
                path = Path(path)
                file = stack.enter_context(path.open("x+b"))
                created.append((path, os.fstat(file.fileno())))
                files.append(file)
            scores.to_parquet(files[0], index=False)
            files[0].flush()
            files[0].seek(0)
            metadata = {**metadata, "scores_sha256": _sha256(files[0])}
            files[1].write(json.dumps(metadata, indent=2).encode("utf-8"))
            files[1].flush()
    except BaseException as error:
        for path, original in reversed(created):
            try:
                current = path.stat(follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (original.st_dev, original.st_ino):
                    path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                error.add_note(f"Could not remove {path}: {cleanup_error}")
        raise
    return metadata


def main():
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    protected = (NEWS, EXTRACT, PRIMARY_SCORES, PRIMARY_METADATA)
    check_output_paths(SCORES, METADATA, protected)
    news = pd.read_parquet(NEWS)
    extract = pd.read_csv(EXTRACT, parse_dates=["published_utc"])
    prepared, n_summaries = prepare_news(
        news, extract, expected_fnspid_rows=EXPECTED_FNSPID_ROWS
    )
    token = os.environ.get("HUGGINGFACE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=token)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, token=token
    ).half().cuda().eval()
    start = time.time()
    scores = score_news(prepared, tokenizer, model)
    metadata = write_outputs(scores, {
        "model": MODEL, "revision": REVISION, "max_length": MAX_LENGTH,
        "n_scored": len(scores), "n_fnspid": EXPECTED_FNSPID_ROWS,
        "n_summaries": n_summaries, "seconds": round(time.time() - start),
        "torch": torch.__version__, "transformers": transformers.__version__,
    }, SCORES, METADATA, protected)
    print(f"Scored {len(scores)} articles; scores SHA-256: {metadata['scores_sha256']}")


if __name__ == "__main__":
    main()
