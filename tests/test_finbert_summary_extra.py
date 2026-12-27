import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

scorer = importlib.import_module("features.13_score_finbert_summary_extra")


class FakeTokenizer:
    def __call__(self, texts, truncation, add_special_tokens, max_length=None):
        ids = [[101] + [ord(c) for c in text] + [102] for text in texts]
        if truncation:
            ids = [row[:max_length] for row in ids]
        return {"input_ids": ids}

    def pad(self, inputs, return_tensors):
        return {"input_ids": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(row) for row in inputs["input_ids"]],
            batch_first=True,
        )}


class FakeModel:
    config = SimpleNamespace(id2label={0: "negative", 1: "neutral", 2: "positive"})

    def half(self):
        return self

    def cuda(self):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids):
        values = input_ids.sum(dim=1).float() / 1000
        return SimpleNamespace(logits=torch.stack(
            [-values, torch.zeros_like(values), values], dim=1
        ))


@pytest.fixture
def articles():
    news = pd.DataFrame([
        {"news_id": "n1", "source": "fnspid", "ticker": "AAA",
         "published_utc": "2020-01-02", "feature_date": "2020-01-03",
         "text": "A sufficiently long title"},
        {"news_id": "n2", "source": "nyt", "ticker": "AAA",
         "published_utc": "2020-01-02", "feature_date": "2020-01-02",
         "text": "NYT headline and abstract"},
        {"news_id": "n3", "source": "fnspid", "ticker": "BBB",
         "published_utc": "2020-01-03", "feature_date": "2020-01-06",
         "text": "Another sufficiently long title"},
    ])
    extract = pd.DataFrame([
        {"ticker": "AAA", "published_utc": "2020-01-02", "url": "url-a",
         "title": " A sufficiently long title ", "summary_extra": " Summary A "},
        {"ticker": "AAA", "published_utc": "2020-01-02", "url": "url-a",
         "title": "A different duplicate title", "summary_extra": "wrong"},
        {"ticker": "AAA", "published_utc": "2020-01-02", "url": "url-other",
         "title": "A sufficiently long TITLE!", "summary_extra": "wrong"},
        {"ticker": "BBB", "published_utc": "2020-01-03", "url": "url-b",
         "title": "Another sufficiently long title", "summary_extra": "  "},
        {"ticker": "CCC", "published_utc": "2020-01-03", "url": "url-c",
         "title": "short", "summary_extra": "not retained"},
    ])
    return news, extract


def test_prepare_news_preserves_ids_dates_order_and_nyt(articles):
    news, extract = articles
    prepared, count = scorer.prepare_news(news, extract, expected_fnspid_rows=2)
    assert count == 1
    assert prepared["news_id"].tolist() == ["n1", "n2", "n3"]
    assert prepared["feature_date"].tolist() == news["feature_date"].tolist()
    assert prepared["text"].tolist() == [
        "A sufficiently long title. Summary A",
        "NYT headline and abstract",
        "Another sufficiently long title",
    ]


@pytest.mark.parametrize("defect", ["missing", "duplicate", "count", "id"])
def test_prepare_news_rejects_unmatched_or_duplicate_articles(articles, defect):
    news, extract = articles
    if defect == "missing":
        extract = extract[extract["ticker"] != "BBB"]
    elif defect == "duplicate":
        news = pd.concat([news, news.iloc[[0]].assign(news_id="other")])
    elif defect == "id":
        news.loc[1, "news_id"] = news.loc[0, "news_id"]
    expected = 3 if defect == "count" else int(news["source"].eq("fnspid").sum())
    with pytest.raises(ValueError):
        scorer.prepare_news(news, extract, expected_fnspid_rows=expected)


def test_score_news_keeps_alignment_and_computes_probability_difference(articles):
    news, extract = articles
    prepared, _ = scorer.prepare_news(news, extract, expected_fnspid_rows=2)
    scores = scorer.score_news(prepared, FakeTokenizer(), FakeModel(), device="cpu", batch_size=2)
    assert scores["news_id"].tolist() == news["news_id"].tolist()
    assert scores["feature_date"].tolist() == news["feature_date"].tolist()
    np.testing.assert_allclose(scores["score"], scores["p_pos"] - scores["p_neg"])
    expected = []
    for text in prepared["text"]:
        value = sum([101] + [ord(c) for c in text] + [102]) / 1000
        probabilities = torch.softmax(torch.tensor([-value, 0, value]), dim=0)
        expected.append(float(probabilities[2] - probabilities[0]))
    np.testing.assert_allclose(scores["score"], expected, rtol=1e-6)


def test_score_news_rejects_truncated_titles(articles):
    news, extract = articles
    prepared, _ = scorer.prepare_news(news, extract, expected_fnspid_rows=2)
    prepared.loc[0, "primary_text"] = "x" * 200

    class LongTokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [list(range(len(text) + 2)) for text in texts]}

    with pytest.raises(ValueError, match="title would be truncated"):
        scorer.score_news(prepared, LongTokenizer(), None, device="cpu")


def test_score_news_truncates_summary_after_title(articles):
    news, extract = articles
    extract.loc[0, "summary_extra"] = "z" * 300
    prepared, _ = scorer.prepare_news(news, extract, expected_fnspid_rows=2)

    class RecordingTokenizer(FakeTokenizer):
        def __call__(self, texts, truncation, add_special_tokens, max_length=None):
            result = super().__call__(texts, truncation, add_special_tokens, max_length)
            if truncation:
                self.encoded = result["input_ids"]
            return result

    tokenizer = RecordingTokenizer()
    scorer.score_news(prepared, tokenizer, FakeModel(), device="cpu")
    title = prepared.loc[0, "primary_text"]
    assert tokenizer.encoded[0][:len(title) + 1] == [101] + [ord(c) for c in title]
    assert len(tokenizer.encoded[0]) == scorer.MAX_LENGTH
    assert len(tokenizer.encoded[0]) < len(prepared.loc[0, "text"]) + 2


def test_outputs_are_exclusive_and_record_exact_hash(tmp_path):
    scores = pd.DataFrame({"news_id": ["n1"], "score": [0.2]})
    output = tmp_path / "variant.parquet"
    metadata = tmp_path / "variant.json"
    primary = tmp_path / "primary.parquet"
    primary.write_bytes(b"primary remains unchanged")

    result = scorer.write_outputs(scores, {"model": "synthetic"}, output, metadata, [primary])
    expected = hashlib.sha256(output.read_bytes()).hexdigest()
    assert result["scores_sha256"] == expected
    assert json.loads(metadata.read_text())["scores_sha256"] == expected
    pd.testing.assert_frame_equal(pd.read_parquet(output), scores)
    with pytest.raises(FileExistsError):
        scorer.write_outputs(scores, {}, output, metadata, [primary])
    with pytest.raises(ValueError, match="primary files"):
        scorer.write_outputs(scores, {}, primary, tmp_path / "other.json", [primary])
    assert primary.read_bytes() == b"primary remains unchanged"


def test_existing_metadata_blocks_output_without_modifying_it(tmp_path):
    scores = pd.DataFrame({"news_id": ["n1"], "score": [0.2]})
    output = tmp_path / "variant.parquet"
    metadata = tmp_path / "variant.json"
    metadata.write_bytes(b"existing metadata")
    with pytest.raises(FileExistsError):
        scorer.write_outputs(scores, {}, output, metadata, [])
    assert not output.exists()
    assert metadata.read_bytes() == b"existing metadata"


def test_output_failure_preserves_existing_and_removes_created_file(tmp_path, monkeypatch):
    scores = pd.DataFrame({"news_id": ["n1"], "score": [0.2]})
    output = tmp_path / "variant.parquet"
    metadata = tmp_path / "variant.json"

    def fail_write(*args, **kwargs):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(scores, "to_parquet", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        scorer.write_outputs(scores, {}, output, metadata, [])
    assert not output.exists()
    assert not metadata.exists()


def test_main_uses_only_synthetic_files_and_records_metadata(articles, tmp_path, monkeypatch):
    import transformers

    news, extract = articles
    news_path = tmp_path / "news.parquet"
    extract_path = tmp_path / "extract.csv"
    scores_path = tmp_path / "variant.parquet"
    metadata_path = tmp_path / "variant.json"
    primary = tmp_path / "primary.parquet"
    primary_meta = tmp_path / "primary.json"
    news.to_parquet(news_path, index=False)
    extract.to_csv(extract_path, index=False)
    primary.write_bytes(b"primary scores")
    primary_meta.write_bytes(b"primary metadata")
    for name, value in {
        "NEWS": news_path, "EXTRACT": extract_path, "SCORES": scores_path,
        "METADATA": metadata_path, "PRIMARY_SCORES": primary,
        "PRIMARY_METADATA": primary_meta, "EXPECTED_FNSPID_ROWS": 2,
    }.items():
        monkeypatch.setattr(scorer, name, value)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    calls = []

    def tokenizer_loader(name, revision, token):
        calls.append(("tokenizer", name, revision, token))
        return FakeTokenizer()

    def model_loader(name, revision, token):
        calls.append(("model", name, revision, token))
        return FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", model_loader
    )
    actual_score = scorer.score_news
    monkeypatch.setattr(
        scorer, "score_news",
        lambda frame, tokenizer, model: actual_score(frame, tokenizer, model, device="cpu"),
    )
    scorer.main()
    assert calls == [
        ("tokenizer", scorer.MODEL, scorer.REVISION, None),
        ("model", scorer.MODEL, scorer.REVISION, None),
    ]
    result = pd.read_parquet(scores_path)
    assert result["news_id"].tolist() == news["news_id"].tolist()
    assert result["feature_date"].tolist() == news["feature_date"].tolist()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["scores_sha256"] == hashlib.sha256(scores_path.read_bytes()).hexdigest()
    assert (metadata["n_scored"], metadata["n_fnspid"], metadata["n_summaries"]) == (3, 2, 1)
    assert primary.read_bytes() == b"primary scores"
    assert primary_meta.read_bytes() == b"primary metadata"
