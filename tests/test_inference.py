"""Exercise actual tokenization, batching, Torch and Transformers without downloads."""

import numpy as np
import pytest
import torch
from rag import models


@pytest.fixture
def tiny_models(tmp_path, monkeypatch):
    from transformers import (
        BertConfig,
        BertModel,
        BertForSequenceClassification,
        BertTokenizerFast,
    )
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Transformer, Pooling

    torch.manual_seed(207)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(models, "CACHE", tmp_path)
    monkeypatch.setattr(
        models,
        "CONFIG",
        {"models": {"tiny": ["local", "tiny"], "cross": ["local", "ce"]}, "batch": 2},
    )
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\nsky\n")
    tok = BertTokenizerFast(vocab_file=str(vocab))
    config = BertConfig(
        vocab_size=8,
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=64,
        num_labels=1,
    )
    for name, net in [
        ("backbone", BertModel(config)),
        ("ce", BertForSequenceClassification(config)),
    ]:
        tok.save_pretrained(tmp_path / name)
        net.save_pretrained(tmp_path / name)
    transformer = Transformer(str(tmp_path / "backbone"), max_seq_length=32)
    SentenceTransformer(modules=[transformer, Pooling(12)], device="cpu").save(
        str(tmp_path / "tiny")
    )


def test_real_encoder_batches(tiny_models):
    model = models.Encoder("tiny")
    v = model.encode(["red", "blue sky", "red"])
    assert v.shape == (3, 12) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(v[0], v[2], atol=1e-6)
    assert not np.allclose(v[0], v[1])


def test_real_joint_logits(tiny_models):
    reranker = models.CrossEncoder()
    scores = reranker("blue sky", ["red", "blue", "red"])
    assert len(scores) == 3 and all(np.isfinite(scores))
    assert scores[0] == pytest.approx(scores[2])
    assert scores[0] != scores[1]
