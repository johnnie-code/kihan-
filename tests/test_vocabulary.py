"""Tests for Vocabulary class in tokenizer.vocabulary."""

import pytest

from tokenizer.vocabulary import Vocabulary


def test_special_tokens_initialization() -> None:
    """Verify that a newly initialized vocabulary has required special tokens."""
    vocab = Vocabulary()
    assert len(vocab) == 4
    assert vocab.get_id(Vocabulary.PAD_TOKEN) == Vocabulary.PAD_ID
    assert vocab.get_id(Vocabulary.UNK_TOKEN) == Vocabulary.UNK_ID
    assert vocab.get_id(Vocabulary.BOS_TOKEN) == Vocabulary.BOS_ID
    assert vocab.get_id(Vocabulary.EOS_TOKEN) == Vocabulary.EOS_ID

    assert vocab.get_token(Vocabulary.PAD_ID) == Vocabulary.PAD_TOKEN
    assert vocab.get_token(Vocabulary.UNK_ID) == Vocabulary.UNK_TOKEN
    assert vocab.get_token(Vocabulary.BOS_ID) == Vocabulary.BOS_TOKEN
    assert vocab.get_token(Vocabulary.EOS_ID) == Vocabulary.EOS_TOKEN


def test_add_token() -> None:
    """Verify that adding tokens correctly assigns consecutive integer IDs."""
    vocab = Vocabulary()
    id1 = vocab.add_token("a")
    id2 = vocab.add_token("b")
    id3 = vocab.add_token("a")  # Duplicate

    assert id1 == 4
    assert id2 == 5
    assert id3 == 4
    assert len(vocab) == 6

    assert vocab.get_token(4) == "a"
    assert vocab.get_token(5) == "b"


def test_get_id_unknown() -> None:
    """Verify that looking up a missing token returns the UNK token ID."""
    vocab = Vocabulary()
    assert vocab.get_id("nonexistent") == Vocabulary.UNK_ID


def test_get_token_invalid() -> None:
    """Verify that looking up an invalid token ID raises KeyError."""
    vocab = Vocabulary()
    with pytest.raises(KeyError, match="ID 999 not found in vocabulary."):
        vocab.get_token(999)


def test_to_dict() -> None:
    """Verify that exporting to dictionary works as expected."""
    vocab = Vocabulary()
    vocab.add_token("x")
    mapping = vocab.to_dict()
    assert mapping == {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "x": 4,
    }


def test_from_dict_valid() -> None:
    """Verify loading from a valid dictionary."""
    mapping = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "h": 4,
        "e": 5,
    }
    vocab = Vocabulary.from_dict(mapping)
    assert len(vocab) == 6
    assert vocab.get_id("h") == 4
    assert vocab.get_token(5) == "e"


def test_from_dict_missing_special() -> None:
    """Verify that from_dict raises ValueError if a special token is missing."""
    mapping = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        # Missing <EOS>
    }
    with pytest.raises(ValueError, match="Missing required special token: '<EOS>'"):
        Vocabulary.from_dict(mapping)


def test_from_dict_incorrect_special_id() -> None:
    """Verify from_dict raises ValueError if a special token has incorrect ID."""
    mapping = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 9,  # Incorrect ID
    }
    with pytest.raises(ValueError, match="Special token '<EOS>' must have ID 3"):
        Vocabulary.from_dict(mapping)


def test_from_dict_duplicate_ids() -> None:
    """Verify that from_dict raises ValueError if there are duplicate IDs."""
    mapping = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "a": 4,
        "b": 4,  # Duplicate ID
    }
    with pytest.raises(ValueError, match="Vocabulary contains duplicate IDs."):
        Vocabulary.from_dict(mapping)


def test_from_dict_non_continuous_ids() -> None:
    """Verify that from_dict raises ValueError if IDs are not continuous."""
    mapping = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "a": 5,  # Missing 4
    }
    expected = "Vocabulary IDs must be a continuous sequence starting from 0."
    with pytest.raises(ValueError, match=expected):
        Vocabulary.from_dict(mapping)


def test_has_token() -> None:
    """Verify the has_token method."""
    vocab = Vocabulary()
    assert vocab.has_token("<PAD>") is True
    assert vocab.has_token("a") is False
    vocab.add_token("a")
    assert vocab.has_token("a") is True
