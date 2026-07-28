"""Tests for CharacterTokenizer class in tokenizer.tokenizer."""

import json
from pathlib import Path

import pytest

from tokenizer.tokenizer import CharacterTokenizer
from tokenizer.vocabulary import Vocabulary


def test_tokenizer_initialization() -> None:
    """Verify tokenizer initializes with standard special tokens."""
    tokenizer = CharacterTokenizer()
    assert len(tokenizer.vocab) == 4
    assert tokenizer.vocab.get_token(0) == "<PAD>"


def test_build_vocabulary() -> None:
    """Verify that build deterministic constructs the vocabulary."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("hello")

    # "hello" has unique characters 'h', 'e', 'l', 'o'
    # Sorted order is 'e', 'h', 'l', 'o'
    # Reserved special tokens occupy 0 to 3
    # Expected: 'e' -> 4, 'h' -> 5, 'l' -> 6, 'o' -> 7
    assert tokenizer.vocab.get_id("e") == 4
    assert tokenizer.vocab.get_id("h") == 5
    assert tokenizer.vocab.get_id("l") == 6
    assert tokenizer.vocab.get_id("o") == 7
    assert len(tokenizer.vocab) == 8


def test_encode_decode() -> None:
    """Verify standard encode and decode."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("hello world")

    text = "hello"
    ids = tokenizer.encode(text)
    assert len(ids) == len(text)

    decoded = tokenizer.decode(ids)
    assert decoded == text


def test_encode_with_special_tokens() -> None:
    """Verify encode with BOS and EOS flags."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("abc")

    ids = tokenizer.encode("ab", bos=True, eos=True)
    assert ids[0] == Vocabulary.BOS_ID
    assert ids[-1] == Vocabulary.EOS_ID
    assert len(ids) == 4


def test_decode_skip_special() -> None:
    """Verify decoding with skip_special option."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("abc")

    # Encode with BOS and EOS
    ids = tokenizer.encode("ab", bos=True, eos=True)
    assert tokenizer.decode(ids, skip_special=False) == "<BOS>ab<EOS>"
    assert tokenizer.decode(ids, skip_special=True) == "ab"


def test_unknown_characters() -> None:
    """Verify unknown characters encode to <UNK>."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("abc")

    # 'z' is not in vocabulary, should map to 1 (<UNK>)
    ids = tokenizer.encode("azb")
    assert ids[1] == Vocabulary.UNK_ID

    decoded = tokenizer.decode(ids)
    assert decoded == "a<UNK>b"

    # Decode with skip_special should omit the <UNK>
    assert tokenizer.decode(ids, skip_special=True) == "ab"


def test_decode_invalid_id() -> None:
    """Verify decoding raises ValueError on invalid/out-of-range token IDs."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("a")

    with pytest.raises(ValueError, match="Invalid token ID 999 found during decoding."):
        tokenizer.decode([4, 999])


def test_empty_input() -> None:
    """Verify behavior on empty input encoding and decoding."""
    tokenizer = CharacterTokenizer()
    tokenizer.build("abc")

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""

    # Empty with BOS/EOS
    assert tokenizer.encode("", bos=True, eos=True) == [
        Vocabulary.BOS_ID,
        Vocabulary.EOS_ID,
    ]


def test_unicode_support() -> None:
    """Verify character tokenizer works seamlessly with Unicode characters."""
    tokenizer = CharacterTokenizer()
    unicode_text = "こんにちは世界 🌍 Python 💻"
    tokenizer.build(unicode_text)

    ids = tokenizer.encode(unicode_text)
    decoded = tokenizer.decode(ids)
    assert decoded == unicode_text


def test_save_and_load(tmp_path: Path) -> None:
    """Verify saving and loading of vocabulary to/from JSON."""
    vocab_file = tmp_path / "vocab.json"

    tokenizer = CharacterTokenizer()
    tokenizer.build("hello")
    tokenizer.save(vocab_file)

    assert vocab_file.is_file()

    # Create a new tokenizer and load the saved vocab
    new_tokenizer = CharacterTokenizer()
    new_tokenizer.load(vocab_file)

    assert len(new_tokenizer.vocab) == len(tokenizer.vocab)
    assert new_tokenizer.encode("hello") == tokenizer.encode("hello")


def test_load_nonexistent_file() -> None:
    """Verify load raises FileNotFoundError when file doesn't exist."""
    tokenizer = CharacterTokenizer()
    with pytest.raises(FileNotFoundError, match="Vocabulary file not found"):
        tokenizer.load("nonexistent_vocab_file_12345.json")


def test_load_invalid_json(tmp_path: Path) -> None:
    """Verify loading invalid JSON raises ValueError."""
    vocab_file = tmp_path / "invalid.json"
    vocab_file.write_text("{ invalid json: ", encoding="utf-8")

    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="Failed to parse vocabulary file as JSON"):
        tokenizer.load(vocab_file)


def test_load_non_object_json(tmp_path: Path) -> None:
    """Verify loading a non-object JSON array raises ValueError."""
    vocab_file = tmp_path / "list.json"
    vocab_file.write_text("[1, 2, 3]", encoding="utf-8")

    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="Failed to parse vocabulary file as JSON"):
        tokenizer.load(vocab_file)


def test_load_invalid_types_json(tmp_path: Path) -> None:
    """Verify loading a JSON object with incorrect value types raises ValueError."""
    vocab_file = tmp_path / "bad_types.json"
    vocab_data = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "a": "not_an_int",
    }
    with vocab_file.open("w", encoding="utf-8") as f:
        json.dump(vocab_data, f)

    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="Vocabulary JSON values must be integers"):
        tokenizer.load(vocab_file)


def test_load_missing_special_token(tmp_path: Path) -> None:
    """Verify loading a JSON object with a missing special token raises ValueError."""
    vocab_file = tmp_path / "missing_special.json"
    vocab_data = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        # Missing <EOS>
    }
    with vocab_file.open("w", encoding="utf-8") as f:
        json.dump(vocab_data, f)

    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="Failed to parse vocabulary file as JSON"):
        tokenizer.load(vocab_file)
