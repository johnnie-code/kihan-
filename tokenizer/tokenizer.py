"""Character-level tokenizer for Kihan.

This module provides the CharacterTokenizer class, which encodes text into a sequence
of token IDs and decodes token IDs back into text at the character level.
It builds, saves, and loads character vocabularies.
"""

import json
from pathlib import Path

from tokenizer.utils import load_json_file
from tokenizer.vocabulary import Vocabulary


class CharacterTokenizer:
    """A character-level tokenizer that maps characters to unique IDs and back."""

    def __init__(self, vocab: Vocabulary | None = None) -> None:
        """Initializes the CharacterTokenizer with an optional pre-existing vocabulary.

        Args:
            vocab: An optional Vocabulary instance. If not provided, a new empty
                vocabulary is initialized containing only the special tokens.
        """
        self._vocab = vocab if vocab is not None else Vocabulary()

    @property
    def vocab(self) -> Vocabulary:
        """Returns the underlying Vocabulary object."""
        return self._vocab

    def build(self, text: str) -> None:
        """Builds the vocabulary from all unique characters in the provided text.

        This method identifies unique characters, sorts them to ensure
        deterministic vocabulary construction, and registers them.

        Args:
            text: The text corpus to build the vocabulary from.
        """
        # Get unique characters that are not already present in vocabulary
        unique_chars = sorted(set(text))
        for char in unique_chars:
            self._vocab.add_token(char)

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        """Encodes a string of text into a list of integer token IDs.

        Any character in the input string that does not exist in the vocabulary
        is mapped to the <UNK> token ID.

        Args:
            text: The string text to encode.
            bos: If True, prepends the <BOS> token ID to the output.
            eos: If True, appends the <EOS> token ID to the output.

        Returns:
            A list of integer token IDs representing the characters.
        """
        encoded: list[int] = []
        if bos:
            encoded.append(Vocabulary.BOS_ID)

        for char in text:
            encoded.append(self._vocab.get_id(char))

        if eos:
            encoded.append(Vocabulary.EOS_ID)

        return encoded

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Decodes a list of token IDs back into a string.

        Args:
            ids: The list of token IDs to decode.
            skip_special: If True, removes special tokens (<PAD>, <UNK>, <BOS>, <EOS>)
                from the decoded string output.

        Returns:
            The decoded string.

        Raises:
            ValueError: If any ID in the input list does not exist in the vocabulary.
        """
        decoded_chars: list[str] = []
        special_token_ids = {
            Vocabulary.PAD_ID,
            Vocabulary.UNK_ID,
            Vocabulary.BOS_ID,
            Vocabulary.EOS_ID,
        }

        for token_id in ids:
            try:
                token = self._vocab.get_token(token_id)
            except KeyError as err:
                msg = f"Invalid token ID {token_id} found during decoding."
                raise ValueError(msg) from err

            if skip_special and token_id in special_token_ids:
                continue

            decoded_chars.append(token)

        return "".join(decoded_chars)

    def save(self, filepath: str | Path) -> None:
        """Saves the vocabulary as a JSON file.

        Args:
            filepath: The destination file path.
        """
        path = Path(filepath)
        # Ensure parent directories exist
        path.parent.mkdir(parents=True, exist_ok=True)

        vocab_data = self._vocab.to_dict()
        with path.open("w", encoding="utf-8") as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=4)

    def load(self, filepath: str | Path) -> None:
        """Loads the vocabulary from a JSON file.

        Args:
            filepath: The file path to load the vocabulary from.

        Raises:
            ValueError: If the file is not valid JSON, contains invalid mappings,
                or is missing required special tokens.
            FileNotFoundError: If the vocabulary file does not exist.
        """
        path = Path(filepath)
        try:
            data = load_json_file(path)
        except FileNotFoundError as err:
            msg = f"Vocabulary file not found at: {path}"
            raise FileNotFoundError(msg) from err
        except (ValueError, TypeError) as err:
            msg = f"Failed to parse vocabulary file as JSON: {path}"
            raise ValueError(msg) from err

        # Ensure keys are strings and values are integers
        mapping = {}
        for k, v in data.items():
            if not isinstance(v, int):
                msg = (
                    f"Vocabulary JSON values must be integers. "
                    f"Found {type(v)} for key '{k}'"
                )
                raise ValueError(msg)  # noqa: TRY004
            mapping[k] = v

        try:
            self._vocab = Vocabulary.from_dict(mapping)
        except ValueError as err:
            msg = f"Failed to parse vocabulary file as JSON: {path}"
            raise ValueError(msg) from err
