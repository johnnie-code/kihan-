"""Vocabulary management for Kihan's character-level tokenizer.

This module provides the Vocabulary class that maps unique characters/tokens
to integer IDs and vice versa. It enforces the preservation of special tokens:
<PAD>, <UNK>, <BOS>, and <EOS> at IDs 0, 1, 2, and 3 respectively.
"""

from typing import ClassVar


class Vocabulary:
    """Manages mapping between string tokens/characters and integer IDs."""

    # Special tokens and their fixed reserved IDs
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    SPECIAL_TOKENS: ClassVar[dict[str, int]] = {
        PAD_TOKEN: PAD_ID,
        UNK_TOKEN: UNK_ID,
        BOS_TOKEN: BOS_ID,
        EOS_TOKEN: EOS_ID,
    }

    def __init__(self) -> None:
        """Initializes the Vocabulary with the reserved special tokens."""
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}

        # Pre-populate special tokens
        for token, token_id in self.SPECIAL_TOKENS.items():
            self._token_to_id[token] = token_id
            self._id_to_token[token_id] = token

    def add_token(self, token: str) -> int:
        """Adds a token to the vocabulary if it is not already present.

        Args:
            token: The string token/character to add.

        Returns:
            The integer ID assigned to the token.
        """
        if token in self._token_to_id:
            return self._token_to_id[token]

        # Allocate the next available ID
        # Note: Since IDs start from 0 and include the 4 special tokens,
        # the next ID is always the current size of the vocabulary.
        next_id = len(self._token_to_id)
        self._token_to_id[token] = next_id
        self._id_to_token[next_id] = token
        return next_id

    def get_id(self, token: str) -> int:
        """Gets the ID of a token. Returns the <UNK> ID if not found.

        Args:
            token: The token/character to look up.

        Returns:
            The integer ID corresponding to the token.
        """
        return self._token_to_id.get(token, self.UNK_ID)

    def get_token(self, token_id: int) -> str:
        """Gets the token corresponding to an ID.

        Args:
            token_id: The integer ID to look up.

        Returns:
            The string token/character.

        Raises:
            KeyError: If the ID does not exist in the vocabulary.
        """
        if token_id not in self._id_to_token:
            msg = f"ID {token_id} not found in vocabulary."
            raise KeyError(msg)
        return self._id_to_token[token_id]

    def has_token(self, token: str) -> bool:
        """Checks if a token exists in the vocabulary.

        Args:
            token: The token/character to check.

        Returns:
            True if the token exists, False otherwise.
        """
        return token in self._token_to_id

    def to_dict(self) -> dict[str, int]:
        """Returns the token-to-ID mapping as a dictionary.

        Returns:
            A dictionary containing the mapping.
        """
        return dict(self._token_to_id)

    @classmethod
    def from_dict(cls, mapping: dict[str, int]) -> "Vocabulary":
        """Creates a Vocabulary instance from a dictionary mapping.

        The dictionary mapping must contain all the required special tokens
        with their designated IDs.

        Args:
            mapping: A dictionary containing the token-to-ID mapping.

        Returns:
            A new Vocabulary instance configured with the mapping.

        Raises:
            ValueError: If any required special token is missing or has an incorrect ID.
        """
        # Validate that all required special tokens are present and map to correct IDs
        for spec_token, expected_id in cls.SPECIAL_TOKENS.items():
            if spec_token not in mapping:
                msg = f"Missing required special token: '{spec_token}'"
                raise ValueError(msg)
            if mapping[spec_token] != expected_id:
                msg = (
                    f"Special token '{spec_token}' must have ID {expected_id}, "
                    f"but got {mapping[spec_token]}"
                )
                raise ValueError(msg)

        # Validate that all IDs from 0 to len(mapping) - 1 are present and unique
        ids = list(mapping.values())
        if len(ids) != len(set(ids)):
            msg = "Vocabulary contains duplicate IDs."
            raise ValueError(msg)

        expected_ids = set(range(len(mapping)))
        if set(ids) != expected_ids:
            msg = "Vocabulary IDs must be a continuous sequence starting from 0."
            raise ValueError(msg)

        vocab = cls()
        vocab._token_to_id = dict(mapping)
        vocab._id_to_token = {v: k for k, v in mapping.items()}
        return vocab

    def __len__(self) -> int:
        """Returns the total number of tokens in the vocabulary.

        Returns:
            The vocabulary size.
        """
        return len(self._token_to_id)
