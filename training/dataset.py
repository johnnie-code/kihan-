"""Dataset pipeline, tokenization, and dynamic padding collator for Forge."""

import torch
from torch.utils.data import Dataset

from tokenizer.tokenizer import CharacterTokenizer


class CortexDataset(Dataset[list[int]]):
    """PyTorch Dataset that tokenizes and segments raw texts for training/validation."""

    def __init__(
        self,
        texts: list[str],
        tokenizer: CharacterTokenizer,
        *,
        max_seq_len: int = 512,
        chunk_mode: bool = True,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> None:
        """Initializes the CortexDataset.

        Args:
            texts: List of raw string documents.
            tokenizer: CharacterTokenizer instance.
            max_seq_len: Maximum sequence length for the training inputs.
            chunk_mode: If True, concatenates all tokenized texts and chunks them
                into blocks of size max_seq_len + 1. If False, treats each text
                as a separate document, truncating if necessary.
            add_bos: If True, prepends the <BOS> token to each text.
            add_eos: If True, appends the <EOS> token to each text.
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.chunk_mode = chunk_mode
        self.add_bos = add_bos
        self.add_eos = add_eos

        self.samples: list[list[int]] = []
        self._build_samples()

    def _build_samples(self) -> None:
        """Tokenizes and processes input texts into samples."""
        if not self.texts:
            return

        # Encode all documents
        tokenized_docs = [
            self.tokenizer.encode(text, bos=self.add_bos, eos=self.add_eos)
            for text in self.texts
            if text.strip()
        ]

        if self.chunk_mode:
            # Chunking mode: concatenate all documents, chunk to max_seq_len + 1
            all_tokens: list[int] = []
            for doc in tokenized_docs:
                all_tokens.extend(doc)

            # Define sequence window (max_seq_len + 1 so we can split into inputs/labels of max_seq_len)
            chunk_size = self.max_seq_len + 1
            for i in range(0, len(all_tokens), chunk_size):
                chunk = all_tokens[i : i + chunk_size]
                # Keep chunks of size at least 2 (need input and label target)
                if len(chunk) >= 2:
                    self.samples.append(chunk)
        else:
            # Document mode: keep each document separate
            for doc in tokenized_docs:
                item = doc
                if len(item) > self.max_seq_len + 1:
                    item = item[: self.max_seq_len + 1]
                if len(item) >= 2:
                    self.samples.append(item)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> list[int]:
        return self.samples[idx]


class CollateCausalLM:
    """Collator that dynamically pads token sequence chunks within a batch.

    Extracts input_ids and labels (shifted targets), and maps pad tokens in labels
    to an ignore index for the cross entropy loss.
    """

    def __init__(
        self, pad_token_id: int = 0, ignore_index: int = -100
    ) -> None:
        """Initializes the collator.

        Args:
            pad_token_id: Token ID used for padding.
            ignore_index: Target label value to ignore in loss computation.
        """
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def __call__(self, batch: list[list[int]]) -> dict[str, torch.Tensor]:
        """Collate function to process a batch of sequences.

        Args:
            batch: List of integer ID sequences.

        Returns:
            Dictionary containing:
                - 'input_ids': torch.Tensor of shape (batch_size, seq_len - 1)
                - 'labels': torch.Tensor of shape (batch_size, seq_len - 1)
                - 'attention_mask': torch.Tensor of shape (batch_size, 1, 1, seq_len - 1)
        """
        batch_size = len(batch)
        max_len = max(len(seq) for seq in batch)

        # Pad sequences to max_len
        padded_batch = torch.full(
            (batch_size, max_len),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )
        for i, seq in enumerate(batch):
            padded_batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        # Split into inputs and targets
        # input_ids: all tokens up to second to last
        input_ids = padded_batch[:, :-1]
        # labels: all tokens from second onwards
        labels = padded_batch[:, 1:].clone()

        # Build attention mask: True for real tokens, False for padding tokens
        # Unsqueezed to (batch_size, 1, 1, seq_len - 1) for broadcast compatibility in attention
        attention_mask = (input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)

        # Map pad tokens in labels to ignore_index
        labels[labels == self.pad_token_id] = self.ignore_index

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
