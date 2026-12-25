"""Turn text into tokens and tokens back into text."""

from transformers import AutoTokenizer

from warmkv.model.loader import find_checkpoint

# What a tokenizer prints when a character is only half finished.
INCOMPLETE_CHARACTER = "\ufffd"


class Tokenizer:
    def __init__(self, name_or_path: str):
        self._hf = AutoTokenizer.from_pretrained(find_checkpoint(name_or_path))

    def encode(self, text: str) -> list[int]:
        return self._hf.encode(text)

    def encode_chat(self, messages: list[dict]) -> list[int]:
        """Apply the model's chat template and leave room for the assistant's reply."""
        text = self._hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # The template already adds the start token.
        return self._hf.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self._hf.decode(tokens, skip_special_tokens=True)


class StreamingDecoder:
    """Decode one token at a time without printing broken characters.

    One emoji can span several tokens. We hold text back until the character is complete.
    """

    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer
        self._tokens: list[int] = []
        self._context_start = 0
        self._num_printed_tokens = 0

    def add(self, token: int) -> str:
        """Return the new text this token makes visible. It may be empty."""
        self._tokens.append(token)
        # Decode a short window that starts with already printed tokens. The tokenizer
        # needs them to decide if the next word starts with a space.
        printed = self._tokenizer.decode(
            self._tokens[self._context_start : self._num_printed_tokens]
        )
        full = self._tokenizer.decode(self._tokens[self._context_start :])
        if full.endswith(INCOMPLETE_CHARACTER) or len(full) <= len(printed):
            return ""
        self._context_start = self._num_printed_tokens
        self._num_printed_tokens = len(self._tokens)
        return full[len(printed) :]
