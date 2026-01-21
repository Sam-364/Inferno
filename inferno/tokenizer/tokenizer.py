"""Tokenizer wrapper for HuggingFace tokenizers.

Provides a unified interface for tokenization with support
for various tokenizer types.
"""

from typing import Optional, List, Union, Dict, Any
from dataclasses import dataclass

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TokenizerConfig:
    """Configuration for tokenizer."""

    tokenizer_name_or_path: str
    revision: Optional[str] = None
    trust_remote_code: bool = False
    tokenizer_mode: str = "auto"  # "auto", "slow", "fast"
    add_special_tokens: bool = True


class Tokenizer:
    """Wrapper around HuggingFace tokenizers.

    Provides a consistent interface for tokenization and detokenization,
    handling various tokenizer implementations.
    """

    def __init__(
        self,
        tokenizer_name_or_path: str,
        revision: Optional[str] = None,
        trust_remote_code: bool = False,
        tokenizer_mode: str = "auto",
    ):
        """Initialize the tokenizer.

        Args:
            tokenizer_name_or_path: HuggingFace tokenizer name or path.
            revision: Model revision.
            trust_remote_code: Whether to trust remote code.
            tokenizer_mode: Tokenizer mode ("auto", "slow", "fast").
        """
        from transformers import AutoTokenizer

        self.tokenizer_name = tokenizer_name_or_path

        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            use_fast=tokenizer_mode != "slow",
        )

        # Ensure padding token exists
        if self._tokenizer.pad_token is None:
            if self._tokenizer.eos_token:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            else:
                self._tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        logger.info(
            f"Loaded tokenizer: {tokenizer_name_or_path}, "
            f"vocab_size={self.vocab_size}"
        )

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return self._tokenizer.vocab_size

    @property
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        return self._tokenizer.eos_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        return self._tokenizer.bos_token_id

    @property
    def pad_token_id(self) -> Optional[int]:
        """Get PAD token ID."""
        return self._tokenizer.pad_token_id

    @property
    def eos_token(self) -> Optional[str]:
        """Get EOS token string."""
        return self._tokenizer.eos_token

    @property
    def bos_token(self) -> Optional[str]:
        """Get BOS token string."""
        return self._tokenizer.bos_token

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Text to encode.
            add_special_tokens: Whether to add special tokens.

        Returns:
            List of token IDs.
        """
        return self._tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        )

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text.

        Args:
            token_ids: Token IDs to decode.
            skip_special_tokens: Whether to skip special tokens.
            spaces_between_special_tokens: Whether to add spaces.

        Returns:
            Decoded text.
        """
        return self._tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )

    def batch_encode(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        padding: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, List[List[int]]]:
        """Batch encode texts.

        Args:
            texts: List of texts to encode.
            add_special_tokens: Whether to add special tokens.
            padding: Whether to pad sequences.
            max_length: Maximum sequence length.

        Returns:
            Dictionary with "input_ids" and optionally "attention_mask".
        """
        return self._tokenizer(
            texts,
            add_special_tokens=add_special_tokens,
            padding=padding,
            max_length=max_length,
            truncation=max_length is not None,
            return_tensors=None,
        )

    def batch_decode(
        self,
        token_ids_list: List[List[int]],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Batch decode token IDs.

        Args:
            token_ids_list: List of token ID lists.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            List of decoded texts.
        """
        return self._tokenizer.batch_decode(
            token_ids_list,
            skip_special_tokens=skip_special_tokens,
        )

    def convert_token_to_id(self, token: str) -> int:
        """Convert token string to ID."""
        return self._tokenizer.convert_tokens_to_ids(token)

    def convert_id_to_token(self, token_id: int) -> str:
        """Convert token ID to string."""
        return self._tokenizer.convert_ids_to_tokens(token_id)

    def get_special_tokens(self) -> Dict[str, Any]:
        """Get special tokens information."""
        return {
            "eos_token_id": self.eos_token_id,
            "bos_token_id": self.bos_token_id,
            "pad_token_id": self.pad_token_id,
            "eos_token": self.eos_token,
            "bos_token": self.bos_token,
        }

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        tokenize: bool = False,
    ) -> Union[str, List[int]]:
        """Apply chat template to messages.

        Args:
            messages: List of message dicts with "role" and "content".
            add_generation_prompt: Whether to add generation prompt.
            tokenize: Whether to return token IDs instead of string.

        Returns:
            Formatted string or token IDs.
        """
        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=tokenize,
            )
        else:
            # Fallback: simple concatenation
            text = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                text += f"{role}: {content}\n"

            if add_generation_prompt:
                text += "assistant: "

            if tokenize:
                return self.encode(text, add_special_tokens=True)
            return text

    def __call__(
        self,
        text: Union[str, List[str]],
        **kwargs,
    ) -> Dict[str, Any]:
        """Tokenize text (compatible with HF interface)."""
        return self._tokenizer(text, **kwargs)


def get_tokenizer(
    model_name_or_path: str,
    revision: Optional[str] = None,
    trust_remote_code: bool = False,
    tokenizer_mode: str = "auto",
) -> Tokenizer:
    """Get tokenizer for a model.

    Args:
        model_name_or_path: Model name or path.
        revision: Model revision.
        trust_remote_code: Whether to trust remote code.
        tokenizer_mode: Tokenizer mode.

    Returns:
        Tokenizer instance.
    """
    return Tokenizer(
        tokenizer_name_or_path=model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
        tokenizer_mode=tokenizer_mode,
    )
