# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library for resolving LLM output.

In the context of this module, a "resolver" is a component designed to parse and
transform the textual output of an LLM into structured data.
"""

from __future__ import annotations

import abc
import collections
from collections.abc import Iterator, Mapping, Sequence
import difflib
import functools
import itertools
import math
import operator
import typing
from typing import Final
import warnings

from absl import logging

from langextract.core import data
from langextract.core import exceptions
from langextract.core import format_handler as fh
from langextract.core import schema
from langextract.core import tokenizer as tokenizer_lib


class LcsSpan(typing.NamedTuple):
  """Result of _best_lcs_span: matched token count and source span."""

  matches: int
  start: int
  end: int

  @property
  def span_len(self) -> int:
    pass


_FUZZY_ALIGNMENT_MIN_THRESHOLD = 0.75
_FUZZY_ALIGNMENT_MIN_DENSITY = 1 / 3
_FUZZY_ALGORITHM_LCS = "lcs"
_FUZZY_ALGORITHM_LEGACY = "legacy"
_DEFAULT_FUZZY_ALGORITHM = _FUZZY_ALGORITHM_LCS
_VALID_FUZZY_ALGORITHMS: Final[frozenset[str]] = frozenset({
    _FUZZY_ALGORITHM_LCS,
    _FUZZY_ALGORITHM_LEGACY,
})

# Default suffix for extraction index keys (e.g., "entity_index")
DEFAULT_INDEX_SUFFIX = "_index"  # Suffix for index fields in extraction sorting

ALIGNMENT_PARAM_KEYS: Final[frozenset[str]] = frozenset({
    "enable_fuzzy_alignment",
    "fuzzy_alignment_threshold",
    "fuzzy_alignment_algorithm",
    "fuzzy_alignment_min_density",
    "accept_match_lesser",
    "suppress_parse_errors",
})


class AbstractResolver(abc.ABC):
  """Resolves LLM text outputs into structured data."""

  # TODO: Review value and requirements for abstract class.
  def __init__(
      self,
      fence_output: bool = True,
      constraint: schema.Constraint = schema.Constraint(),
      format_type: data.FormatType = data.FormatType.JSON,
  ):
    """Initializes the BaseResolver.

    Delimiters are used for parsing text blocks, and are used primarily for
    models that do not have constrained-decoding support.

    Args:
      fence_output: Whether to expect/generate fenced output (```json or
        ```yaml). When True, the model is prompted to generate fenced output and
        the resolver expects it. When False, raw JSON/YAML is expected. If your
        model utilizes schema constraints, this can generally be set to False
        unless the constraint also accounts for code fence delimiters.
      constraint: Applies constraint when decoding the output. Defaults to no
        constraint.
      format_type: The format type for the output (JSON or YAML).
    """
    self._fence_output = fence_output
    self._constraint = constraint
    self._format_type = format_type

  @property
  def fence_output(self) -> bool:
    """Returns whether fenced output is expected."""
    pass

  @fence_output.setter
  def fence_output(self, fence_output: bool) -> None:
    """Sets whether fenced output is expected.

    Args:
      fence_output: Whether to expect fenced output.
    """
    pass

  @property
  def format_type(self) -> data.FormatType:
    """Returns the format type."""
    pass

  @format_type.setter
  def format_type(self, new_format_type: data.FormatType) -> None:
    """Sets a new format type."""
    pass

  @abc.abstractmethod
  def resolve(
      self,
      input_text: str,
      **kwargs,
  ) -> Sequence[data.Extraction]:
    """Run resolve function on input text.

    Args:
        input_text: The input text to be processed.
        **kwargs: Additional arguments for subclass implementations.

    Returns:
        Annotated text in the form of Extractions.
    """

  @abc.abstractmethod
  def align(
      self,
      extractions: Sequence[data.Extraction],
      source_text: str,
      token_offset: int,
      char_offset: int | None = None,
      enable_fuzzy_alignment: bool = True,
      fuzzy_alignment_threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
      accept_match_lesser: bool = True,
      *,
      fuzzy_alignment_algorithm: str = _DEFAULT_FUZZY_ALGORITHM,
      fuzzy_alignment_min_density: float = _FUZZY_ALIGNMENT_MIN_DENSITY,
      **kwargs,
  ) -> Iterator[data.Extraction]:
    """Aligns extractions with source text, setting token/char intervals and alignment status.

    Uses exact matching first (difflib), then fuzzy alignment fallback if
    enabled.

    Alignment Status Results:
    - MATCH_EXACT: Perfect token-level match
    - MATCH_LESSER: Partial exact match (extraction longer than matched text)
    - MATCH_FUZZY: Best overlap window meets threshold (>=
    fuzzy_alignment_threshold)
    - None: No alignment found

    Args:
      extractions: Annotated extractions to align with the source text.
      source_text: The text in which to align the extractions.
      token_offset: The token_offset corresponding to the starting token index
        of the chunk.
      char_offset: The char_offset corresponding to the starting character index
        of the chunk.
      enable_fuzzy_alignment: Whether to use fuzzy alignment when exact matching
        fails.
      fuzzy_alignment_threshold: Minimum fraction of extraction tokens that
        must be matched (0-1). Default 0.75.
      accept_match_lesser: Whether to accept partial exact matches (MATCH_LESSER
        status).
      fuzzy_alignment_algorithm: "lcs" (default) or "legacy" (deprecated,
        will be removed in a future release). Keyword-only.
      fuzzy_alignment_min_density: Minimum ratio of matched tokens to source
        span length (LCS only). Keyword-only.
      **kwargs: Additional keyword arguments for provider-specific alignment.

    Yields:
      Aligned extractions with updated token intervals and alignment status.
    """


class ResolverParsingError(exceptions.LangExtractError):
  """Error raised when content cannot be parsed as the given format."""


class Resolver(AbstractResolver):
  """Resolver for YAML/JSON-based information extraction.

  By default, extractions are returned in the order they appear in the model
  output. To enable index-based sorting, set extraction_index_suffix to a
  value like "_index" (the DEFAULT_INDEX_SUFFIX constant). This will sort
  extractions by fields ending with that suffix (e.g., "entity_index").

  Uses FormatHandler for parsing model output into extractions.
  """

  def __init__(
      self,
      format_handler: fh.FormatHandler | None = None,
      extraction_index_suffix: str | None = None,
      **kwargs,  # Collect legacy parameters
  ):
    """Constructor.

    Args:
      format_handler: The format handler that knows how to parse output.
      extraction_index_suffix: Suffix identifying index keys that determine the
        ordering of extractions.
      **kwargs: Legacy parameters (fence_output, format_type, etc.) for backward
        compatibility. These will be used to create a FormatHandler if one is not
        provided. Support for these parameters will be removed in v2.0.0.
    """
    constraint = kwargs.pop("constraint", None)
    extraction_attributes_suffix = kwargs.pop(
        "extraction_attributes_suffix", None
    )

    if format_handler is None:
      if kwargs or extraction_attributes_suffix is not None:
        handler_kwargs = dict(kwargs)
        if extraction_attributes_suffix is not None:
          handler_kwargs["attribute_suffix"] = extraction_attributes_suffix
        format_handler = fh.FormatHandler.from_kwargs(**handler_kwargs)
        for param in [
            "fence_output",
            "format_type",
            "strict_fences",
            "require_extractions_key",
            "attribute_suffix",
        ]:
          kwargs.pop(param, None)
      else:
        format_handler = fh.FormatHandler()

    if kwargs:
      raise TypeError(
          f"got an unexpected keyword argument '{list(kwargs.keys())[0]}'"
      )

    constraint = constraint or schema.Constraint()
    super().__init__(
        fence_output=format_handler.use_fences,
        format_type=format_handler.format_type,
        constraint=constraint,
    )
    self.format_handler = format_handler
    self.extraction_index_suffix = extraction_index_suffix
    self._constraint = constraint

  def resolve(
      self,
      input_text: str,
      suppress_parse_errors: bool = False,
      **kwargs,
  ) -> Sequence[data.Extraction]:
    """Runs resolve function on text with YAML/JSON extraction data.

    Args:
        input_text: The input text to be processed.
        suppress_parse_errors: When True, logs a warning and returns []
          on parse failures (FormatError) or schema/type errors (ValueError)
          instead of raising.
        **kwargs: Additional keyword arguments.

    Returns:
        Annotated text in the form of a sequence of data.Extraction objects.

    Raises:
        ResolverParsingError: If the content within the string cannot be parsed
        due to formatting errors, or if the parsed content is not as expected.
    """
    pass

  def align(
      self,
      extractions: Sequence[data.Extraction],
      source_text: str,
      token_offset: int,
      char_offset: int | None = None,
      enable_fuzzy_alignment: bool = True,
      fuzzy_alignment_threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
      accept_match_lesser: bool = True,
      tokenizer_inst: tokenizer_lib.Tokenizer | None = None,
      *,
      fuzzy_alignment_algorithm: str = _DEFAULT_FUZZY_ALGORITHM,
      fuzzy_alignment_min_density: float = _FUZZY_ALIGNMENT_MIN_DENSITY,
      **kwargs,
  ) -> Iterator[data.Extraction]:
    """Aligns annotated extractions with source text.

    Args:
      extractions: Annotated extractions.
      source_text: The text chunk in which to align the extractions.
      token_offset: The starting token index of the chunk.
      char_offset: The starting character index of the chunk.
      enable_fuzzy_alignment: Whether to enable fuzzy alignment fallback.
      fuzzy_alignment_threshold: Minimum fraction of extraction tokens that
        must be matched (0-1). Default 0.75.
      accept_match_lesser: Whether to accept partial exact matches.
      tokenizer_inst: Optional tokenizer instance.
      fuzzy_alignment_algorithm: "lcs" (default) or "legacy" (deprecated,
        will be removed in a future release). Keyword-only.
      fuzzy_alignment_min_density: Minimum ratio of matched tokens to source
        span length (LCS only). Keyword-only.
      **kwargs: Additional parameters.

    Yields:
        Iterator on aligned extractions.
    """
    pass

  def string_to_extraction_data(
      self,
      input_string: str,
  ) -> Sequence[Mapping[str, fh.ExtractionValueType]]:
    """Parses a YAML or JSON-formatted string into extraction data.

    This method is kept for backward compatibility with tests.
    It delegates to the FormatHandler for actual parsing.

    Args:
        input_string: A string containing YAML or JSON content.

    Returns:
        Sequence[Mapping[str, fh.ExtractionValueType]]: A sequence of parsed objects.

    Raises:
        ResolverParsingError: If the content within the string cannot be parsed.
        ValueError: If the input is invalid or does not contain expected format.
    """
    pass

  def extract_ordered_extractions(
      self,
      extraction_data: Sequence[Mapping[str, fh.ExtractionValueType]],
  ) -> Sequence[data.Extraction]:
    """Extracts and orders extraction data based on their associated indexes.

    This function processes a list of dictionaries, each containing pairs of
    extraction class keys and their corresponding values, along with optionally
    associated index keys (identified by the index_suffix). It sorts these pairs
    by their indices in ascending order and excludes pairs without an index key,
    returning a list of lists of tuples (extraction_class: str, extraction_text:
    str).

    Args:
        extraction_data: A list of dictionaries. Each dictionary contains pairs
          of extraction class keys and their values, along with optional index
          keys.

    Returns:
        Extractions sorted by the index attribute or by order of appearance. If
        two
        extractions have the same index, their group order dictates the sorting
        order.
    Raises:
        ValueError: If an index is not an integer, attributes are not a dict
        or None, or extraction text is not a string, integer, or float.
    """
    pass


class WordAligner:
  """Aligns words between two sequences of tokens using Python's difflib."""

  def __init__(self):
    """Initialize the WordAligner with difflib SequenceMatcher."""
    self.matcher = difflib.SequenceMatcher(autojunk=False)
    self.source_tokens: Sequence[str] | None = None
    self.extraction_tokens: Sequence[str] | None = None

  def _set_seqs(
      self,
      source_tokens: Sequence[str] | Iterator[str],
      extraction_tokens: Sequence[str] | Iterator[str],
  ):
    """Sets the source and extraction tokens for alignment.

    Args:
      source_tokens: A nonempty sequence or iterator of word-level tokens from
        source text.
      extraction_tokens: A nonempty sequence or iterator of extraction tokens in
        order for matching to the source.
    """
    pass

  def _get_matching_blocks(self) -> Sequence[tuple[int, int, int]]:
    """Utilizes difflib SequenceMatcher and returns matching blocks of tokens.

    Returns:
      Sequence of matching blocks between source_tokens (S) and
      extraction_tokens
      (E). Each block (i, j, n) conforms to: S[i:i+n] == E[j:j+n], guaranteed to
      be monotonically increasing in j. Final entry is a dummy with value
      (len(S), len(E), 0).
    """
    pass

  def _fuzzy_align_extraction(
      self,
      extraction: data.Extraction,
      source_tokens: list[str],
      tokenized_text: tokenizer_lib.TokenizedText,
      token_offset: int,
      char_offset: int,
      fuzzy_alignment_threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
      tokenizer_impl: tokenizer_lib.Tokenizer | None = None,
  ) -> data.Extraction | None:
    """Fuzzy-align an extraction using difflib.SequenceMatcher on tokens.

    The algorithm scans every candidate window in `source_tokens` and selects
    the window with the highest SequenceMatcher `ratio`. It uses an efficient
    token-count intersection as a fast pre-check to discard windows that cannot
    meet the alignment threshold. A match is accepted when the ratio is ≥
    `fuzzy_alignment_threshold`. This only runs on unmatched extractions, which
    is usually a small subset of the total extractions.

    Args:
      extraction: The extraction to align.
      source_tokens: The tokens from the source text.
      tokenized_text: The tokenized source text.
      token_offset: The token offset of the current chunk.
      char_offset: The character offset of the current chunk.
      fuzzy_alignment_threshold: The minimum ratio for a fuzzy match.
      tokenizer_impl: Optional tokenizer instance.

    Returns:
      The aligned data.Extraction if successful, None otherwise.
    """
    pass

  def _lcs_fuzzy_align_extraction(
      self,
      extraction: data.Extraction,
      source_tokens_norm: list[str],
      tokenized_text: tokenizer_lib.TokenizedText,
      token_offset: int,
      char_offset: int,
      fuzzy_alignment_threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
      fuzzy_alignment_min_density: float = _FUZZY_ALIGNMENT_MIN_DENSITY,
      tokenizer_impl: tokenizer_lib.Tokenizer | None = None,
  ) -> data.Extraction | None:
    """Fuzzy-align an extraction using LCS DP with coverage/density gates.

    Args:
      extraction: The extraction to align.
      source_tokens_norm: Pre-normalized source tokens.
      tokenized_text: The tokenized source text.
      token_offset: Token offset of the current chunk.
      char_offset: Character offset of the current chunk.
      fuzzy_alignment_threshold: Minimum coverage fraction for acceptance.
      fuzzy_alignment_min_density: Minimum matched-to-span density.
      tokenizer_impl: Optional tokenizer instance.

    Returns:
      The aligned extraction on success, None otherwise.
    """
    pass

  def align_extractions(
      self,
      extraction_groups: Sequence[Sequence[data.Extraction]],
      source_text: str,
      token_offset: int = 0,
      char_offset: int = 0,
      delim: str = "\u241F",  # Unicode Symbol for unit separator
      enable_fuzzy_alignment: bool = True,
      fuzzy_alignment_threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
      accept_match_lesser: bool = True,
      tokenizer_impl: tokenizer_lib.Tokenizer | None = None,
      *,
      fuzzy_alignment_algorithm: str = _DEFAULT_FUZZY_ALGORITHM,
      fuzzy_alignment_min_density: float = _FUZZY_ALIGNMENT_MIN_DENSITY,
  ) -> Sequence[Sequence[data.Extraction]]:
    """Aligns extractions with their positions in the source text.

    This method takes a sequence of extractions and the source text, aligning
    each extraction with its corresponding position in the source text. It
    returns a sequence of extractions along with token intervals indicating the
    start and
    end positions of each extraction in the source text. If an extraction cannot
    be
    aligned, its token interval is set to None.

    Args:
      extraction_groups: A sequence of sequences, where each inner sequence
        contains an Extraction object.
      source_text: The source text against which extractions are to be aligned.
      token_offset: The offset to add to the start and end indices of the token
        intervals.
      char_offset: The offset to add to the start and end positions of the
        character intervals.
      delim: Token used to separate multi-token extractions.
      enable_fuzzy_alignment: Whether to use fuzzy alignment when exact matching
        fails.
      fuzzy_alignment_threshold: Minimum fraction of extraction tokens that
        must be matched (0-1). Default 0.75.
      accept_match_lesser: Whether to accept partial exact matches (MATCH_LESSER
        status).
      tokenizer_impl: Optional tokenizer instance.
      fuzzy_alignment_algorithm: "lcs" (default) or "legacy" (deprecated,
        will be removed in a future release). Keyword-only.
      fuzzy_alignment_min_density: Minimum ratio of matched tokens to source
        span length (LCS only). Keyword-only.

    Returns:
      A sequence of extractions aligned with the source text, including token
      intervals.
    """
    pass


def _tokenize_with_lowercase(
    text: str,
    tokenizer_inst: tokenizer_lib.Tokenizer | None = None,
) -> Iterator[str]:
  """Extract and lowercase tokens from the input text into words.

  This function utilizes the tokenizer module to tokenize text and yields
  lowercased words.

  Args:
    text (str): The text to be tokenized.
    tokenizer_inst: Optional tokenizer instance.

  Yields:
    Iterator[str]: An iterator over tokenized words.
  """
  pass


@functools.lru_cache(maxsize=10000)
def _normalize_token(token: str) -> str:
  """Lowercases and applies light pluralisation stemming."""
  pass


_NO_MATCH = LcsSpan(matches=0, start=-1, end=-1)


def _best_lcs_spans(
    source: Sequence[str],
    extraction: Sequence[str],
) -> dict[int, LcsSpan]:
  """Finds the tightest source span for each achievable match count.

  Runs an O(n * m^2) time / O(m^2) memory DP with rolling rows on the
  i dimension. For each (i, j, k), tracks the latest source index s
  such that source[s..i) contains at least k tokens of extraction[0..j)
  as a subsequence. Preferring later starts produces minimum-span
  results; among spans of equal length, the earliest start wins.
  Tracking per match count lets the caller try a denser k-1 match if
  the maximum-match span fails a density gate.

  Args:
    source: Normalized source tokens.
    extraction: Normalized extraction tokens.

  Returns:
    Dict mapping each achievable match count k (1..m) to its tightest
    LcsSpan. Empty dict if no matches found.
  """
  pass


def _best_lcs_span(
    source: Sequence[str],
    extraction: Sequence[str],
) -> LcsSpan:
  """Returns the max-match LCS span. Wrapper over _best_lcs_spans."""
  pass


def _accept_lcs_match(
    span: LcsSpan,
    extraction_len: int,
    threshold: float = _FUZZY_ALIGNMENT_MIN_THRESHOLD,
    min_density: float = _FUZZY_ALIGNMENT_MIN_DENSITY,
) -> bool:
  """Applies coverage and density gates to an LCS result.

  Coverage gate (threshold): did we find enough of the extraction?
  Requires matches >= ceil(extraction_len * threshold).

  Density gate (min_density): is the match tight enough? Requires
  matches / span_len >= min_density, rejecting scattered matches
  where matched tokens are spread across too much noise.

  Args:
    span: LcsSpan result from _best_lcs_span.
    extraction_len: Number of tokens in the extraction.
    threshold: Minimum fraction of the extraction that must match.
    min_density: Minimum ratio of matched tokens to span length.
  """
  pass
