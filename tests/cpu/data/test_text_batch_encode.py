#!/usr/bin/env python
"""A raw-text bake encodes a batch per backend call, not a document per Python call. That path must write the rows
the per-row map writes, so the artifact is the same one, and a packed bake must not carry the ``attention_mask``
column ``coordinated_pack`` drops again: a rejected row is then written as no ids, which the row filter refuses by
content exactly as the all-zero mask made it refuse the typed rejection row."""

import pytest
from datasets import Dataset, List, Value
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

# An empty string and a missing column value are the two shapes the per-row map rejects; a blank one is kept, and
# bakes to the EOS alone, as the per-row map's does.
_TEXTS = ["alpha beta", "", "   ", " " + " ".join(["gamma"] * 20), "delta"]
_REJECTED = (1,)


def _word_tokenizer() -> PreTrainedTokenizerFast:
    """A fast tokenizer whose backend carries ``encode_batch_fast`` and needs no download."""
    backend = Tokenizer(
        models.WordLevel({"<unk>": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>")


def test_the_batch_encoder_writes_the_rows_the_per_row_map_writes():
    """Same ids, same EOS, same truncation, same typed rejection row: what makes the artifact unchanged."""
    tokenizer = _word_tokenizer()
    per_row = build_text_row_processor(tokenizer, max_length=8)
    per_batch = build_text_row_batch_processor(tokenizer, max_length=8)
    expected = [per_row({"text": text}) for text in _TEXTS]
    written = per_batch({"text": _TEXTS})
    assert written["input_ids"] == [row["input_ids"] for row in expected]
    assert written["attention_mask"] == [row["attention_mask"] for row in expected]
    # The long document keeps its EOS after the truncation, as the row map's does.
    assert written["input_ids"][3][-1] == tokenizer.eos_token_id
    assert len(written["input_ids"][3]) == 8


def test_a_packed_batch_writes_no_mask_and_a_rejected_row_as_no_ids():
    """``include_mask=False`` is the packed bake: no mask column, and a rejected row carries nothing to keep."""
    tokenizer = _word_tokenizer()
    per_row = build_text_row_processor(tokenizer, max_length=8)
    packed = build_text_row_batch_processor(tokenizer, max_length=8, include_mask=False)
    written = packed({"text": _TEXTS})
    assert list(written) == ["input_ids"], "a packed bake that writes a mask column pays for one it never reads"
    for index in _REJECTED:
        assert written["input_ids"][index] == []
        assert not is_valid_example({"input_ids": written["input_ids"][index]})
    for index in (0, 2, 3, 4):
        assert written["input_ids"][index] == per_row({"text": _TEXTS[index]})["input_ids"]
        assert is_valid_example({"input_ids": written["input_ids"][index]})


def test_a_batch_with_no_text_column_rejects_every_row_whichever_mask_it_carries():
    tokenizer = _word_tokenizer()
    batch = {"other": [1, 2, 3]}
    with_mask = build_text_row_batch_processor(tokenizer, max_length=8)(batch)
    assert with_mask["input_ids"] == [[0]] * 3 and with_mask["attention_mask"] == [[0]] * 3
    without_mask = build_text_row_batch_processor(tokenizer, max_length=8, include_mask=False)(batch)
    assert list(without_mask) == ["input_ids"]
    assert without_mask["input_ids"] == [[], [], []]


def test_a_packed_bake_writes_no_mask_column_and_a_padded_one_keeps_it():
    """The routing above the map: a packed artifact carries no mask, a padded one trains on the mask it builds."""
    dataset = Dataset.from_dict({"text": ["alpha beta", "gamma delta"]})
    tokenizer = _word_tokenizer()
    config = {"model_name_or_path": "local/wordlevel", "mode": "text", "max_length": 8, "num_proc": 1}

    packed = tokenize_dataset(dataset, tokenizer, PreprocessingConfig(pack_sequences=True, **config))
    assert "attention_mask" not in packed.column_names
    assert packed.features["input_ids"] == List(Value("int32"))

    padded = tokenize_dataset(dataset, tokenizer, PreprocessingConfig(pack_sequences=False, **config))
    assert padded.features["attention_mask"] == List(Value("int32"))
    assert padded["input_ids"] == packed["input_ids"], "whether the bake carries a mask must not move the ids"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
