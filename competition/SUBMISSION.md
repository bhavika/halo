# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): muse-glimmer-30b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @bhavika
- Branch of the public fork that holds the final code: opt-data-pipeline

## What changed and why

The raw-text bake tokenized one document per Python call: `tokenize_dataset` mapped
`build_text_row_processor` over the corpus, so every row re-entered the tokenizer's Python wrapper for a single
string. `halo/data/pipeline/text_rows.py` adds `build_text_row_batch_processor`, which encodes a whole batch of the
batch map's texts in one `backend_tokenizer.encode_batch_fast` call over the backend's own buffers, and
`halo/data/preprocessed/tokenization.py` routes `mode: text` through it with `batched=True` and explicit `int32`
features, so the artifact keeps the Arrow types a batch map would otherwise widen to `int64`. The rejection pass after
that map no longer rewrites the corpus when `_drops_no_row` proves every row passes: it reads the two Arrow columns
`is_valid_example` tests, and a null, an empty mask, empty ids or a missing column sends the split through the
unchanged filter. A bake that packs also stops building `attention_mask`, which `coordinated_pack` drops again, and
writes a rejected row as no ids, which the filter refuses by content. The rows, the EOS each document gets, the
truncation and the types are the batch's own, so the artifact is unchanged: on the whole 100,000-row sample the
`input_ids`/`seq_lengths` digests match the base commit byte for byte.

## Result

`muse-glimmer-30b-data-processing-cpu16`, 3 interleaved repeats per side, base commit
`2edfc96f20515d17341b90bbee25ac3186076df2`, in the Halo 1.3.0 image on a dedicated node (28 physical AMD EPYC 7763
cores, 16 pinned, no simultaneous threading): **2,243.2 → 3,519.8 rows/s, 1.5691× (+56.91%)**, every check passing on
every repeat (inputs, batch_digests, cold_launches, whole_launch).

- whole sample: 2,243.2 → 3,519.8 rows/s

The same two commits measured again on the participant's desktop (8 physical cores, two threads each) gave 2,597.5 →
3,942.1 rows/s, 1.5176×, so the gain holds across two hosts while each host's absolute rates are its own. The row is
CPU-only, so `run.hardware` in the manifest is empty: there is no GPU type to name.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

One node with 16 CPUs pinned; no GPU. Measured in the Halo 1.3.0 image, the release `base_commit` is on. The command
takes a few minutes: one cold launch per side over the whole pinned FineWeb-Edu sample. Run on both sides, it prints the
same `batch_digests_sha256` twice.

## What it builds on

Nothing. The change is written here, on the base commit, with no other published work reused.

## Limits

Only the raw-text (`mode: text`) bake changes; the chat and VLM bakes are untouched. The rejection-pass skip pays only
on a split that drops nothing, which is this row's case; a split holding rejected rows pays the column pass and then
the filter it still needs. A tokenizer with no batched backend keeps the per-row map, and a fast backend missing
`encode_batch_fast` fails loud rather than silently taking another path. The measurement is CPU-only on one host, with
no GPU and no multi-node run, and the gain is bounded by the encode itself, which now runs inside the batch map's
forked workers.

## Acknowledgment

- Rules read and accepted by: @bhavika, 2026-12-01
