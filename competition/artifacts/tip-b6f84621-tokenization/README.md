# Artifacts: the corroboration rows

The same change, at the same head `b6f84621`, measured on the three tokenization rows of further tokenizer families.
Each is `compare.py run <row> --base 2edfc96f --repeats 3`, run sequentially, one job each, in the Halo 1.3.0 image on
the same 16-CPU host, from the same clean clone. They are the tokenization category's rows, so no number from them is a
point of this submission's `result`: they show that the baked ids stay the base commit's for another tokenizer and
another unit. Every check passed on every repeat of every row (`inputs`, `batch_digests`, `cold_launches`,
`whole_launch`), and each `result.json` carries the base and head rates, the checks and the two hashes.

| Directory | Row | Base → head | Speedup |
|---|---|---|---|
| `gpt-oss-20b-tokenization-cpu16/` | `gpt-oss-20b-tokenization-cpu16` | 3,166,943.7 → 4,587,903.8 text-tokens/s | 1.449 |
| `gemma4-26b-a4b-tokenization-cpu16/` | `gemma4-26b-a4b-tokenization-cpu16` | 3,245,866.1 → 5,724,491.9 text-tokens/s | 1.764 |
| `mistral-small-4-tokenization-cpu16/` | `mistral-small-4-tokenization-cpu16` | 3,454,433.7 → 5,066,571.8 text-tokens/s | 1.467 |

Each row's directory holds `result.json` and, under `sample/`, one directory per launch with its `launch.log`,
`launch.json` and `recording.json`. The launches' own data roots and baked artifacts are left out: they are gigabytes,
and `result.json`'s hashes cover them.
