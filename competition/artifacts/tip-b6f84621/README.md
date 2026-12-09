# Artifacts: the tip measurement

`compare.py run muse-glimmer-30b-data-processing-cpu16 --base 2edfc96f --repeats 3`, run on 2026-12-09 (UTC) from a
clean clone of branch `opt-data-pipeline` at `b6f84621`, in the Halo 1.3.0 image, on one host with 16 pinned CPUs and
no GPU visible. The manifest's `result` block is the one `compare.py report` printed from `result.json` in this
directory.

| Path | What it is |
|---|---|
| `result.json` | the kit's result: every launch's rate, the checks, the verdict, the kit and data hashes |
| `sample/warm-up-{base,head}/` | one discarded warm-up launch per side |
| `sample/{base,head}-{1,2,3}/` | the three interleaved measured launches per side |
| `sample/*/launch.log` | the launch's full log, from the tokenizer load to the printed rate |
| `sample/*/launch.json`, `recording.json` | the launch's command line, pinned CPUs, timings and CPU time |
| `sample/*/config.yaml` | the config the launch baked |

Each launch's own data root, its copy of the sample and its baked artifact stay out of this directory: they are
gigabytes, and the two hashes in `result.json` cover them (`data_sha256`, and each launch's `content_sha256`).
`interpreter.json`, the kit's snapshot of the interpreter, is left out for its size.
