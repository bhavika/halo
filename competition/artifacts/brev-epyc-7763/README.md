# Artifacts: the dedicated-node measurement

`compare.py run muse-glimmer-30b-data-processing-cpu16 --base 2edfc96f --repeats 3`, run on 2026-12-09 (UTC) in the
Halo 1.3.0 image on Docker, from a clean clone of branch `opt-data-pipeline` at `b6f84621`, on a rented node the run had
to itself: 28 physical AMD EPYC 7763 cores with no simultaneous threading, 16 pinned by the kit to CPUs 0-15, and one
L40 GPU that the run did not use. `head.modified` and `kit_modified` are both false, and every check passed on every
repeat. The manifest's `result` block is the one `compare.py report` printed from this `result.json`.

| Path | What it is |
|---|---|
| `report.txt` | the kit's report: the point table and the `result:` block the manifest carries |
| `result.json` | every launch's rate, the checks, the verdict, and the kit, data and interpreter hashes |
| `run.log` | the job's log, from the container's start to the written result |
| `sample/warm-up-{base,head}/` | one discarded warm-up launch per side |
| `sample/{base,head}-{1,2,3}/` | the three interleaved measured launches per side, each with its `launch.log` and `recording.json` |

The second measurement of the same two commits, on the participant's own host, is under
`competition/artifacts/tip-b6f84621`.
