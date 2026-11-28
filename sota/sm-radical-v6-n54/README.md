# sota/sm-radical-v6-n54: 21 record improvements vs the 2026-08-10 Packomania snapshot

Results from our updated SLP-KKT circle-packing solver
([`../../solver-sm-radical-v6-n54/`](../../solver-sm-radical-v6-n54/README.md))
for **N variable circles in a unit square, maximize Σr**, measured against the
**2026-08-10** Packomania `csqv` snapshot in
[`../packomania/history/packomania_csqv_2026-08-10.json`](../packomania/history/packomania_csqv_2026-08-10.json).

All 92 committed packings (covering N=2..93) are stored at 16-decimal precision
in [`pck/`](pck/) with their full float64 configurations and seed/budget
metadata in [`json/`](json/), raw sweep summary in [`results.csv`](results.csv),
and full per-N comparison in [`comparison.md`](comparison.md).

## Headline (N=2..93 solved; N=94..100 unreached within 250 s budget)

| outcome | count | N |
| :--- | ---: | :--- |
| **beat the 2026-08-10 record (WIN)** | **21** | **50, 51, 52, 53, 54, 55, 62, 63, 66, 67, 68, 69, 71, 72, 77, 80, 82, 83, 84, 85, 87** |
| tie (≤1e-6) | 45 | 2–37, 40–46, 48, 49 |
| below | 26 | 38, 39, 47, 56–61, 64, 65, 70, 73–76, 78, 79, 81, 86, 88–93 |
| no feasible packing at 250 s | 7 | 94–100 (see root README Known issues) |

Margins on the 21 wins range from **+2.31e-5** (N=55) to **+2.58e-3** (N=51).

## Verify from coordinates

Every `.pck` file is independently verifiable from its `(x, y, r)` coordinates
using the pure-stdlib verifier at the repository root:

```bash
# Verify a single winning packing against the 2026-08-10 snapshot:
python3 ../../verify_and_compare.py verify pck/csqv54.pck \
  --records ../packomania/history/packomania_csqv_2026-08-10.json

# Re-verify all 92 packings and regenerate the comparison table:
python3 ../../verify_and_compare.py compare --pck-dir . \
  --records ../packomania/history/packomania_csqv_2026-08-10.json \
  --out comparison.md
```

## Provenance of the 21 wins

The committed packings combine three search passes of
`solver-sm-radical-v6-n54/run_sweep.py` (each win's exact budget and winning
seed are recorded in `json/out<N>.json`):

1. **Base sweep (`N=2..100`, 250 s per seed, seeds 1..10):** produced 13 wins
   (`N = 50, 51, 52, 53, 55, 63, 68, 69, 71, 77, 80, 83, 87`), plus `N = 54`
   folded in from the originating 240 s iteration-10 run (`seed 0`).
2. **Targeted near-miss pass (400 s per seed, seeds 1..10):** produced 4 wins
   (`N = 72, 82, 84, 85`).
3. **Phase-2 near-miss pass (1500 s per seed, seeds 1..4):** produced 3 wins
   (`N = 62, 66, 67`).

See the root [`README.md`](../../README.md#reproduce-the-21-live-record-beats-n54-solver-the-headline)
for the exact commands to reproduce each pass.

## Files

```text
pck/csqv<N>.pck   92 packings (N=2..93) in Packomania 16-decimal submission format (origin-centred [-0.5, 0.5]^2)
json/out<N>.json  92 full-precision float64 configurations ([0, 1]^2 corner convention) with seed and budget metadata
comparison.md     full per-N verification and comparison table against the 2026-08-10 snapshot
results.csv       raw per-N summary table (N=2..100)
README.md         this file
```
