# sota: the state-of-the-art comparison (both sides, one place)

Both sides of the comparison for **N variable circles in a unit square, maximize
Σr**:

- [`packomania/`](packomania/README.md): the Packomania `csqv` **best-known
  records** (`packomania_csqv.json`) plus dated historical snapshots under
  `packomania/history/` (`2026-08-03`, `2026-08-10`, `2026-08-14`, `2026-09-27`,
  and `2026-10-01`).
- [`sm-radical-v6-n27/`](sm-radical-v6-n27/README.md): our original N=27
  solver's sweep across N=2..100 against the **2026-08-03** snapshot (**1 win
  at N=27 · 27 ties · 70 below**, 98 usable packings; N=27 in
  [`sm-radical-v6-n27/pck/csqv27.pck`](sm-radical-v6-n27/pck/csqv27.pck)).
- [`sm-radical-v6-n54/`](sm-radical-v6-n54/README.md): our updated SLP-KKT
  solver's sweep across N=2..93 against the **2026-08-10** snapshot (**21 wins ·
  45 ties · 26 below**, 92 packings).
- [`si-v2-20260817/`](si-v2-20260817/README.md): artifact export from the
  August 17 SI-v2 batches against the **2026-08-14** snapshot (**17 wins**
  across the 37 odd sizes N=27..99 attempted, verified at zero tolerance).
- [`si-v2-20260927/`](si-v2-20260927/README.md): the 15-solver SI-v2 portfolio
  sweep over **N=1..100** against the **2026-09-27** snapshot (**19 wins · 81
  ties · 0 below**, verified in exact rational arithmetic at zero tolerance).
- **Extended SI-v2 portfolio sweeps across N=101..10000** against the
  **2026-10-05** snapshot (**462 wins above N=100**, **472 of 583 posted sizes
  beaten** across the full N=1..10000 table, each jammed to 3N contacts and
  verified in exact rational arithmetic):
  - [`si-v2-20261001-n101-200/`](si-v2-20261001-n101-200/README.md): **83 wins** out of 100 sizes in N=101..200.
  - [`si-v2-20261001-n201-300/`](si-v2-20261001-n201-300/README.md): **97 wins** out of 100 sizes in N=201..300.
  - [`si-v2-20261002-n301-500/`](si-v2-20261002-n301-500/README.md): **198 wins** out of 199 sizes in N=301..500.
  - [`si-v2-20261002-n501-10000/`](si-v2-20261002-n501-10000/README.md): **84 wins** out of 84 sparse sizes posted in N=501..10000.

## Summary of SOTA directories

| Directory | Solver / Campaign | Range covered | Reference snapshot | Result |
| :--- | :--- | :--- | :--- | :--- |
| [`sm-radical-v6-n27/`](sm-radical-v6-n27/README.md) | `solver-sm-radical-v6-n27` | N=2..100 (98 solved) | `2026-08-03` | **1 win** (N=27) · 27 ties · 70 below |
| [`sm-radical-v6-n54/`](sm-radical-v6-n54/README.md) | `solver-sm-radical-v6-n54` | N=2..93 (92 solved) | `2026-08-10` | **21 wins** · 45 ties · 26 below |
| [`si-v2-20260817/`](si-v2-20260817/README.md) | SI-v2 50-run batches | odd N=27..99 (37 sizes) | `2026-08-14` | **17 wins** exported (tol=0.0) |
| [`si-v2-20260927/`](si-v2-20260927/README.md) | `solver-si-v2-20260927` (15 solvers) | N=1..100 (100 sizes) | `2026-09-27` | **19 wins** · 81 ties · 0 below |
| [`si-v2-20261001-n101-200/`](si-v2-20261001-n101-200/README.md) | `solver-si-v2-20260927` + polishers | N=101..200 (100 sizes) | `2026-10-05` | **83 wins** · 17 ties |
| [`si-v2-20261001-n201-300/`](si-v2-20261001-n201-300/README.md) | `solver-si-v2-20260927` + polishers | N=201..300 (100 sizes) | `2026-10-05` | **97 wins** · 3 ties |
| [`si-v2-20261002-n301-500/`](si-v2-20261002-n301-500/README.md) | `solver-si-v2-20260927` + polishers | N=301..500 (199 sizes) | `2026-10-05` | **198 wins** · 1 tie |
| [`si-v2-20261002-n501-10000/`](si-v2-20261002-n501-10000/README.md) | `solver-si-v2-20260927` + polishers | N=501..10000 (84 sizes) | `2026-10-05` | **84 wins** · 0 ties |
