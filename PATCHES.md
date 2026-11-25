# Modifications to Palace v0.18.1 on this branch

This branch, `patched/v0.18.1`, is upstream [awslabs/palace](https://github.com/awslabs/palace) **v0.18.1**
(`0dc74cdf8c36c58b69b21c4a06e816048ec0b83f`) with the modifications below, one commit each, in order.
Every other file is upstream's, unchanged, including `LICENSE` and `NOTICE`. The modifications are
distributed under the same Apache License 2.0. As its section 4(b) requires, each modified file is
listed here and in its commit.

| # | Commit subject | Files | Upstream status (2026-11-25) |
|---|---|---|---|
| 1 | Lumped ports: carry the Floquet phase across the port face | `palace/models/lumpedportoperator.{hpp,cpp}`, `palace/models/spaceoperator.{hpp,cpp}`, `palace/models/postoperator.cpp` | not in upstream |
| 2 | Lumped ports: per-port complex ExcitationWeight | `palace/models/lumpedportoperator.{hpp,cpp}`, `palace/models/spaceoperator.cpp`, `palace/utils/configfile.{hpp,cpp}`, `scripts/schema/config-schema.json` | equivalent in v0.20.0 (PR 1169), with a different syntax |
| 3 | Adaptive sweep: derive the Floquet B correction of the PROM basis from the samples | `palace/drivers/drivensolver.cpp`, `palace/models/romoperator.hpp` | not in upstream |
| 4 | Driven sweeps: skip the error estimate when AMR is off | `palace/drivers/drivensolver.cpp` | open upstream PR 1128 |
| 5 | Floquet ports: accept an evanescent (0,0) order on an undriven port | `palace/models/floquetportoperator.{hpp,cpp}`, `palace/models/romoperator.cpp` | fixed on upstream `main` after v0.20.0 (PR 1289) |
| 6 | Adaptive PROM: project a complex K without assuming symmetry | `palace/models/romoperator.cpp` | fixed in v0.20.0 |
| 7 | Uniform sweep: reuse operators and preconditioner across excitations at one frequency | `palace/drivers/drivensolver.cpp` | not in upstream |
| 8 | Absorbing BC: fix the sign of the second-order term | `palace/models/farfieldboundaryoperator.cpp`, `palace/models/spaceoperator.{hpp,cpp}` | back-port of upstream PR 1070 (v0.19.0) |

Each modification has an effect only when its input is present:
- 1 and 3: a `FloquetWaveVector`;
- 2: an `ExcitationWeight`;
- 4: `Refinement.MaxIts = 0`;
- 5: an evanescent Floquet (0,0) order;
- 6: a fixed-k adaptive sweep;
- 7: several excitations at one frequency;
- 8: `"Order": 2` absorbing boundaries.

Without those inputs, results are upstream's. Modifications 4 and 7 change run time and memory, not results.

## Branches

- `main` and upstream's tags: upstream, as forked.
- `patched/v0.18.1`: this branch.
