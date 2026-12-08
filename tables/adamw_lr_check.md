# AdamW learning-rate check, dense

Fresh seeds, 1x budget. Gain = control minus this lr (positive: lower loss than the control). Seed rule: 3-seed sign+2*std seed rule: a heuristic, not a test.

| lr | x selected | loss by seed | mean | std | gain by seed | mean gain | seed rule |
|---|---|---|---|---|---|---|---|
| 0.001 | 1 | 4.0617, 4.0394, 4.0086 | 4.0366 | 0.0266 | control |  |  |
| 0.002 | 2 | 3.9573, 3.9565, 3.9579 | 3.9572 | 0.0007 | +0.1044, +0.0829, +0.0508 | +0.0793 | real |
| 0.004 | 4 | 3.9525, 3.9545, 3.9377 | 3.9483 | 0.0092 | +0.1091, +0.0849, +0.0709 | +0.0883 | real |

Control minus the headline fresh-seed run, by seed: seed 1: +0.0000, seed 2: +0.0000, seed 3: -0.0000
Devices: check runs ['mps']; headline fresh-seed runs ['mps'].

## Loss gaps and the dense-vs-MoE test against each AdamW baseline

Gap = variant minus AdamW on dense (negative: variant lower), seed rule as above. Dense-vs-MoE = per seed, gap on MoE minus gap on dense; detected iff |mean| > 2 std. Variant runs are the headline ones; a check baseline mixes them with AdamW runs from the check's machine (see the control row above).

| baseline | optimizer | gap | gap separated | MoE minus dense: mean | std | detected |
|---|---|---|---|---|---|---|
| selected | muon | -0.0872 | yes | -0.0379 | 0.0335 | no |
| selected | moonlight | -0.1628 | yes | +0.0298 | 0.0438 | no |
| selected | manifold | +0.0307 | no | +0.0641 | 0.0589 | no |
| selected | muonall | -0.1405 | yes | +0.0629 | 0.0437 | no |
| selected | lionmuon | -0.0954 | yes | -0.0124 | 0.0436 | no |
| lr=0.001 | muon | -0.0872 | yes | -0.0379 | 0.0336 | no |
| lr=0.001 | moonlight | -0.1628 | yes | +0.0298 | 0.0438 | no |
| lr=0.001 | manifold | +0.0307 | no | +0.0641 | 0.0589 | no |
| lr=0.001 | muonall | -0.1405 | yes | +0.0629 | 0.0437 | no |
| lr=0.001 | lionmuon | -0.0953 | yes | -0.0124 | 0.0436 | no |
| lr=0.002 | muon | -0.0079 | no | -0.1172 | 0.0066 | yes |
| lr=0.002 | moonlight | -0.0835 | yes | -0.0495 | 0.0169 | yes |
| lr=0.002 | manifold | +0.1100 | yes | -0.0152 | 0.0350 | no |
| lr=0.002 | muonall | -0.0612 | yes | -0.0164 | 0.0168 | no |
| lr=0.002 | lionmuon | -0.0160 | yes | -0.0918 | 0.0176 | yes |
| lr=0.004 | muon | +0.0011 | no | -0.1262 | 0.0156 | yes |
| lr=0.004 | moonlight | -0.0745 | yes | -0.0585 | 0.0262 | yes |
| lr=0.004 | manifold | +0.1190 | yes | -0.0242 | 0.0447 | no |
| lr=0.004 | muonall | -0.0522 | yes | -0.0254 | 0.0253 | no |
| lr=0.004 | lionmuon | -0.0070 | no | -0.1008 | 0.0273 | yes |

## Speedups against each AdamW baseline

Range over the 3 curve seeds x 3 optimizer seeds; * = some cell extrapolated beyond the largest AdamW budget.

| baseline | optimizer | token speedup | FLOP speedup |
|---|---|---|---|
| selected | adamw | 0.95-1.16 | 0.95-1.16 |
| selected | muon | 1.26-1.41 | 1.22-1.36 |
| selected | moonlight | 1.63-1.80 | 1.58-1.74 |
| selected | manifold | 0.90-1.01 | 0.64-0.72 |
| selected | muonall | 1.50-1.69 | 1.43-1.61 |
| selected | lionmuon | 1.29-1.44 | 1.28-1.43 |
| lr=0.002 | adamw | 1.03-1.06 | 1.03-1.06 |
| lr=0.002 | muon | 1.04-1.10 | 1.00-1.06 |
| lr=0.002 | moonlight | 1.39-1.43 | 1.34-1.38 |
| lr=0.002 | manifold | 0.71-0.79 | 0.51-0.56 |
| lr=0.002 | muonall | 1.25-1.33 | 1.20-1.27 |
| lr=0.002 | lionmuon | 1.06-1.13 | 1.05-1.12 |
| lr=0.004 | adamw | 1.00-1.16 | 1.00-1.16 |
| lr=0.004 | muon | 0.99-1.13 | 0.96-1.10 |
| lr=0.004 | moonlight | 1.32-1.45 | 1.28-1.40 |
| lr=0.004 | manifold | 0.68-0.81 | 0.48-0.58 |
| lr=0.004 | muonall | 1.20-1.36 | 1.14-1.30 |
| lr=0.004 | lionmuon | 1.01-1.17 | 1.00-1.16 |
