# Solver Performance Analysis: instances and results

Data for the paper *Solver Performance Analysis: Two Case Studies Investigating the Time for Finding
Optimal Solutions versus Proving Optimality* by Ahmet Cürebal and Stefan Voß (Journal of the Operational
Research Society).

## Contents

| Path | Content |
|---|---|
| `instances/` | The 200 TKP instances (I1–I100, U1–U100); see `instances/read_me.txt` |
| `instances_MSCRB/` | The 192 MSCRB instances: 32 configurations × 6 instance-generation seeds |
| `instances_param_study_20261110.txt` | The 60 TKP instances of the parameter study |
| `results/tkp_callback/` | TKP, Gurobi and CPLEX with the observe-only callback: 200 instances × 10 seeds per solver |
| `results/tkp_base/` | TKP without callback (callback check): seeds 0–1 |
| `results/tkp_params/` | TKP parameter study, Gurobi with Heuristics 0 / 0.5 and MIPFocus 2 / 3: 60 instances × 10 seeds × 4 settings |
| `results/mscrb_callback/` | MSCRB, Gurobi with the observe-only callback: 192 instances × 10 seeds |
| `results/mscrb_base/` | MSCRB without callback (callback check): seeds 0–1 |
| `results/summary/` | One row per run, the callback check, and the summaries "as if the time limit were T" (`cut1800` … `cut18000`) |
| `website/` | The time-to-target viewer at https://cuerebalandvosssolver.netlify.app/ (TKP runs with callback) |

## Settings

All runs: time limit 18,000 s, one thread, MIP gap 1e-9, solver seeds 0–9 (callback check: 0–1),
Gurobi 13.0.3, CPLEX 22.1.1, AMD EPYC 9654 processors. A run whose search tree reached 25 GB stopped
and counts like a time-limit run (status "memory limit exceeded").

## Files per run

Each run is named `<instance>__seed<s>__thr1__tl18000` (parameter study: plus `__H0`, `__H0.5`, `__MF2` or `__MF3`):

* `.json`: summary, parameters, proof-phase analysis, solution timeline and progress samples
* `logs/<run>.log`: the solver log

The Gurobi licence number and the cluster user name in file paths are replaced by `[censored]`.
