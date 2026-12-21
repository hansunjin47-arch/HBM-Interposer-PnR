# Two-stage placement and routing for HBM interposer design

This repository contains the code for the paper:

> Y. E. Kim, S. J. Han, B.-I. Kim, D. G. Choi, H. K. Kim, and J. R. Kim, "A Two-Stage Placement and Routing Framework for HBM Interposer Design," submitted to *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*.

It contains two versions of the framework: interposer placement (IPP) followed by multi-layer interposer routing (MIRP).

- Root folder: fixed-PKG experiments on Cases 2–5 (Table VI(a) of the paper).
- `case1/`: Case 1-scale instances, where PKG bumps are assigned by the placement. See [Case 1](#case-1).

The Case 1-scale synthetic instances and their solutions are in [HBM-Interposer-Benchmark](https://github.com/hansunjin47-arch/HBM-Interposer-Benchmark).

## Requirements

- Python 3.11 (tested with 3.11.13)
- numba 0.61, Gurobi 12.0.1 (`gurobipy`, license required), numpy, pandas, scipy, scikit-learn, matplotlib, line_profiler

```bash
pip install -r requirements.txt
```

## Layout

```
run_experiments.py          placement -> routing -> metrics, for each case and seed
run_case2-5.bat             Windows batch: run_experiments.py + L4 completion
collect_results.py          collect metrics of runs/ into one spreadsheet
configs/case2-5_thesis.json parameter set for Cases 2-5
common/                     seeds, timers, LNS logs (xp.py); WL, Dev, bend, spacing checks (xp_metrics.py)
case2-5_placement/          IPP (Hungarian + LNS); parameters in InputFiles/new_parameters.csv
case2-5_routing/            MIRP (A*, LNS re-routing, LNS + Lagrangian relaxation, partial routing)
postprocess/                L4 completion with updated length bounds (Sec. IV-B-6)
ask_competition_instances/  ASK competition instances (small/medium/large, 3 each) with reference solutions; see its README.txt
```

## Input data

The Case 2–5 benchmark data come from [12] in the paper and are not included. Place them as

```
case2-5_placement/InputFiles/testcase1.csv   Case 2
case2-5_placement/InputFiles/testcase2.csv   Case 3
case2-5_placement/InputFiles/testcase3.csv   Case 4
case2-5_placement/InputFiles/testcase4.csv   Case 5
```

Each file has one row per signal:

| Column | Description |
|---|---|
| `netname` | Signal name |
| `tsv_x`, `tsv_y` | Base bump center (µm) |
| `bump_x_post`, `bump_y_post` | Assigned PKG bump center (µm) |
| `group` | `group1`, `group2`, or `group3` |

## Running

```bash
python run_experiments.py --profile thesis --cases 2 3 4 5 --seeds 1-5 --tag my_tag
cd postprocess
python run_fix_set.py fix4_out 4 "my_tag/case*"
```

- Results before L4 completion are written to `runs/<tag>/case<c>_seed<s>/`, and results after it to `postprocess/fix4_out/<tag>/case<c>_seed<s>/`. Runs that were already fully connected are skipped by the second step.
- Parameters can be overridden with `--set`, e.g. `--set route.T_PENALTY=0.2`. See `python run_experiments.py --help`.
- On Windows, set `TAG` and `SEEDS` in `run_case2-5.bat` and run it.

## Output

| File | Content |
|---|---|
| `metrics.json` | Connected signals, WL (µm), bends, Dev (%) per group, spacing violations |
| `signals_metrics.csv` | Per-signal length on L1–L4, total length, bends |
| `status.json`, `timing_*.json`, `lns_trace_*.csv` | Settings, runtime, LNS trace |
| `routing/pkl/signals_<ver>_step14.pkl` | Final routing before L4 completion |
| `routing/pkl/signals_<ver>_step15.pkl` | Final routing after L4 completion (`fix4_out` only) |

## Case 1

`case1/` runs the full five-step placement (Fig. 2), including the base–via2 step with the PKG availability term, and then routing. It is a working copy adapted to read synthetic instances; it is not byte-identical to the code used for the paper.

```
case1/run_case1_instance.sh        placement + routing for one instance
case1/run_case1_routing_only.sh    routing only, reusing the placement result
case1/convert_benchmark.py         convert a HBM-Interposer-Benchmark instance to the input format below
case1/placement/                   IPP; parameters in InputFiles/placement_parameters_case1.csv
case1/routing/                     MIRP
```

Put each instance in `benchmark datasets/data/case1/instance_case1_<N>/` at the repository root:

| File | Columns / content |
|---|---|
| `micro_bump.csv` | `group` (`G1`–`G5`), `micro_id`, `micro_x`, `micro_y`: base bumps (µm) |
| `C4_candidate.csv` | `candidate_id`, `C4_x`, `C4_y`: PKG bump candidates (µm) |
| `input_case1_<N>.yaml` | `routing.sigma` (`G1`–`G5`) and `routing.rho` (`M1`–`M4`) |
| `ground_via.csv` (optional) | `x`, `y`, `layer_from`, `layer_to`: ground vias (µm) |

Coordinates start at 0. In `ground_via.csv`, layer 1 is the PKG bump side.

The instances in [HBM-Interposer-Benchmark](https://github.com/hansunjin47-arch/HBM-Interposer-Benchmark) can be converted to this format with `convert_benchmark.py`:

```bash
cd case1
python convert_benchmark.py <path>/HBM-Interposer-Benchmark/instances/instance_case1_1 1
PYTHON=python bash run_case1_instance.sh 1
```

Results are written to `case1/4. 결과/case1/`. Crossing, direction conflict, and spacing of each placement step are printed to the console before and after LNS; the base–via2 step also prints PKG availability.

## Case 1 (TCAD code)

`case1_tcad/` holds the Case 1 code that was used to reproduce Tables V and VII of the paper. It differs from `case1/` above in these ways:

- The placement and routing source files are the TCAD Case 1 code. The ground-via changes are in `placement/new_function.py` and `routing/functions_sub_gnd.py`.
- Step S2 of the placement calls the soft PKG matching (`make_pkg_violation`) and the window repair (`repair_out_of_window_s2`).
- The parameters are the Case 1 values of Table IV. They are set in `placement/InputFiles/new_parameters.csv`, `routing/setting.py` and `routing/entities.py`.
- `postprocess/fix7s_c1.py` is the post-processing of Sec. IV-B-6. It is `postprocess/fix_l4v.py` with the Case 1 σ values, plus one last step: in each group whose Dev exceeds σ, the short signals are lengthened.
- The mode `viafix` turns on a via relocation fix in the placement (`HBM_TOY_VIA_FIX=1`, `HBM_VIA_DIST_W=0.05`). This fix is not part of the paper. The mode `base` is the original algorithm. Apart from this fix, the two modes are identical.

```
case1_tcad/run_placement_routing.sh   placement -> routing -> metrics -> post-processing
case1_tcad/run_routing_only.sh        routing -> metrics -> post-processing, reusing a placement result
case1_tcad/_common.sh                 steps shared by the two scripts
case1_tcad/data/instance_case1_<N>/   synthetic instances 1-5
case1_tcad/placement/                 IPP (new_main.py)
case1_tcad/routing/                   MIRP (main.py); functions_sub_gnd.py is used for the synthetic instances
case1_tcad/tools/param_check.py       compares the parameters of a run folder with Table IV
postprocess/fix7s_c1.py               post-processing for Case 1
```

### Data

`case1_tcad/data/instance_case1_<N>/` contains the five synthetic Case 1-scale instances of [HBM-Interposer-Benchmark](https://github.com/hansunjin47-arch/HBM-Interposer-Benchmark), in the input format of this code. The coordinates are the same as in the benchmark.

| File | Columns | Content |
|---|---|---|
| `base_die_bump_case1_<N>.csv` | `netname`, `group`, `tsv_x`, `tsv_y` | Base bumps (µm). The 902 signals are in `group1`–`group5`; `NC` marks a bump without a signal. |
| `pkg_bump_case1_<N>.csv` | `netname`, `bump_x`, `bump_y` | PKG bump candidates (µm) |
| `ground_via_100um_case1_<N>.csv` | `name`, `x`, `y`, `diameter_um`, `layer_from`, `layer_to` | L2–L3 ground vias on a 100 µm grid (for reference) |

The code builds the ground vias from `HBM_GND_PITCH` (default 100 µm); `ground_via_100um_case1_<N>.csv` lists the same vias and is not read by the code.

The real Case 1 data are not included. To use them, put `base_die_bump_250306.csv` and `pkg_bump_250306.csv` in `case1_tcad/placement/InputFiles/`, use `real` as the instance, and set `excluded_signals` in `new_parameters.csv`. `excluded_signals` lists the net names to leave out, such as differential pairs.

### Placement and routing

```bash
PY=python bash case1_tcad/run_placement_routing.sh <base|viafix> <seed> <instance 1-5 | real> <out_dir>
# e.g.
PY=python bash case1_tcad/run_placement_routing.sh base 1 1 runs_case1/inst1_base_s1
```

### Routing only

This script runs the routing again on the placement result of an earlier run. The earlier folder is only read; the result goes to a new folder. The via relocation fix changes only the placement, so the routing code is the same for both modes.

```bash
PY=python bash case1_tcad/run_routing_only.sh <placement_run_dir> <out_dir> [seed]
# e.g.
PY=python bash case1_tcad/run_routing_only.sh runs_case1/inst1_base_s1 runs_case1/inst1_base_s1_route2
```

The seed defaults to the seed of the earlier run.

### Output

| Path | Content |
|---|---|
| `run_info.txt` | Mode, seed, instance, version tag |
| `run_status.txt` | Return codes and runtimes |
| `param_check.txt` | Parameter check against Table IV (placement and routing run only) |
| `metrics_step14/metrics.json` | Metrics after routing |
| `fix7s/metrics.json` | Metrics after post-processing: connected signals, WL, bends, Dev per group, spacing violations |

### Requirements and runtime

- `bash` is required (Linux, macOS, or Git Bash on Windows). Set `PY` to the Python executable.
- Gurobi needs an academic or commercial license. The size-limited license that ships with `pip install gurobipy` is too small for the placement MILPs.
- On a 64 GB Windows PC (Python 3.13.5, Gurobi 13.0.2), one synthetic instance took about 70–105 min: placement 35–45 min, routing 30–65 min, post-processing 1–7 min. The real Case 1 data take about 3 h. Routing of a Case 1-scale instance uses up to about 31 GB of memory.
- Runs with the same seed are not bit-identical. The placement MILP gives the same solution, but small floating-point differences in the following LNS change which moves are accepted, so the final placement and the metrics can differ from run to run. In a repeated run of instance 1 (`base`, seed 1), Dev of group 1 after post-processing was 6.9% in one run and 14.8% in the other. Compare results over several seeds.
