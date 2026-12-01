# Structural organization of behavior, observations, and emerging knowledge

Research artifact for the manuscript *Investigating Structural Organization of Behavior, Observations, and Emerging Knowledge in a Simulated Agent* (Teemu Saukkio and Hashem Haghbayan).

The simulator is the repaired v2 implementation used to record the reference two-hour experiment. `experiment.py`, `simulation.py`, `memory_functions.py`, `Long_term_memory_functionsv9.py`, and `koti pohjakuva.dxf` are retained byte-for-byte from that recording. The new offline analyzer does not change the learned structures. This artifact examines representations and their structural properties; it does not demonstrate learned control, causal learning or predictive superiority.

## The idea in brief

The agent measures its surroundings and its own state (**observations**). Changes in these measurements are represented by recurring identities (**instances**), such as “fatigue increasing”. Repeated combinations of instance events are organized into alternative condition-sets for a target event (**patterns**). Because a target can also appear as a condition, these relations can form paths and close into loops, e.g. `A → B → C → A`. The study examines what kinds of such structures develop during interaction, and which observed event sequences they can represent. It also examines whether this coverage depends on the original temporal alignment of the observations.

For an accessible walkthrough with examples, see [RESEARCH_IDEA.md](RESEARCH_IDEA.md). For exact analysis definitions, see [ANALYSIS_METHODS.md](ANALYSIS_METHODS.md).

## Windows: three independent actions

Install Python from python.org (3.10 or later; the reference was Python 3.14.0 on Windows AMD64). Extract the repository into a writable directory. Keep `koti pohjakuva.dxf` in the same directory as `experiment.py` and `viewer.py`. No Docker, sandbox or virtual environment is needed. The launchers use the installed Python and install missing dependencies. For closest environment matching, run `py -3.14 -m pip install -r requirements-reference.txt` explicitly before launching; the compatibility requirements are in `requirements.txt`.

| File | Action |
|---|---|
| `start.bat` | Live Tkinter visual simulation; pause, speed, reset, view rays, trajectory and spatial control field. |
| `run_experiment.bat` | The default paper run: 7,200 s at 30 Hz, 216,000 steps, seed 20261127, initial heading 180 degrees, fixed start (6, 5.5) m. Outputs timestamped folder under `results/`. |
| `run_analysis.bat` | Analyze the latest completed paper experiment, including cyclic composition and the paired sensitivity comparison. Or drag an extracted experiment/run directory onto it. No simulation is performed. |
| `run_cycles.bat` | Add the new cycle and sensitivity analyses to an already analyzed paper run, without repeating the base analysis. |
| `run_experiment_and_analysis.bat` | Optional standard run followed by analysis. |
| `compare_reference.bat` | Drag an analyzed experiment onto this to compare its metrics with the included reference. |
| `quick_test.bat` | Small software smoke experiment, not publication evidence. |
| `export_analysis.bat` | Export event/descriptor history without large spatial field arrays; not needed to analyze data locally. |

The default floor plan is the exact reference DXF. To use another DXF, replace it under the same filename; the agent start and static-object coordinates are fixed, so ensure that they are valid in that environment. Such a run is not an exact reproduction of the paper. Keep raw field arrays if raw-field verification is desired. Use `STOP.txt` in the experiment folder for a clean stop; the paper analyzer deliberately refuses incomplete recordings. There is no resume of learning after interruption.

## Command-line equivalents

```sh
python -m pip install -r requirements.txt
python viewer.py
python experiment.py --seconds 7200 --runs 1 --seed 20261127 --output results/paper_run
python analyze_paper.py results/paper_run
# Instead, if the base analysis has already been generated without cycles:
# python analyze_paper.py results/paper_run --cycles-only
python verify_data.py results/paper_run
python test_repairs.py
```

For analysis of an already-existing exported dataset, extract the export ZIP and pass the experiment directory or its `run_01` directory to `analyze_paper.py`. Use `--output path/to/new_directory` for an alternate output location; analysis refuses to overwrite an existing destination. No raw NPZ files are required for the paper analyses. The full cyclic protocol requires a complete 216,000-step recording at 30 Hz; `analyze.py` remains available for base-only analysis and shorter completed test runs. `verify_data.py` additionally requires raw NPZ files and checks numerical descriptor reconstruction. The original `replay_events.py` allows exact corrected relation replay or whole-history shifted training replay; these are optional offline procedures, not the held-out shift analysis. The source-wise shift in `analyze.py` uses only the held-out interval, avoiding leakage across the split.

## Reproduction and reporting

See `ANALYSIS_METHODS.md` for exact definitions and deviations from the preliminary `ANALYSIS_PLAN.md`. `reference_results/` contains results produced automatically from the supplied two-hour event and descriptor recording, not embedded constants. The large raw reference recording is not included in this repository. Reference input archive hashes and recorded provenance are included. Numeric equality across operating systems and dependency versions is not promised; compare generated summaries and report discrepancies. One long run is not independent replication. Prior v1 runs used a different learner and are not pooled.

The full analysis produces `paper_analysis/index.html` linking the two reports. The base analysis produces `paper_analysis/run_01/` with CSV tables, JSON integrity and example records, PDF/PNG figures and `report.html` (open locally). The main experiment summary is also at `paper_analysis/summary.csv`. See methods for interpreting counts and rates. Illustrative examples are selected by documented deterministic rules; negative results are retained. The cycle subfolder contains `cycles.json`, `cycle_example.json` (when a qualifying example exists), `cycle_sensitivity.json`, CSV summaries and PDF figures. The comparison launcher also compares these JSON results to the included reference. If a cycle output directory already exists, choose another `--output` directory; results are not overwritten. The full analysis can take substantial time and memory because it decodes the recorded history again.

## Source and rights

The original source directory is retained for historical comparison only; runtime imports use the root v2 files. This update preserves the existing repository license and does not change rights to the code or floor plan. Do not commit the multi-gigabyte `results/` directory. Add a manuscript citation/DOI and choose a release tag after finalizing the manuscript and rights review.
