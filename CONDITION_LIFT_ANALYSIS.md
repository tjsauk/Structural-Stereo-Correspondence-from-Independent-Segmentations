# Predictive information in condition-sets

This add-on reproduces the condition-set lift analysis and the corresponding paper figure. It reads a completed recording, reconstructs the frozen activation condition-sets, and evaluates them on later recorded events. It does not modify the simulator, controller, learning mechanism, or original recording.

## Installation and execution (Windows)

Extract this ZIP into the existing Structural-agent repository root, keeping the `analysis/` and `reference_results/` directories. All files are additions. The existing `setup_python.bat` and requirements are sufficient (Python 3.10+, NumPy and Matplotlib; orjson is optional for faster JSON reading). No new simulation is necessary if the full paper recording is already available.

- Double-click `run_condition_lift.bat` to analyze the latest completed paper experiment under `results/experiment_*/`.
- To choose a specific recording, use Command Prompt in the repository root:

```bat
run_condition_lift.bat "results\experiment_20261130_072130"
```

A run directory (`...\run_01`) or a complete single-run ZIP is also accepted. Split upload parts must first be reassembled into the complete archive. The reference protocol requires all 216,000 steps at 30 Hz, with the original 720 chunk files and a complete status. CSV outputs alone are not sufficient to recompute the analysis.

To compare the recalculated numerical results with the original paper recording:

```bat
run_condition_lift.bat "results\experiment_20261130_072130" --compare-reference
```

The reference comparison is appropriate for the original recording, not necessarily a new simulation. A new output directory must be chosen if the default already exists:

```bat
run_condition_lift.bat "results\experiment_20261130_072130\run_01" --output "lift_recheck" --compare-reference
```

The same Python analysis can be run directly on other platforms:

```sh
python analysis/analyze_condition_lift.py /path/to/recording --output lift_recheck --compare-reference
```

## Output

For a recording directory, outputs are saved under `experiment_*/paper_analysis/run_01/condition_lift/`. A ZIP input defaults to a sibling directory named after its stem plus `_condition_lift`. Existing results are not overwritten.

| File | Contents |
| --- | --- |
| `condition_lift_by_core_and_target.csv` | Per-core and per-target results, counts, baseline probability, conditional probability and lift. |
| `condition_lift_summary.csv` | Pooled results for every checkpoint, evaluation mode and horizon. |
| `condition_lift_threshold_counts.csv` | Paper's 0.5-s core-onset counts: eligible sets, lift > 1, lift >= 1.2 and lift >= 1.5. |
| `condition_lift_examples.pdf` | Vector figure of every qualifying final-checkpoint core with lift >= 1.5. |
| `condition_lift_examples.png` | PNG preview of the same figure. |

A copy of the original numerical outputs and the paper figure is included in `reference_results/run_01/condition_lift/`. `--compare-reference` checks all three CSVs, field by field (numeric tolerance 1e-12). The figure uses an installed Times New Roman font if available, otherwise Tinos, Liberation Serif or DejaVu Serif, and embeds TrueType fonts in the PDF. No fonts are distributed.

## Exact evaluation protocol

The reference run contains 216,000 frames. Activation-core collections are frozen after 10, 30, 60, 120 and 300 s and 12, 24, 36, 48, 60, 72 and 84 min. Pattern deltas are applied in encounter order; snapshots include updates strictly before their checkpoint. Equal nonempty cores are combined and retained if they have at least two distinct target occurrence times. All checkpoints are evaluated against the same final 30% (84--120 min), with 300-frame guards at both ends. Only activations in the test interval count towards buffer membership. The original logged activation buffer is used, including current-snapshot activations of other identities.

For a particular target identity, the eligible snapshot set comprises source-present snapshots at which the target tracker is inactive and no target activation is logged at that snapshot. For a horizon of h steps, the outcome is whether that identity activates at least once strictly after the snapshot and within h steps. The baseline is the fraction of all eligible snapshots with that outcome (not the fraction of snapshots without matching conditions).

A core matches if every member identity is present in the recent activation buffer; order is immaterial. The four modes are:

- `core_onset`: first snapshot of each false-to-true match of an individual core (then filter for target eligibility).
- `core_matched`: all eligible snapshots matching an individual core.
- `target_onset`: first snapshot of a false-to-true match of the union of any core for the target (then filter for eligibility).
- `target_matched`: all eligible snapshots matching at least one core for the target.

Each mode uses horizons of 1, 3, 15, 30, 60, 150 and 300 steps (1/30, 0.1, 0.5, 1, 2, 5 and 10 s). For n matched eligible snapshots with k future target occurrences, the conditional probability is k/n. Lift is conditional probability divided by that target's baseline. The pooled lift is total hits divided by the sum of expected hits (each row's n times its target baseline); overlapping conditions can count the same snapshot more than once. Qualifying rows require n >= 30 and expected hits >= 10. Undefined lift is left blank when baseline is zero.

The paper comparison uses `core_onset` at 0.5 s. From 10 s to 84 min, qualifying sets increase from 22 to 84; sets with lift > 1 from 9 to 46, with lift >= 1.2 from 4 to 19, and with lift >= 1.5 from 1 to 6. The plot displays all six qualifying final-checkpoint cores meeting the last threshold. Integer identifiers are references to instance identities, not semantic labels.

These are descriptive associations within a single later test interval. The above-baseline counts and threshold-selected examples are not significance tests. Repeated snapshots/overlapping horizons and post-hoc selection limit statistical interpretation; elevated lift does not establish a causal or action-conditioned effect. The baseline is target-specific and checkpoint-independent, but the pooled baseline varies with the composition and frequency of matched cores.
