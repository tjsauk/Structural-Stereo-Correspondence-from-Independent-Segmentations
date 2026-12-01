# Updating the Structural-agent GitHub repository

This archive is a root-level overlay for https://github.com/tjsauk/Structural-agent (main). Extract directly into the local repository, allowing replacement of same-named files. Do not create another enclosing directory. The archive intentionally does not include `.git` or `LICENSE`; retain your existing Git history and MIT license. The archived original sources are retained for historical comparison. No simulation source or reference DXF has changed relative to the reference recording.

New or updated entry points:

- `run_analysis.bat` now runs the entire paper analysis, including cycles and paired sensitivity. Drag the existing extracted experiment folder onto it to analyze that recording instead of performing a new experiment.
- `run_cycles.bat` adds just the cyclic results to an existing base analysis. For a different output location, run `python analyze_paper.py <experiment> --cycles-only --output <new-folder>`.
- `run_experiment_and_analysis.bat` runs the paper experiment and then all analysis automatically; `run_experiment.bat` still only records the experiment; `start.bat` still launches the visual simulation.
- `compare_reference.bat` compares both the old base metrics and new cyclic JSON records. Drag an analyzed experiment onto it.
- `RESEARCH_IDEA.md` explains the motivation and representation in plain language. `ANALYSIS_METHODS.md` documents the exact methods and limitations.

Review changes with `git status` and `git diff` before committing. Do not commit raw recordings or generated `results/`. The large reference recording is not included; only its derived results and provenance are provided. The manuscript refers to the public repository URL. Tag the exact version used with the manuscript once the paper is finalized.
