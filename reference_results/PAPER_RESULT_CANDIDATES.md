# Reference paper result candidates

Generated from the reference summary and held-out table. Use these values rather than preliminary conversational estimates. The paper should describe one complete run, the frozen checkpoints, eligibility definitions and the shift controls.

| Measurement | Value |
|---|---:|
| steps | 216,000 |
| sim_seconds | 7,200.0 |
| events | 523,875 |
| active_identities | 140 |
| distinct_active_source_value_pairs | 26,417 |
| multi_value_identities | 119 |
| complete_episodes | 261,424 |
| max_distinct_rounded_values_per_active_identity | 4,610 |
| patterns | 145 |
| activation_unique_contexts | 210,886 |
| activation_sets | 226 |
| deactivation_sets | 3,369 |
| order_cores_with_multiple_repeated | 135 |
| order_cores_size4_multiple_repeated | 17 |
| alternative_targets | 51 |
| alternative_targets_two_unique | 34 |
| chain_starts | 215 |
| chain_length_5 | 71 |
| support_references | 479,381 |
| support_violations | 0 |
| signature_checks | 2,389,433 |
| signature_mismatches | 0 |

## Held-out evaluation

| Metric | First checkpoint | 70% checkpoint |
|---|---:|---:|
| Same-snapshot coverage | 99.13% | 99.80% |
| Same-snapshot FPR | 56.47% | 75.15% |
| Same-snapshot precision | 1.83% | 1.39% |
| Strict-past coverage | 83.06% | 91.90% |
| Mean core size | 5.62 | 4.65 |

Exact-context positive coverage: 13.73%. Strongest single core coverage: 92.41%. Shifted-test coverage range: 98.89%–99.02%.
Observed greedy chain first-link candidate precision: 15.69%; prevalence baseline: 16.82%.

These metrics support structural reuse, compactness of the core representation, observed temporal order flexibility and composition. The high shifted coverage and increasing false-positive rate do not support improved discrimination, causal learning or predictive superiority. No independent replication is claimed.


## Recurrent paths (focused manuscript revision)

See `run_01/cycles/cyclic_development.csv` and `cycle_sensitivity.csv` for the full automatically derived tables. In the 214-anchor logged-buffer analysis, first-start cyclic coverage increases from 8/214 (3.74%) at 10 s to 123/214 (57.48%) at 84 min; any-start coverage increases from 55/214 to 214/214. Conditional first-start coverage increases from 8/55 to 123/202. The first cycle in the repeated-support projection appears at step 58. The first 84-min realized example is 16 -> 33 -> 44 -> 29 -> 16, spanning 17 steps; exact support and member timestamps are included in `cycle_example.json`.

In the separate paired reconstructed-buffer analysis at 84 min, the mean original first-start coverage is 57.67%, versus 64.65% for shifted streams. Cyclic coverage is therefore a structural measure, not evidence that cross-source dependencies are increasingly specific. The five comparisons share a single observation history and are not independent simulations. Use the actual reference CSV/JSON for exact values, not rounded prose.
