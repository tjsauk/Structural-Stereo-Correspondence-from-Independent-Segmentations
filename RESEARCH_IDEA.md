# What are we investigating?

This is a research simulator for the manuscript *Investigating Structural Organization of Behavior, Observations, and Emerging Knowledge in a Simulated Agent* (Teemu Saukkio and Hashem Haghbayan).

The long-term question is how a robot could gradually construct knowledge from its own observations, and eventually use that knowledge to organize its behavior. This experiment examines a possible **structure of that knowledge and a mechanism for constructing it**. It is not a finished learning or planning system.

## 1. Observation: what is being measured?

The agent moves around a simulated apartment. At each step, the simulator produces observations of the surroundings and of the agent's own state. For example, a wall observation is a spatial field, represented for temporal processing by four numbers: average horizontal position, average vertical position, average amplitude and the number of retained samples. Fatigue is a scalar observation. Every observation has a source label so that successive measurements of that source can be compared.

The observations also drive the spatial controller that makes the agent move and look around. The resulting movement produces more observations. The relation learner runs alongside this interaction loop; its patterns do not control the agent in this implementation.

## 2. Instance: how is an observation changing?

Instead of assigning a different identity to every numerical value, the temporal mechanism compares successive measurements. Each component may increase, decrease or stay equal. A source label and the comparison signature together identify a logical instance.

For example, fatigue increasing from 0.1 to 0.2 and fatigue increasing from 0.5 to 0.6 have the same qualitative change identity. The start and end of an active instance are recorded as activation and deactivation events with timestamps. The actual tracker has initialization and transition handling; an activation is not simply emitted at every frame with a rising value.

In the code, each distinct logical identity has an integer ID. An ID such as `16` is just a reference to a source and comparison signature, not a measured value, an ordinal rank or a semantic class. The same identity can appear repeatedly at different times. Different sources can have active instances at the same time.

## 3. Pattern: what else tends to happen around an event?

Suppose the agent records three contexts when event E occurs:

```text
{A, B, C, X}    E occurs
{A, B, C, Y}    E occurs
{A, B, C, Z}    E occurs
```

A possible shared condition-set is `{A, B, C}`. The implementation uses intersections and branch refinement to organize repeated contexts around a target instance ID. It uses a recent activation-event buffer (nominally 50 events), not a fixed-duration window, and retains supporting target timestamps. It maintains separate activation and deactivation selections. A pattern is indexed by the target identity; one pattern may contain several alternative sets, for example:

```text
{A, B, C} ──┐
            ├── E
{F, G} ─────┘
```

The arrows show a recorded association, not a proven causal rule. Set membership does not impose a particular order on the members. The original buffer may contain events from the same snapshot as the target; the later strict-past analysis applies a stronger requirement.

## 4. Composition and closed pattern paths

The target of one pattern uses exactly the same identity format as the conditions of another. Consequently, associations can be composed. A hypothetical example is:

```text
{A, X} -> B
{B, Y} -> C
{C, Z} -> A
```

This describes a candidate loop A -> B -> C -> A. All the other conditions (X, Y, Z) matter as well: an edge in the projected graph is not enough to establish a realized loop.

The analysis freezes the learned structures at selected experience times and checks whether a path corresponds to actual later activation events. Each successor must satisfy an entire frozen condition-set, every member's latest activation must strictly precede the target, and the previous event must be the exact latest occurrence of a member of that set. Consecutive linked events must be at most 0.5 seconds apart. A closing event has the same logical identity as the first, but occurs later; it need not have the same numerical value or physical location. The measured loops have two to four links. This is a retrospective search, not an online prediction.

In the reference run, one example is `16 -> 33 -> 44 -> 29 -> 16`, spanning 17 simulation steps (about 567 ms). The complete cores and member timestamps are in `reference_results/run_01/cycles/cycle_example.json`; the IDs are not semantic labels.

## 5. What does the experiment tell us?

The simulated experience produces a growing and changing collection of relations, with shared contexts, alternatives and recurrent paths. On a common later interval, the frozen models increasingly represent observed closed paths: the fraction of fixed anchors for which the first activation starts a realized cycle increases from 8/214 after 10 seconds of experience to 123/214 after 84 minutes. The test data were not used to form those frozen models. These are counts of anchors with a supported retrospective path, not chances that an agent correctly predicts its future.

A crucial qualification: a model with many connections and broad conditions can also represent many unrelated sequences. In the paired source-shift analysis, disrupting cross-source temporal alignment does not reduce cyclic coverage; at the final checkpoint the shifted mean is higher. The experiment demonstrates a possible relational format and its development, not the discovery of reliable causal or predictive dependencies. The reference is one chronological simulation history; the five shifts are not independent simulations.

## 6. Why study observation formation and a future controller?

A future knowledge-guided controller could investigate alternative paths, selection of relevant conditions, competing or inhibiting contexts, and how to interpret a closed path. A loop might represent useful repeated behavior or a situation where the available knowledge does not provide an exit toward a goal. A loop alone cannot distinguish these possibilities. These mechanisms remain future work.

The current observation sources (such as wall and floor fields) are predefined and described by a few numerical properties. Different physical situations can therefore receive identical qualitative identities. This could contribute to broad contextual matching, but the experiment does not isolate its effect from the condition refinement or graph connectivity. For future learning research, the observation interface should make distinguishable units, measurable properties and correspondence across successive observations available without prescribing environmental concepts in advance. Whether richer sensory-derived representations improve relation specificity must be investigated separately.

See [README](README.md) for running the code and [ANALYSIS_METHODS](ANALYSIS_METHODS.md) for exact definitions. The figures and data in `reference_results/` are recorded-run outputs, not values used by the learner or analyzer.
