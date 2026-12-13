# Checking conflicting word boundaries on the training recordings

The same sound can occur in an earlier CWformer reference and a later independent survey of the entire passband. The [endpoint comparison](search.md) measures this before earlier overlap is removed for training. A change of cut can alter the estimate of a sender's ordinary pauses. The two copies may differ even on identical key groups. This is a test of transcription and timing, separate from decoder performance.

Use all earlier training keys, all HDSDR survey passes through the additional timing readers and the initial hosted survey. Remove the [current exclusions](withhold-timing.json). Require coincident starts and stops within 70 ms, matching original, same receiver channel and a carrier within 18 Hz. Keep the nearest correspondence before inspecting spelling. In an interval between two matches require agreement on both keyed groups and that both are adjacent in the same new clip. Flag every spacing disagreement. Independently flag any differing keyed group with a coincident extent.

| Training subset | Prior keys | Matched | Same code | Comparable gaps | Disagreeing gaps | Differing patterns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | 18,277 | 16,053 | 16,052 | 9,155 | 52 | 1 |
| Hosted | 19,742 | 9,883 | 9,882 | 8,094 | 67 | 1 |

Make a [symmetric context cut](gap_review.py) from the verified survey channel, including up to four seconds before and after the event. Reader pairs see the anonymous receiver audio with the event at the midpoint. They must not see either prior interpretation, disputed events on other receivers, old callsigns or any recognizer outputs. Freeze both copies before comparison. Require their actual mark groups on both sides of a gap, or the complete enclosing mark pattern when the center is keyed. Each also judges confidence. No language completion is allowed.

For new benchmark material retain copy at these challenged positions only where both readers are confident, agree exactly on the disputed relation and required adjacent patterns, and independently support the new reading. Record the exclusions individually. Preserve the raw candidate and prior decisions in full. The decisions cannot change the existing locked regression targets. Earlier training annotations and already completed experiments remain identified by their own hashes. Report earlier unsolved conflicts separately, including whether the underlying interval was already skipped to prevent duplicate training. Do not infer a population error rate from this sample of disagreements.

Reproduce by running the [matching](copy_recall.py) and [packing](gap_review.py) commands in [search.md](search.md) with `--withhold benchmarks/field5/withhold-timing.json`. In order, the local groups are `hdsdr hdsdr-extra hdsdr-sweeps hdsdr-deep hdsdr-burst hdsdr-faint hdsdr-timing`. Use group and part `external` for hosted recordings. Keep each audio directory private and separate from the key and source files.

## Results of the four independent copies

The [sealed copies and event decisions](https://github.com/parsimo2010/MorseDecode/tree/main/benchmarks/cw/review/dec12/boundaries) support the two new pulse patterns and 61 word boundary decisions. In 47 cases at least one copy had limited confidence. Eleven additional cases lacked agreement with the survey despite two confident readings. Withhold each whole new clip with any unresolved position.

| Audio | Events | Supported | Uncertain | Disputed | Affected clips | Withhold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | 53 | 42 | 11 | 0 | 42 | 8 |
| Hosted | 68 | 21 | 36 | 11 | 54 | 40 |

The earlier overlap check in [Previous.overlap](../../neural_decoder/field5_data.py) already removed all 96 new copies, including all 48 exclusions, from supervised learning on this survey. The [full audit](full-audio.md) and its training inventory are unaffected. Earlier supervised runs retain the original annotations, including instances where this investigation supports the newer interpretation. No solution was inferred for positions where the reviewers disagreed. This study concerns training sources only.
