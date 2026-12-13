# Long quiet reception

## What the development errors measure

The first carrier-supervised continuation at 1,500 updates made 232 edits on the earlier 20 m development cases. Forty displayed insertions occurred in six long quiet cases at the same receiver setting, about 260 seconds in total. A further 33 appeared across 184 40 m quiet cases. The deployed v4 comparison made one and five. Each quiet case contributes zero reference characters. In [the two long local training recordings](edges.md), 40 of 833 accepted quiet intervals last at least seven seconds. The previous sampler draws a region uniformly, then uses up to five seconds.

Repeat [quiet_audit.py](quiet_audit.py) on the twelve surveys through hdsdr-faint with `--withhold benchmarks/field5/withhold-faint.json`. There were no new confirmed marks overlapping the 836 earlier training negatives or 190 earlier local development negatives within 250 Hz. Separately, 159 and 387 padded sides of local training cases had at least a partial mark within 24 Hz. The corresponding development counts were 88 and 21. Evidence can be incomplete, especially for short, weak and badly timed sequences. Keep the original labels, all development cases and exact scoring. Avoid drawing any new negative from a mere failure to confirm copy.

## Comparison

Replay additional negative examples from the same training-only pool, limited to intervals of at least four seconds. Draw the interval in proportion to its duration, then take four to eight seconds of its real receiver signal with the start uniform within the available bounds. With probability 0.45 translate the whole sample by a random offset within 55 Hz of its original tuning. Apply the same gain augmentation as other reviewed audio. Include the extra cold example in partial CTC with no tokens or optional edge space. Preserve all three originally drawn examples. Record the number of additional rows, samples, frequency changes and source frequencies of use.

Use `--background-rate 0.55` for the probability of appending such a row to an earlier reviewed training batch in the [carrier1 comparison](refinement.md). Score both snapshots, retaining the same objective. Report quiet insertions apart from edits in the nonempty cases. In particular, compare the effect on weak signals and real local tails before drawing conclusions. No quiet detector, thresholds or hints are added at inference.
