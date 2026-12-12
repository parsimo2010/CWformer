# Covering the expanded recording inventory

Start each new continuation from a single acoustic model chosen using development evidence. Keep every earlier finalist and all four matched training arms for selection. Select the deployment candidate once before evaluating any holdout. No other receiver runs with the chosen model.

## Coverage training

Use the same verified training selection for the survey cache, the new timing profiles, and all training draws. Validate source clocks and guard intervals against the 98-source registry. Exclude copies of earlier training intervals, duplicate PCM, guard regions and all held-out events. The published training audit reports counts of these exclusions. Replay eligible surveys using signed PCM, checked at every draw. Track counts by original capture.

Group examples by padded duration, permute the examples in each group and then shuffle the batches together. Use a 4,096-frame budget for larger surveys and cap a batch at 36 examples. Consume a complete batch on the last two updates of every three. Continue until each eligible row has been visited once for every requested cycle. On the other updates, draw prior continuous reviewed examples (34%), earlier field clips (17%), synthetic data from the [new timing and echo study](receiver-study.md) (26%), earlier measured synthesis (6%), hybrid (7%) or real character splicing (10%). Use the same deterministic stream for allocation on resume. Refuse a final checkpoint unless it covers exactly the expected number of complete cycles and the correct number of visits to each original. Record any later additions as separate review hashes. Run further coverage training for new sources that finish review after an earlier training cycle.

Use greedy CTC in development and deployment. Compare past-only gain toward 2.75 log power with the original front end. Keep gain disabled in standard matched runs. No file-specific normalization or oracle pitch enters the receiver. Use the same optimizer, parameter averaging, warmup and decay as the [paired training recipe](training.md). Allow varying seeds, peak rates and validation intervals for subsequent training.

## Refinement

Compare a shorter refinement that draws 25% earlier continuous reviewed batches, 14% original field clips, 23% survey, 11% repeated hard survey, 13% new sender simulation, 4% earlier measured simulation, 4% hybrid and 6% spliced. Check the effect of a nonzero edit-risk loss only during training. Keep the previously registered development objective and break ties by the same criteria. Report all runs, parents, chronological updates, settings, actual usage and any retained tradeoffs. Continuous reception, startup history, sender transitions and historical comparisons are measured separately.
