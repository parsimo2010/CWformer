# Partial symbols at receiver boundaries

The real-data continuation at step 3,000 made 236 display errors on the earlier 20 m development cases. Of those, 172 were inserted letters and another 43 inserted spaces. This rose from 207 edits in the matched control, even as the combined count on the two additional tail sets decreased from 1,331 to 911. Neither result changes the registered development objective.

## An independent clock check

Compare the frozen first-pair HDSDR findings with the previous 20 m and 40 m [training](quiet-train.json) and [development](quiet-valid.json) intervals. Align by source digest, stream, absolute time and receiver pitch. Check quiet cases and the padding outside the first and last keyed symbols. Keep a 50 ms separation from the edge symbols and count a new key if its interval overlaps this remaining padding by over 14 ms. Count a complete key only if the whole keyed interval is inside the padding. The same mark can straddle the boundaries of two crops.

| Earlier labels | Cases with extra keying within 24 Hz | Complete key observations | Partial key observations |
|---|---:|---:|---:|
| 20 m train | 141 | 27 | 127 |
| 40 m train | 351 | 58 | 321 |
| 20 m development | 74 | 10 | 71 |
| 40 m development | 21 | 1 | 20 |

None of the 833 quiet local training intervals of at least one second or 190 quiet local development cases had a new paired confirmation within 250 Hz. An absence of confirmation does not establish silence. The three additional training negatives in conversation audio were not surveyed by HDSDR. Keep the HDSDR check separate from their later external review.

The counts above use the two old local recordings in a new search. Some incoming or outgoing partial keys can sound like complete shorter characters. Even correct decisions on complete marks near the edge may count as errors on a previously published crop. Keep the old cases, clocks, labels and scoring intact. Selection never uses a repaired score. To repeat the check, run `python benchmarks/field5/quiet_audit.py runs/field5/hdsdr --split train --out train.json` and again with `--split valid --out valid.json`.

## Controlled training comparison

Use the [balanced continuation](coverage.md) from a single development parent. Compare complete training clips against drawing a first or final partial character with a specified probability on survey rows with three or more complete symbols. Use a separate random stream. Cut inside the central half of one measured mark, retaining at least two full characters and preserving their internal spaces. Give half of cuts to the mark that leaves the smallest fragment. Keep the real samples, noise, drift and measured envelope up to the cut. Record the number of cut initial and final keys in each checkpoint. Exclude that incomplete symbol from supervision. Compare unchanged natural and stress development scores, including weak and irregular signals, and contrast first and last letter errors. No deployment cropping, receiver reset, endpoint rule or postprocessing is introduced.
