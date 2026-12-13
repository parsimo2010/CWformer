# Reception and readable copy

The first four search passes from [MorseDecode](https://github.com/parsimo2010/MorseDecode/tree/942ba43/benchmarks/cw/review/dec12) provide two different checks on ascertainment. All search and review decisions were made on the original recordings or anonymous waveforms before matching any letters from these earlier collections. No CWformer predictions enter either check.

## Does a view cover the transmitted character?

The [source-clock comparison](search_recall.py) uses boundaries, oscillator records and received pitch without any reference text. Count a hit when the union of rendered time intervals covers an entire character on the same original file and channel. Require every contributing tuning to fall within the stated difference from measured pitch. The counts are cumulative across search methods. Native views can overlap. These are earlier timed observations, without deduplicating adjacent files of annotations. Some of the earlier annotations are reserved for evaluation. Only a timing and carrier overlap is checked there.

| Earlier observations | Total | Primary within 10 Hz | Add coherent within 10 Hz | All four within 10 Hz | Primary within 18 Hz | All four within 18 Hz |
|---|---:|---:|---:|---:|---:|---:|
| [Local HDSDR](hdsdr-first-recall.json) | 22,032 | 21,723 | 22,029 | 22,029 | 21,955 | 22,032 |
| [External](external-first-recall.json) | 24,767 | 23,360 | 24,756 | 24,756 | 24,323 | 24,767 |

Each input is a compressed channel ledger checked against its sealed hash. The four local ledgers reside under the review folder. The external map is split for Git and can be [assembled with its checksum](https://github.com/parsimo2010/MorseDecode/blob/942ba43/benchmarks/cw/review/dec12/survey_parts.py) in the survey work directory. Run from the CWformer root with the original working folder (including the `external` subdirectory for external sources) and the path to the review folder.

```sh
python benchmarks/field5/search_recall.py hdsdr WORK --review REVIEW --out hdsdr-first-recall.json
python benchmarks/field5/search_recall.py external WORK --review REVIEW --out external-first-recall.json
```

## Do two independent reviews produce the same marks?

Use only earlier **training** cases. In the [copy comparison](copy_recall.py), select a corresponding character by smallest endpoint distance at the same original SHA-256 and stream within 18 Hz. Both endpoints must match within 70 ms. Never prefer a candidate for sharing the same code. Compare the resulting exact dot-dash groups. Only compare spacing when two consecutive matches have identical patterns and are adjacent in one new clip. Count prior observations separately, with a second tally after merging prior endpoint pairs within 35 ms.

For the two earlier local bands, [the first result](hdsdr-first-copy.json) compares all eligible training observations with the initial HDSDR catalog and the independent primary and intermittent supplement, after the [two blind audit exclusions](withhold-extra.json). Of 18,277 earlier keys, 16,027 have an endpoint match and 16,026 have identical Morse. Of 9,260 evaluated gaps, 9,150 agree. The 110 other gaps consist of 97 spaces in the earlier evidence alone and 13 in the new evidence alone. One earlier short two-mark observation conflicts with a three-mark reading. All 111 require separate inspection. Adjacent cuts can omit a pulse or leave insufficient spacing context.

With at least four marks in the earlier case, estimate its clock by the median duration of dots and dashes divided by their nominal lengths. Flag a case if the median absolute departure from that clock exceeds 10%. Among 513 keyed observations in this subset, just 319 reproduce exactly. At estimated speeds up to 10 WPM, 23 of 25 reproduce. Above 40 WPM, 1,103 of 1,262 reproduce. This is a different speed and stability estimator from the published per-clip measurements. In this sample the high-speed group is dominated by a particularly fast transmission. These comparisons condition on an older successful independent copy. They cannot estimate the number of completely unwitnessed transmissions or establish error rates under arbitrary fading and jitter.

```sh
python benchmarks/field5/copy_recall.py hdsdr hdsdr hdsdr-extra --withhold benchmarks/field5/withhold-extra.json --out hdsdr-first-copy.json
python benchmarks/field5/gap_review.py hdsdr WORK OUT hdsdr hdsdr-extra
```

Provide only `OUT/audio` to fresh reviewers. The [cutting code](gap_review.py) validates the original waveform hash, extracts up to four seconds of actual signal on each side of the disputed event, and places that event at the exact midpoint. It preserves the key and source clocks in separate coordinator files. For an intra-symbol event ask for the enclosing mark sequence. For a gap ask for a physical spacing decision and the two neighboring mark sequences.

## Incremental coherent drift pass

The [five-pass HDSDR result](hdsdr-recall.json) accounts for all 22,032 timed character observations at both 10 and 18 Hz tolerance. The 69,096 extra windows include all three previously outside 10 Hz. To reproduce, pass `--drift` with the same command, retaining the additional `WORK/hdsdr-drift` folder. This is evidence of earlier-station recall. It provides no universal sensitivity bound for unseen, rapidly wandering, or marginally keyed transmissions.

The [five-pass external result](external-recall.json) covers 24,756 of 24,767 earlier timed characters at 10 Hz tolerance and all 24,767 at 18 Hz. In this set the added 39,857 drift candidates left those totals unchanged. They can still cover transmissions missing from the previous transcripts. The older reference annotations determine this denominator, so real weak-signal completeness must also be checked by independent known-signal additions.
