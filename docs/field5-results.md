# CWformer v0.5.0 field results

CWformer v0.5.0 reduced natural validation character error from **4.72% to 3.75%**. That is **0.97 percentage points** or **20.6% fewer errors** than v0.4.0 on the same 4,537 display characters. It copied 305 of 362 clips exactly, up from 289. Validation informed model selection.

On the reused received-only test it reduced errors from 64 to 43, a **32.8% reduction**. On the three previously unscored RF recordings, the new receiver made 49 errors, compared with 194 for v0.4.0 and 79 for MorseDecode.

[Download weights, standalone receiver and evidence](https://github.com/parsimo2010/CWformer/releases/tag/v0.5.0) · [Run the receiver](../README.md) · [Training and reproduction](../benchmarks/field5/README.md) · [Previous release](field-greedy-results.md)

## Matched streaming copy

Cells show verified-CW micro-CER and display edits in parentheses. Lower is better. Each receiver heard the same intervals. The received-only test overlaps the conversation and contest sets. Some development rows share source material. The historical 20 m capture had informed earlier development. Do not pool rows.

| Benchmark | CW / all clips | Chars | MorseDecode | v0.4.0 | v0.5.0 |
|---|---:|---:|---:|---:|---:|
| Natural validation | 362/362 | 4,537 | 3.99% (181) | 4.72% (214) | 3.75% (170) |
| Reused received-only test | 155/165 | 942 | 10.72% (101) | 6.79% (64) | 4.56% (43) |
| Fresh RF test | 322/322 | 1,529 | 5.17% (79) | 12.69% (194) | 3.20% (49) |
| Six conversation dates | 298/298 | 1,503 | 17.90% (269) | 3.79% (57) | 3.53% (53) |
| Five contest and club dates | 86/96 | 992 | 22.28% (221) | 31.35% (311) | 7.86% (78) |
| Earlier archive | 62/63 | 619 | 109.21% (676) | 30.69% (190) | 25.85% (160) |
| Historical 20 m | 1,174/1,174 | 8,998 | 13.54% (1,218) | 9.71% (874) | 7.85% (706) |
| Development stress | 192/192 | 1,689 | 36.41% (615) | 20.01% (338) | 20.19% (341) |
| Development RF | 768/768 | 4,368 | 57.12% (2,495) | 14.86% (649) | 9.62% (420) |
| Development 20 m | 363/369 | 1,645 | 15.74% (259) | 6.14% (101) | 6.38% (105) |
| Development 40 m | 689/873 | 2,565 | 8.89% (228) | 3.74% (96) | 3.24% (83) |
| Reserved 20 m tail | 1,238/1,238 | 8,148 | 11.34% (924) | 6.92% (564) | 3.03% (247) |
| Reserved 40 m tail | 1,612/1,612 | 9,996 | 15.88% (1,587) | 9.11% (911) | 3.93% (393) |
| Validation at −36 dB | 362/362 | 4,537 | 3.99% (181) | 17.24% (782) | 4.69% (213) |
| December 5 development | 37/37 | 361 | 9.42% (34) | 5.82% (21) | 3.05% (11) |
| Club development | 80/80 | 522 | 60.92% (318) | 8.05% (42) | 6.51% (34) |
| January 2024 development | 162/162 | 490 | 38.98% (191) | 19.80% (97) | 18.98% (93) |
| February 2025 development | 55/55 | 352 | 13.35% (47) | 9.66% (34) | 7.95% (28) |

Insertions can take CER above 100%, as on the earlier archive. The [paired edit table](../benchmarks/field5/workstation/receiver-results.md) includes all original scores, coverage and supported edges. The [machine-readable results](../benchmarks/field5/workstation/receiver-results.json) identify the exact inputs and adjustments. The older published v4 result used the original rule. On the reused test strict errors in MorseDecode / v4 / v5 order are 114 / 66 / 45. The numbers after the amendment are 101 / 64 / 43. The reference still has 942 characters. For RF all references qualify and the original scores stand. Resampling the three RF sessions gives a descriptive 95% interval of 2.44% to 3.84% for v5. Three sessions give limited information about unseen conditions.

The CW-only rule omits unverified or empty references. An independently timed partial character can excuse one extra keyed token at that edge if the next complete symbol matches. Complete references and interior insertions still count. The paired files retain the previous strict scores. Evidence requires independently witnessed keying for at least 14 ms on both sides of the cut, within 24 Hz, and a gap of at least 35 ms to the nearest complete reference mark. A quiet flag alone is insufficient. Each waived token must explain a full insertion in a minimum-edit alignment. The adjacent space can go with that token. Ambiguous or missing evidence gets no waiver. Cached text has no token timestamps, so repeated symbols can still have tied alignments.

Across the twelve development cohorts, 5,920 of 6,110 entries qualified and 110 cut edges had evidence. Among the five test rows before counting the received-only subset, eleven cases were excluded and one edge qualified.

| Cohort with adjustment evidence | Extra output on excluded cases | Waived tokens | Waived edits |
|---|---:|---:|---:|
| Reused received-only test | 13 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| Five contest and club dates | 13 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| Earlier archive | 267 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Development 20 m | 31 / 1 / 40 | 70 / 61 / 69 | 89 / 75 / 87 |
| Development 40 m | 143 / 5 / 33 | 11 / 9 / 11 | 12 / 11 / 14 |
| Club development | 0 / 0 / 0 | 3 / 4 / 3 | 4 / 5 / 4 |
| February 2025 development | 0 / 0 / 0 | 4 / 4 / 3 | 5 / 5 / 3 |

Values follow the same MorseDecode / v4 / v5 order. On 20 m development, the original scores were 177 edits for v4 and 232 for v5. The amendment leaves 101 and 105 respectively. The new receiver made three more errors on the development stress set and four more on the 20 m development set than v0.4.0. The 46 configured sender-switch streams also regressed from 216 to 221 edits and from 135 to 132 exact incoming triples out of 184. On six excluded 20 m development clips with empty references, v0.5.0 emitted 40 display characters and v0.4.0 emitted one.

## Timing and deployment

One FP32 acoustic network emits permanent text by greedy CTC in 120 ms input blocks. The Windows CPU used two threads. It measured **0.294 RTF and 349 ms paced p95** on the reused test and **0.270 RTF and 374 ms paced p95** on fresh RF. The latency distribution covers correct in-stream keys. Missed keys and output deferred to end of input are counted separately. Both test sets meet the workstation goals of less than 9% CER, RTF below one and p95 below 800 ms. RTF is processing time divided by audio duration. Source rate conversion, startup, streaming output and finalization are included. Timing retains quiet intervals. Paced and unpaced passage transcripts matched. The 20 m regression is unpaced only.

| Replay | RTF | p50 / p95 / p99 ms | Timed / keys | EOF only | Deleted / substituted | In stream within 800 ms |
|---|---:|---:|---:|---:|---:|---:|
| Reused v4 | 0.188 | 251 / 335 / 373 | 607/752 | 101 | 34 / 10 | 607 |
| Reused v5 | 0.294 | 264 / 349 / 392 | 620/752 | 114 | 11 / 7 | 620 |
| Fresh RF v5 | 0.270 | 260 / 374 / 433 | 1015/1354 | 297 | 14 / 28 | 1015 |
| Conversation v5 | 0.302 | 291 / 390 / 419 | 968/1238 | 245 | 10 / 15 | 968 |
| Contest and club v5 | 0.299 | 249 / 324 / 374 | 727/807 | 37 | 13 / 29 | 726 |
| Archive v5 | 0.275 | 279 / 380 / 421 | 384/484 | 29 | 7 / 64 | 381 |

The Windows 11 workstation used Python 3.12.10, CPU PyTorch 2.11.0, two compute threads, one interop thread and 160 ms of initial silence. Each decoder processed a single stream. Other benchmark processes and the dataset export ran concurrently. v5 was slower here than the original v4 measurement. The load conditions differed, so the difference cannot be attributed to the network alone. No MorseDecode latency comparison was measured. The [received-only ledger](../benchmarks/field5/workstation/received-results.json) gives 3,921 input blocks, 2 over 120 ms and 44.9 ms p95 block work. Including one cold model load gives 0.295 RTF.

The [same Raspberry Pi 5 CPU proxy as v4](field-greedy-results.md) scales processing by 3.795 and simulates a queue at real input arrival times. This projects **1.115 RTF and 823 ms p95** on the reused test. It is sensitive to workstation load, kernels, thermals and thread scaling. The estimate exceeds both real-time thresholds on the reused test. No Raspberry Pi was measured.

## Continuous operation

Each uninterrupted window has one initialization. The complete natural windows contain material outside the verified text. For these use time-matched keyed coverage and require the first three incoming symbols to match within 800 ms. A whole-window CER against partial text would penalize correct untranscribed copy. The passage table uses fresh starts. All 46 configured switch streams below have complete text and a whole-stream CER.

* On the received-only subset, 727/752 reference keys and 12/12 incoming triples matched in 14 uninterrupted windows. RTF was 0.224.
* On the five contest and club dates v5 copied 44/55 incoming triples, compared with 28/55 for v4. On the six conversation dates it copied 5/5 including cross-passage turns, compared with 5/5. These sets overlap the received-only subset.
* The [fresh RF recordings](../benchmarks/field5/workstation/rf-results.json) include no verified handoffs. In 15 continuous windows covering 1,366.72 seconds, 1,310 of 1,354 verified keys matched within 800 ms at 0.198 RTF. The four original Utah development switches gave 12 edits in 299 characters, with three of four exact incoming triples. A reset between senders raised this to four of four.
* Whole-stream CER on the configured switches went from 12.89% to 13.19%. The last column resets the decoder to diagnose the effect of prior audio. The released receiver retains state. Its largest prefix losses relative to a reset were on abrupt changes in pitch and speed.

| Configured switches | Characters | v4 edits | v5 edits | v4 exact | v5 exact | v5 after reset |
|---|---:|---:|---:|---:|---:|---:|
| all | 1676 | 216 | 221 | 135/184 | 132/184 | 160/184 |
| matched-pitch-speed | 234 | 9 | 10 | 32/32 | 32/32 | 32/32 |
| pitch-speed-jump | 233 | 27 | 43 | 15/32 | 12/32 | 28/32 |
| adjacent-keyed-station | 236 | 9 | 23 | 32/32 | 29/32 | 29/32 |
| field-RF-matched | 292 | 33 | 22 | 25/32 | 26/32 | 30/32 |
| field-RF-changed | 347 | 71 | 66 | 22/32 | 18/32 | 25/32 |
| recorded-operators-original | 167 | 33 | 27 | 5/12 | 8/12 | 8/12 |
| recorded-operators-shared-700-Hz | 167 | 34 | 30 | 4/12 | 7/12 | 8/12 |

## Difficult conditions

| Historical 20 m | Clips | v0.4.0 | v0.5.0 |
|---|---:|---:|---:|
| QRM tagged | 14 | 16.30% (15/92) | 16.30% (15/92) |
| element jitter >10% | 81 | 39.59% (173/437) | 30.21% (132/437) |
| snr 5-10 | 291 | 8.63% (189/2,189) | 6.99% (153/2,189) |
| snr ≤5 | 234 | 30.12% (435/1,444) | 24.86% (359/1,444) |
| snr >10 | 649 | 4.66% (250/5,365) | 3.62% (194/5,365) |
| wpm 20-35 | 445 | 5.31% (188/3,542) | 5.11% (181/3,542) |
| wpm 35-45 | 3 | 29.63% (8/27) | 18.52% (5/27) |
| wpm ≤20 | 726 | 12.49% (678/5,429) | 9.58% (520/5,429) |

The rows overlap. All 1,174 historical clips have verified CW with no qualifying cut edges. Among the three new RF recordings, the weak subset had 7 errors in 68 characters. The moderate-interference subset had 27 in 546. Both samples are small. The −36 dB check scales the whole signal and noise together. It measures level sensitivity while keeping SNR fixed. MorseDecode beat v5 on that check by 32 edits.

## Selection, provenance and limits

The [selection commit](https://github.com/parsimo2010/CWformer/commit/4db29385b5d46d5727bcd72e5ee6076e8235cfdd) froze the winner before the tests. On the [70-checkpoint comparison](../benchmarks/field5/final-comparison.md), 49 ranks changed under the [amendment](../benchmarks/field5/scoring.md). Both rules selected carrier1 at 1,500 updates. Selection used cached predictions on 12 development cohorts. The release comparison above uses incremental input, including the [MorseDecode JavaScript receiver](https://github.com/parsimo2010/MorseDecode/blob/400c306c516d6c2cddf7240fd78284812c3376fc/morse_decode/core/decoder.mjs) at its defaults. The selection formula used only development scores. Test history for previous releases makes the reused splits regression checks.

The receiver deploys 19,738,441 parameters with no language model or search. The [training history](../benchmarks/field5/README.md) describes real and simulated examples, the larger inventory trials and the cutoff. The selected model used an earlier six-pack training bank. Later additions remain available in the [frozen survey](https://github.com/parsimo2010/MorseDecode/tree/cw-survey-20261212/benchmarks/cw/review/dec12). Most new field text comes from signal-reader agreement. Its coverage and label quality can vary with signal difficulty. The optional synthetic matrix and additional recovered 20 m comparison were omitted at the cutoff.

Checkpoint SHA-256 is `25fd206ce7a5817a075396ae2c731dd690fd143d9ed701a3a767e0d57cae50ee`. The release includes the checksums, receiver, standalone checkpoint, paired tables and an evidence archive with the original scores, timing ledgers, development caches and references to the locked source files.
