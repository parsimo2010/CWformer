# Receiver comparison on streaming audio

Every receiver hears the same sample range of each case with a fresh start. Input advances in 120 ms blocks. The neural receivers use a single network with greedy CTC. The classic receiver uses its default JavaScript decoder.

Each cell shows verified-CW micro-CER followed by the number of display edits. Lower is better. The last column shows original edits in the same receiver order, retaining quiet examples and every insertion. The case column counts eligible passages over all passages. The evidence column counts supported crop edges. Raw-clock timing is reported separately.

## Development

| Set | Cases | Characters | Supported edges | MorseDecode | CWformer v0.4.0 | CWformer v0.5.0 | Original edits |
|---|---:|---:|---:|---:|---:|---:|---:|
| natural | 362/362 | 4537 | 0 | 3.99% (181) | 4.72% (214) | 3.75% (170) | 181 / 214 / 170 |
| stress | 192/192 | 1689 | 0 | 36.41% (615) | 20.01% (338) | 20.19% (341) | 615 / 338 / 341 |
| rf | 768/768 | 4368 | 0 | 57.12% (2495) | 14.86% (649) | 9.62% (420) | 2495 / 649 / 420 |
| dec5 | 37/37 | 361 | 0 | 9.42% (34) | 5.82% (21) | 3.05% (11) | 34 / 21 / 11 |
| new-20m | 363/369 | 1645 | 81 | 15.74% (259) | 6.14% (101) | 6.38% (105) | 379 / 177 / 232 |
| new-40m | 689/873 | 2565 | 19 | 8.89% (228) | 3.74% (96) | 3.24% (83) | 383 / 112 / 130 |
| club | 80/80 | 522 | 5 | 60.92% (318) | 8.05% (42) | 6.51% (34) | 322 / 47 / 38 |
| conversation-20240114 | 162/162 | 490 | 0 | 38.98% (191) | 19.80% (97) | 18.98% (93) | 191 / 97 / 93 |
| conversation-20250202 | 55/55 | 352 | 5 | 13.35% (47) | 9.66% (34) | 7.95% (28) | 52 / 39 / 31 |
| minus36 | 362/362 | 4537 | 0 | 3.99% (181) | 17.24% (782) | 4.69% (213) | 181 / 782 / 213 |
| tail20 | 1238/1238 | 8148 | 0 | 11.34% (924) | 6.92% (564) | 3.03% (247) | 924 / 564 / 247 |
| tail40 | 1612/1612 | 9996 | 0 | 15.88% (1587) | 9.11% (911) | 3.93% (393) | 1587 / 911 / 393 |

## Test

| Set | Cases | Characters | Supported edges | MorseDecode | CWformer v0.4.0 | CWformer v0.5.0 | Original edits |
|---|---:|---:|---:|---:|---:|---:|---:|
| confirmation | 298/298 | 1503 | 0 | 17.90% (269) | 3.79% (57) | 3.53% (53) | 269 / 57 / 53 |
| replication | 86/96 | 992 | 1 | 22.28% (221) | 31.35% (311) | 7.86% (78) | 234 / 313 / 80 |
| rf-holdout | 322/322 | 1529 | 0 | 5.17% (79) | 12.69% (194) | 3.20% (49) | 79 / 194 / 49 |
| archive | 62/63 | 619 | 0 | 109.21% (676) | 30.69% (190) | 25.85% (160) | 943 / 190 / 160 |
| published-20m | 1174/1174 | 8998 | 0 | 13.54% (1218) | 9.71% (874) | 7.85% (706) | 1218 / 874 / 706 |
| received-only | 155/165 | 942 | 1 | 10.72% (101) | 6.79% (64) | 4.56% (43) | 114 / 66 / 45 |

The received-only set is a subset of replication and confirmation. Natural validation, the 36 dB attenuation check and the two derived stress groups overlap. The reserved tails reuse some stations heard on the two earlier development recordings. Do not add rows to estimate independent coverage.

The 20 m result is a historical regression. The three fresh RF sources are the prospectively reserved test. Development scores from these streaming runs can differ from batched training selection scores. Only verified passages enter the revised CER. The paired JSON includes every exclusion and applied waiver.
