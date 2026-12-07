# Acoustic development results

Each entry is the number of edits on the same reference characters, including spaces. The two local columns use time-reserved tails with a 60-second guard. IARU is a different contest from every training contest. The two Italian development dates are disjoint from all sixteen conversation training dates. RF uses time-aligned original receiver captures from development parents under eight receiver conditions. [Capture provenance](../greedy-field/captures.json) · [Receiver selection](../receiver-views/workstation/selection.json) · [Conversation selection](../continuous-field/workstation/selection.json)

| Single acoustic network | Natural / 4,537 | Stress / 1,689 | RF / 4,368 | Local 20 m / 1,645 | Local 40 m / 2,565 | IARU / 522 | Two Italian dates / 842 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Released v3 single | 224 | 366 | 2,140 | 262 | 122 | 114 | 145 |
| Retained wide receiver | 206 | 351 | 589 | 226 | 119 | 113 | 142 |
| Wide receiver adapted with both local recordings | 207 | 338 | 552 | 199 | 118 | 78 | — |
| Wide receiver adapted with contest receptions | 194 | 376 | 542 | 221 | 108 | 34 | 155 |
| Reviewed crops, 4,500 updates | 210 | 349 | 601 | 237 | 116 | 42 | 135 |
| Genuine preceding receiver audio, 4,500 updates | 214 | 338 | 649 | 177 | 112 | 47 | 136 |
| Preceding audio and explicit mark guidance, 4,500 updates | 220 | 339 | 654 | 187 | 108 | 47 | 139 |

The additional receiver bandwidth had its largest measured effect on RF, where moving a carrier into a neighboring band was part of the test. Training with the local captures lowered the error count on both reserved tails. Training with other contest receptions reduced IARU errors from 113 to 34 and raised stress errors from 351 to 376. The 23-candidate receiver comparison selected the locally adapted checkpoint. Including IARU in the registered five-finalist comparison selected the contest-adapted checkpoint.

The three conversation arms used the same 4,500 update indices and examples. Each made 2,290 reviewed updates, 1,106 original field updates, 531 synthetic updates and 573 hybrid updates. With genuine preceding audio, the network made 60 fewer local 20 m edits than the crop control at 4,500 updates. Its update-1,500, 3,000 and 4,500 development objectives were 0.115260, 0.110396 and 0.110107. The crop control reached 0.110399 and the mark-guided arm reached 0.111415 at 4,500. The registered rule retained the 4,500-update context model. The final comparison includes that checkpoint as the incumbent. [Comparison and tie breaks](protocol.md)

These are development observations from one seed per matched conversation arm. The release comparison uses independent recordings and the historical 20 m regression. [First full 20 m result](../greedy-field/first-comparison.md) · [Architecture and augmentation choices](../receiver-views/design-review.md)
