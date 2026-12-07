# First single-network field comparison

The twelve-trial selection chose the self-conditioned CTC model at update 2,000. The selected package used one acoustic network, two workstation CPU threads, 120 ms input chunks and 160 ms of quiet startup applied once per physical stream. Its natural development error count fell from 224 to 205 over 4,537 characters. Development stress errors fell from 366 to 355 over 1,689 characters. [Selection table](workstation/selection.json) · [Frozen archive configuration](workstation/archive-lock.json)

| Evaluation | Edits / display characters | CER | Single-stream RTF |
| --- | ---: | ---: | ---: |
| Three independent archival receptions | 286 / 619 | 46.20% | 0.279 |
| Published 20 m recording | 1,031 / 8,998 | 11.46% | 0.380 |
| Released single network on the same 20 m recording | 943 / 8,998 | 10.48% | See matched baseline |

The archival paced replay timed 266 of 484 reference keyed characters. Median latency was 263 ms and p95 was 370 ms. Another 27 correct characters appeared only at EOF, 156 were deleted, 34 were substituted and one aligned emission preceded its reference character. All four incoming three-character prefixes contained an error. The receiver made 207 deletions, 36 insertions and 43 substitutions on the display transcript including spaces. The unpaced and paced copies were identical. [Paced archive](workstation/first-archive-paced.json) · [Unpaced archive](workstation/first-archive-unpaced.json)

On the historical 20 m recording, 118 clips improved, 162 regressed and 894 had the same edit count as the released model. The net increase was 88 edits, including 52 additional edits when spaces were removed from both transcripts. The selected model made 269 edits on clips where spacing alone differed, compared with 244 for the released single network. These measurements were collected while subsequent training or development jobs were active on the workstation. Anonymized archival references and the frozen model hashes preceded the first score. [Historical replay](workstation/first-20m-unpaced.json) · [Paired per-condition comparison](workstation/first-20m-comparison.json) · [Matched baseline](workstation/released-greedy-baseline.json)
