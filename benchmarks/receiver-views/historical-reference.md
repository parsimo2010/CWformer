# Independent read of the published 20 m reference

All 1,174 original cropped WAVs were renamed by hash before two independent acoustic readers reviewed their keyed marks, pitches and gaps. Both reads were fixed before comparison with the published transcript and character ends. The historical regression continues to use all 8,998 published display characters including spaces. Its reference has 7,004 keyed characters.

The readers jointly confirmed 6,403 keyed characters. Matching by time alone within 35 ms paired 6,387 of their measured ends with historical ends. The symbol agreed for 6,372 pairs. The median absolute change in mark end was 1.125 ms and the 95th percentile was 6.125 ms. In 4,310 consecutive, comparable within-passage boundaries, both sources agreed on spacing at 4,205. There were 96 spaces unique to the published transcript and nine unique to the independent read. Short outer margins often cut off the context needed to verify the first or last group. These counts describe the comparable subset, and give no basis for assigning a corrected score to the remaining material. [Summary](workstation/historical-reference-audit.json) · [Frozen blind reads](historical-reads.json.gz)

To reproduce, first rebuild the published reference as described in the field protocol. Run the commands below from the repository root. The second command writes a per-clip audit with disputed labels, character ends, coverage and source identities.

```powershell
python benchmarks/receiver-views/historical_audit.py
python benchmarks/receiver-views/historical_audit.py --reads benchmarks/receiver-views/historical-reads.json.gz
```
