# Independent off-air replication

Five original receptions from 2018, 2022, 2023 and 2024 are identifiable by recording, event and SHA-256. K5ZD made three contest recordings and G6NHU recorded two contacts. Each event is distinct from the local training, validation, interference and noise captures and from the original three-session archive. The split unit is the original event. The six contest windows use the left channel. Both operators' transmit monitor tones occur alongside received signals. The five sessions represent two recording stations.

Two blinded readers inspected all 572.7505 seconds. The fixed references contain 96 disjoint intervals covering 476.4283 seconds, with 992 literal characters including spaces and 807 keyed symbols. Of the keyed symbols, 450 were received from other stations and 357 were locally monitored sidetone. Ten negative intervals count insertions. Agreed keyed text remains eligible even inside a disputed passage when both readers resolve the individual Morse pattern and its edges. The raw independent readings and exclusion ledger retain uncertainty and the full sampling frame.

The ledger identifies 55 continuous switches for which both readers witnessed the outgoing final mark, the incoming first mark and the same first three incoming symbols. A change of noise floor or sender timing can establish a switch at the same pitch. Accept at most 35 ms difference in each character endpoint and 45 ms at each constituent mark. Bridge the original audio across a confirmed two-reader transition. Split around unresolved keying. No handoff triggers a receiver reset. Preserve full original time across scored gaps. Both readers independently noted overlapping signals. Measure the signed level difference on the identified carrier pair with the archive's narrow envelope statistic. Eighteen intervals contain verified foreground copy during interference measured at 4–14 dB below the foreground. Other tagged passages include weak signals, fading and irregular timing.

Rebuild the references with the following commands. The native audio stays with its publisher. Source URLs, sampling choices, hashes and public event dates are in the source manifest.

```powershell
python benchmarks/receiver-views/prepare_replication.py --out runs/receiver-views/replication
python benchmarks/receiver-views/reference.py --root runs/receiver-views/replication --reads benchmarks/receiver-views/replication-reads.json.gz --out runs/receiver-views/replication-check.json
```

The final reference manifest SHA-256 is `a7fd63c2cf927d62ca95186902fd9a06c4d1ce4baa0bb0abc846f0d38772dd5f`. These references and selection rules were committed before any candidate prediction on these five recordings.


A native-frame check before scoring found one 8 kHz review ending three 44.1 kHz frames beyond the original MP3. The updated lock caps its trailing padding at native EOF. Commit b4edf6a records the same keyed marks, literal copy, handoffs and source files.
