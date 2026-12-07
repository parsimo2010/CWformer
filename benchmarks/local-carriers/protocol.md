# Additional carriers and passage-edge verification

The first local survey rendered three carriers per source-time interval. On the same two training portions, select the two highest-ranked remaining carriers successively, requiring at least 550 Hz separation from every previous selection in that interval. Retain the previous filter, gain, native sample grid and 60-second separation from the reserved tails. Keep both previous and additional participants in the same training partition. These examples are separate from the registered seven-candidate comparison.

The additional survey supplies 142 channel windows totaling 6,386.112 seconds on the 20 m recording, and 198 totaling 8,835.360 seconds on 40 m. Several stations share each source-time interval. The 4.228 hours measure total demodulated channel time across the two original training timelines. Each of two independent readers receives the same anonymous 8 kHz mono WAVs. Adjudicate literal patterns, pulse boundaries, spacing and uncertain material with the existing rules. When combining earlier and additional receiver settings, check overlapping source-frequency marks across both.

Rebuild the original two training surveys using the original commands, then run the following in PowerShell. The original training survey hashes are `2419fdc11671b5df0d765987494f035bff5823cbe7adc65a393a1f2d9f70f588` and `5a96d8340314b10f98afd5afee7d6648a035c8c99ae5bffe08b99c79af73bf5d` for 20 m and 40 m respectively. [Original surveys](../receiver-views/train-and-score.md)

```powershell
foreach ($band in 'new-20m', 'new-40m') {
    $surveyPath = "runs/$band/train/survey.json"
    $survey = Get-Content $surveyPath -Raw | ConvertFrom-Json
    $capture = Join-Path "$env:USERPROFILE/Documents/HDSDR" $survey.filename
    python benchmarks/receiver-views/survey_new_captures.py --split train --capture $capture --source-sha256 $survey.source --additional-training-from $surveyPath --out "runs/local-carriers/$band"
}
```

On the development-selected continuous-context network, 101 of 115 inserted keyed symbols in the new 20 m validation audio fell outside the span of paired characters in the minimum-edit alignment. The network also made 11 keyed substitutions. Its official display score on that recording was 177 edits over 1,645 characters. On the new 40 m validation audio, 25 of 26 keyed insertions fell outside the paired span. An aligned extra symbol can come from a partial neighboring character, interference, decoder error, or additional complete Morse inside the crop. These counts use the decoder for an error analysis on development audio alone. [Development diagnostic](development-errors.json)

Independently re-read the complete audio of short and long scored passages, including their leading and trailing margins. For each development source select eight keyed passages with up to three keyed symbols and eight longer passages. For each of the eleven final sources select two in each group. In each group take the first passages when ordered by the SHA-256 of the case ID with the fixed salt in the preparation script, taking all available when a group is smaller. The 71 resulting excerpts are frozen before any receiver score on either final corpus. The reader receives only anonymous PCM, works from the constituent marks, and records partial and uncertain edges separately from complete keyed symbols. Compare the independent reading with the existing references after it is frozen. Preserve the original corpora, all original scores, and the denominator of this audit. [Preparation](edge_audit.py) · [Selected excerpts and original identities](edge-cases.json)
