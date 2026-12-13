# Measured spacing after varying the word clock

Repeat the [13-group audit](full-audio.md) over the identical 4,000 simulation seeds with [full-length word variation](word-pauses.md). The [measurements](full-pauses-synthesis.json) cover 43,443 complete keyed symbols with 9,666 internal word gaps. Compare with 44,293 symbols in the original synthesis. The fixed 6.69 seconds accommodates 1.9% fewer symbols when more time goes to pauses. Sender eligibility, noise recordings and seeds were unchanged.

| Measure | Recorded | Initial synthetic | Vary word clock |
| --- | ---: | ---: | ---: |
| Examples with measurable word jitter | 8,926 | 1,740 | 1,694 |
| Median word jitter, % | 5.0 | 2.2 | 9.5 |
| 95th percentile word jitter, % | 31.6 | 21.5 | 30.2 |
| Median word gap in units of seven dots | 1.007 | 1.021 | 1.127 |
| 95th percentile word gap | 2.148 | 1.978 | 2.143 |
| Median letter jitter, % | 1.3 | 5.3 | 5.1 |
| Median speed, WPM | 27.3 | 28.2 | 28.1 |
| Median SNR in 250 Hz, dB | 9.9 | 7.6 | 7.6 |
| Median element jitter, % | 2.4 | 4.8 | 4.8 |
| 95th percentile mark level span, dB | 10.4 | 14.4 | 14.5 |

The changed acoustic clock raises typical word variation and brings the upper tails close to those observed in the recordings. The measured 95th percentiles for both spacing and its jitter remain slightly below the field values. The comparison is conditional on passages with multiple word gaps and may shift with excerpt length. Use the training comparison for the decision on whether this helps decoding.
