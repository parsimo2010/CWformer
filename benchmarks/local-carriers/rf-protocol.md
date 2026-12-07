# Reserved receiving stations

Three additional events have public original quadrature recordings. Reserve the complete event date at each station, including other files in the series, from training and model selection. The original five contest/club dates, six conversation dates, first archive and historical 20 m reports retain their original denominators. The new recordings permit another prospective measurement if development produces a further acoustic candidate. Do not choose a model using any of these recordings. [Registered station list and URLs](rf-sessions.json)

- DK3QN recorded a 40 m CW contest on September 13, 2009 at 20:25 UTC with a crystal-controlled SDR. Use the entire published CW file. [Original receiver notes](https://www.dk3qn.com/wfSDRwav.htm)
- PE0FKO published a 40 m recording and a series of 160 m recordings. Use the May 24, 2008 05:00 UTC file. [Receiver and recording software](https://pe0fko.nl/IQRec/) · [Original file index](https://iqdata.pe0fko.nl/IQData/)
- KC2LRC recorded the lower 20 m band during the August 21, 2017 HamSCI observing campaign. Use its 17:00 UTC file, centered at 14.091 MHz. Translate the subband centered at 14.035 MHz to baseband for the carrier survey. The publisher supplies the MD5 of the complete original file. [Zenodo dataset](https://zenodo.org/records/858422)

Use the full file up to 180 seconds. On longer files take two 90-second streams centered at one-quarter and three-quarters of the source duration. Choose the operating frequency using the same physical keying-cadence survey as the local training captures. Fit the first 45 seconds of each stream, selecting the strongest, a median-ranked carrier and an adjacent-interference or lower-ranked carrier. Hold the tuning frequency constant through the remainder of that stream. Keep every selected window and the complete candidate list. Count each physical mark once if two simultaneous settings receive it.

Demodulate each fixed setting to mono 48 kHz receiver audio with the same 450 Hz filter and 700 Hz BFO as the local survey. Preserve the native clock and I/Q bounds. Give each independent reader only the 8 kHz review copies. Obtain literal text, physical mark ends, uncertainties, word divisions and sender switches. For incomplete passages, explicitly measure padding on both sides against the physical keying before freezing any character reference. Keep continuous full-window replay with state through every sender transition, including the space between separately verified passages. Report copy on verified intervals, the duration/transcript coverage of each original, any unresolvable windows and the whole-corpus result. Each original has one vote in session uncertainty estimates, regardless of how many receivers were tuned to it.

These are RF-only captures made by observing receivers. Measure audio-to-text deployment starting at the 48 kHz demodulated stream. Any separately timed I/Q tuning work must identify its own input, compute and rate.

```powershell
python benchmarks/local-carriers/rf_holdout.py
```
