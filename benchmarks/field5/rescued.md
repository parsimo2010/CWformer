# Previously unscored passages from the published 20 m test recording

After model choice, startup and the training lock are frozen, compare the released v4 and selected standalone receivers on every additional test clip from the first [historical review](https://github.com/parsimo2010/MorseDecode/tree/1012bfb/benchmarks/cw/review/dec12/accepted). The complete historical archive pack has catalog SHA-256 `7ec6788cb08b3137f03cf0895e9ffaf0b5ad1b6f6082000ca67478ba585f1f45`. Use the 592 test passages, 2,186 display characters and 12,062,286 signed 8 kHz samples. These short covarying passages are from the same recording as the 1,174 published test cases. This is a regression diagnostic with a **different** denominator. It contributes to neither development selection nor the independent session test. Future re-readings of the recording are separate data.

```sh
python benchmarks/field5/rescued.py
```

Verify every crop against its original hash and sample count. Replay all of each crop online at 120 ms per block, unpaced on two CPU threads, once per package using its frozen single-stream initialization. Preserve literal spacing and normal display expansion of procedural signs. Report character edit rate including spaces, edit rate after removing spaces from both copies, exact clips and paired clips improved, unchanged or worse. Conditions overlap and depend on original field measurements. They include SNR at most 5 dB, SNR at most 0 dB, keying speed at most 10 WPM, over 45 and over 50 WPM, and element jitter over 10% whenever supported. Do not infer coverage of the underlying RF population from these clips. All require a successful prior blind reading. Missing strata are unmeasured.
