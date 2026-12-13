# Refinement after the first inventory study

The [matched study](matched-results.md) improved weak-signal copy and attenuation tolerance together. At 9,000 updates of the first complete [inventory schedule](inventory.md), the natural development set improved from 188 to 174 edits, the receiver views from 469 to 420, and the two re-surveyed tails from 843 to 618. The original stress and earlier local 40 m clips worsened from 311 to 345 and from 111 to 130. Compare further training from that snapshot, retaining every scored network as a candidate under the [development rule](protocol.md). No final-test predictions enter these choices.

## Controlled continuations

Start each comparison from the same 9,000-update EMA with SHA-256 `0c00deb2a0a98f2888efd45210c97ddca5b79fd37c6481c8e6dcd23cd58dcc97`. Use the six [reviewed groups](post-review.md) through the coherent additions, the cumulative 81 [exclusions](withhold-deep.json), the [balanced mixture](coverage.md) and the same seed. Restart AdamW and the learning rate schedule. Score both snapshots. Start with these comparisons, using development evidence to prioritize or extend them.

| Run | Change relative to the balanced control | Motivation |
| --- | --- | --- |
| balanced1 | None | Estimate recovery from changing the mix |
| edges1 | Partial outer keys 0.38, receiver noise 0.35 and spacing weight 0.10 | Check spurious insertions at [crop boundaries](edges.md) |
| timing1 | [Time changes](tempo.md) 0.42, receiver noise 0.35 and spacing weight 0.10 | Preserve the real key sequence and increase irregularity |
| carrier1 | timing1 plus [carrier supervision](objectives.md) weight 0.06 | Encourage sensitivity to weak pulses |
| handoff1 | timing1 plus [sender switches](switches.md) at rate 0.5 | Challenge state carried across senders |

The table specifies training options, with probabilities conditional on eligible examples. The comparison with the control tests each whole recipe. Only compare carrier and handoff effects against timing1 to isolate those additions. An experiment with a small nonzero edit-risk term can use an otherwise identical zero-risk comparison. Document any further extensions separately.

Run the control from the repository root with the [prepared caches](post-review.md). Add the corresponding flags to compare variants, changing the output directory. Keep a single identical model interface and greedy decoder throughout.

```sh
python -m neural_decoder.train_field5 --init runs/field5/trials/inventory1/ema-9000.pt --arm balanced --out runs/field5/trials/balanced1 --seed 785492 --lr 0.000005 --withhold benchmarks/field5/withhold-deep.json --frame-budget 4096 --save-every 1500 --surveys runs/field5/hdsdr runs/field5/historical runs/field5/hdsdr-extra runs/field5/hdsdr-sweeps runs/field5/historical-sweeps runs/field5/hdsdr-deep --bank runs/field5/refine-bank --preload-intervals runs/field5/interval-bank --preload-donors runs/field5/donor-bank --steps 3000 --quiet-control --prefetch --preload-pcm
python -m neural_decoder.select_field5 --tails runs/field5/hdsdr --checkpoints runs/field5/trials/balanced1/ema-1500.pt runs/field5/trials/balanced1/ema-3000.pt
```

Keep the same development sets, including the two original re-surveyed tails. Use later approved training data in additional runs, preserving all previous exclusions. Rebuild the PCM bank on changes to the training manifest. Report actual coverage separately from the lineage of the final choice.
