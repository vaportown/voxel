# How much does a tiny melody model learn?

In the [first sweep](https://github.com/vaportown/voxel/actions/runs/51179316076), a rule that copied what followed a repeated phrase matched 31.0% of the next notes on four test tunes. The neural model selected on validation matched 20.7%. The sample is small enough that a single melody can change the ranking.

Open the **Check** workflow summary on a pull request and download the `melody` artifact within seven days. To reproduce the sweep in a Python 3.11 environment with Node.js 22, run these commands from the repository root.

```sh
python -m pip install numpy==1.26.4
OPENBLAS_NUM_THREADS=1 python -m training.melody.sweep /tmp/voxel-melody
node training/melody/listen.mjs /tmp/voxel-melody
```

## Compare representations at a fixed size

[Sixteen hand-entered excerpts](tunes.json) use major scale degrees and approximate durations. Train on eight tunes in C and F. Select on four different tunes in D, E flat, and G. Reserve four more tunes in those same three keys for testing. The earlier pilot tunes all belong to training.

Each model predicts a change of up to seven scale steps in either direction. All receive the tonic. Compare absolute pitches, intervals, and scale degrees for the same last three notes. The remaining variants extend scale degrees with optional features. Harmony estimates how well those notes fit three triads. Rhythm uses the last duration and position in a four-beat cycle from the first note. Motif searches the entire prefix for a previous occurrence of the last one to four notes and supplies the length and next step. Combined uses all three additions. Rhythm and motif provide extra evidence. Unused inputs are zero, so parameter counts include inactive weights.

[sweep.py](sweep.py) tries each proposal at 99, 995, 9,983, and 99,975 parameters. Each size uses the same three initializations across proposals and 60 full-batch Adam updates. These are validation curves for a fixed training recipe and 183 distinct note positions. Larger networks may need different training. Rank by mean exact accuracy across tunes, then smaller mean absolute pitch error, then fewer parameters. Select a rule separately among repeating, continuing the last step, copying after a pair, and copying after the longest matching suffix.

Read `sweep.json` for individual tunes, seeds, and matched comparisons at the selected size. Each scored prediction gets the correct prefix. Average the keys and seeds within each tune. A learned model beats the selected rule only if it improves exact accuracy both overall and on changed pitches without increasing mean semitone error. Repeated transpositions contribute no new tunes. A different winner in the test table is exploratory.

The export `selected.npz` holds the first seed's weights. The separate `copy.f32` contains 30 programmed float32 coefficients. Given a motif step x, the layer scores each candidate k by 2kx − k². Maximizing the score recovers x. The prefix search and its memory account for the musical behavior. Python checks each prefix after export and Node checks all 15 steps.

## Hear the same edit twice

The exported model continues three pitches for nine steps on an eighth-note grid in D. Compare the first continuation in `timing-90-straight-voice.wav` and `timing-90-edited-voice.wav`, then try the keys and the 150 BPM versions. Both renderers share the offbeats, downbeats, and pitches. The keys start at the singer's vowel targets, which allows consonants to begin earlier.

Two synthetic bars at 120 BPM supply four offbeat fractions. [The fixture](performance.mjs) preserves that pattern with jitter at both test tempos. `timing.json` measures target error against straight time, fixed milliseconds, and one global swing ratio. This tests the timing calculation. Naturalness and human timing transfer need separate listening and performance data.

## Earlier three-note pilot

Run the CPU experiment with Node.js 22. The Check workflow uploads the same files as the `melody` artifact.

```sh
node training/melody/run.mjs /tmp/voxel-melody
```

Compare absolute MIDI pitches with semitone offsets from the last heard note. For example, the training case `60 64 67 → 65` becomes `-7 -3 0 → -2`. The offset encoding makes transposition automatic. The question is how much that helps when several continuations fit the same three notes.

Each encoding gets a nearest-neighbor lookup and a neural network with 199 weights and biases (796 bytes). Both networks start from the same weights and see the same shuffled examples for 150 epochs. The lookup stores four signed bytes per case. A baseline repeats the last note.

[The fixture](run.mjs) uses four tunes in C and F for training. Test on the same tunes in D, E flat, and G, then on three other tunes in both sets of keys. The tunes are short, hand-entered excerpts. Transpositions reuse the same musical decisions. Treat this as a small experiment with one initialization.

Read `results.json` for exact next-note counts and mean absolute error in semitones. Each prediction gets three correct preceding notes. The WAVs use a different test. After three starting notes, each model hears its own predictions for nine steps. Compare each sequence on a decaying sine and the Voxel singer. A match to a written tune measures recall of its continuation. Musical preference needs a listener.

The artifact includes lookup rows (`.i8`) and neural weights (`.f32`, little-endian on the Linux runner). Load the latter into the matching network's `weights` with `Float32Array.set`. Model sizes exclude the inference code and renderer.
