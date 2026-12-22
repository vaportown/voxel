# Predict one note from three

Run the CPU experiment with Node.js 22. The Check workflow uploads the same files as the `melody` artifact.

```sh
node training/melody/run.mjs /tmp/voxel-melody
```

Compare absolute MIDI pitches with semitone offsets from the last heard note. For example, the training case `60 64 67 → 65` becomes `-7 -3 0 → -2`. The offset encoding makes transposition automatic. The question is how much that helps when several continuations fit the same three notes.

Each encoding gets a nearest-neighbor lookup and a neural network with 199 weights and biases (796 bytes). Both networks start from the same weights and see the same shuffled examples for 150 epochs. The lookup stores four signed bytes per case. A baseline repeats the last note.

[The fixture](run.mjs) uses four tunes in C and F for training. Test on the same tunes in D, E flat, and G, then on three other tunes in both sets of keys. The tunes are short, hand-entered excerpts. Transpositions reuse the same musical decisions. Treat this as a small experiment with one initialization.

Read `results.json` for exact next-note counts and mean absolute error in semitones. Each prediction gets three correct preceding notes. The WAVs use a different test. After three starting notes, each model hears its own predictions for nine steps. Compare each sequence on a decaying sine and the Voxel singer. A match to a written tune measures recall of its continuation. Musical preference needs a listener.

The artifact includes lookup rows (`.i8`) and neural weights (`.f32`, little-endian on the Linux runner). Load the latter into the matching network's `weights` with `Float32Array.set`. Model sizes exclude the inference code and renderer.
