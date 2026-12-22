# Fit a filter for sung vowels

Listen with **Held-out lyrics** and change **Learned vowel filter** from 0 to 1. The recording in the build artifact plays the original first, leaves one second of silence, and plays the same score with the learned filter. Both takes use the same seed and match overall RMS. The slider uses the current level during playback.

## Training data

[The corpus](corpus.json) contains 18 short phrases written for this experiment. Each syllable has a Voxel pronunciation and a separate British English pronunciation for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M/tree/f3ff3571791e39611d31c381e3a41a3af07b4987). The transcription is approximate. For example, the UK vowel in “turn” maps to Voxel’s rhotic vowel.

1. Synthesize each phrase once with Kokoro’s bf_emma at speed 0.83. Match the predicted token durations to vowel spans using a three-frame offset. These are [estimated boundaries](https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py), so short vowels can include part of a neighbour.
2. Sing the same syllables in Voxel at G3, D4, and A4, 550 ms per note. Keep the score in charge of the pitches. Compare the two vowels using three Hann windows per span, 20 overlapping bands below 8 kHz, and log power with mean level removed.
3. Fit ridge regression to the difference in dB on 89 word occurrences in 15 phrases. The inputs are the vowel nucleus, nearest onset and coda consonants, pitch, and a constant. Repeated pitches share one speech reference per word occurrence. Compare with a second fit using only the constant, which gives every syllable the same EQ.
4. Clip predicted band adjustments to ±9 dB and reconstruct a 40-tap filter via the real cepstrum. The clip applies to band targets. The final filter response can differ. Smooth the mix at phone transitions and compensate for level changes. Score audio from [the same JavaScript renderer](../singer.mjs) used during playback.

## Reproduce the experiment

Run the [manual workflow](../.github/workflows/envelope.yml) on a public repository or use a CPU environment with Python 3.11, Node 22, curl, and a fresh virtual environment. Only training needs Python and the teacher assets. The workflow exports coefficients, metrics, and a synthetic Voxel comparison. It discards the teacher audio and weights.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r training/requirements.txt
work=$(mktemp -d)
python training/teacher.py "$work"
python training/fit.py "$work"
node training/listen.mjs "$work"
cat "$work/metrics.json"
```

The [teacher script](teacher.py) checks the config, model weights, and voice file against pinned SHA-256 digests. Kokoro’s original weights remain under their [own license](https://huggingface.co/hexgrad/Kokoro-82M). Runtime playback loads none of those files. To audition a new fit without replacing the bundled profile, pass the parsed `envelope.json` object as the `envelope` option to `render` or `new Singer`. To install a reviewed profile, write a module that exports that JSON object as the default export in [profile.mjs](../profile.mjs) and run `node --test`.

## How to read the comparison

The test set holds out 16 words in three phrases. It shares no words, Voxel IPA strings, or Kokoro pronunciation strings with training. Each word appears at the same three pitches used for training, giving 48 comparisons. The metric is mean absolute error in dB across the 20 centered bands. Lower values mean closer agreement with the speech reference. The listening example uses a separate melody.

[The pilot build](https://github.com/vaportown/voxel/actions/runs/51170582865) produced a 9,441-byte JSON profile with 1,060 learned numbers.

| Test pitch | Original | Shared EQ | Learned vowel filter |
| --- | ---: | ---: | ---: |
| G3 | 6.90 | 4.47 | 3.49 |
| D4 | 6.63 | 4.32 | 3.49 |
| A4 | 6.31 | 4.26 | 3.55 |
| Mean | 6.61 | 4.35 | 3.51 |

The shared curve accounts for most of the difference. The full model reduced the remaining average error by 19%. The comparison cannot establish naturalness, intelligibility, or generalization to other singers or registers. Test with listeners who have not seen the lyrics before making the filter a default. Consonant timing and fricative noise need a separate experiment.
