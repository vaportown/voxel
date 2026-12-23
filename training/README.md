# Train speech timing and vowel filters

Use [the manual workflow](../.github/workflows/envelope.yml) to reproduce each experiment. Choose `quality` for the rendering comparison, `contacts` for consonant transitions, `student` for training through a recognizer, `delivery` for pitch and timing, `clarity` for spectral contrast, `pairs` for the listening comparison, `song` for the singing model, `context` for consonants and sung lyrics, `trajectory` for the first speech spectrum, `variants` for direct weight comparisons, `conversation` for contextual timing and transcription, `speech` for durations and the spectral comparison, `singing` for VocalSet, `both` to run those two, or `envelope` for the original Kokoro filter. Public Linux jobs set the OpenMP, OpenBLAS, and MKL thread limits to one. The two [speech fine-tunes](#compare-vowel-control-and-consonant-clarity) use two PyTorch threads. The three `phase-fieldfit` workers each have a 16-minute timeout. The timeout is ten minutes per job for the other `phase` workers, `lab`, `lab-harmonics`, `research`, `research-classic`, `judge`, `adapt`, `heldout`, `phrases`, `quality`, `contacts`, `student`, `delivery`, `clarity`, `song`, and `context`, eight for `trajectory`, five for `conversation` and `pairs`, and three for the other runs. Tests on pushes do not train models.

## Choose a runner limit for speech evaluations

Set `runners` to 1, 2, 4, or 6 for a `phase` sweep. The default is six standard Ubuntu runners per dispatch. Use a smaller limit when other projects need capacity. Preview the job split locally or start a sweep on GitHub.

```sh
python3 training/sweep_plan.py phase-switch 4
gh workflow run envelope.yml -f model=phase-transfer -f runners=6
```

With four runners, `phase-switch` splits the voicing prompts across three workers and runs the range check on the fourth. With six, `phase-transfer` assigns three workers each to fresh speech and regression tests. The planner also splits prompt sets for `phase-articulate`, `phase-verify`, `phase-clarify`, `phase-combine`, `phase-evaluate`, and `phase-voice`. Each fit runs once. Submitting the same model, ref, and saved input IDs cancels its previous run, even if you change the runner limit. Different sweeps can overlap.

Planning has a six-minute timeout and prepares a cache of verified weights for split jobs. Each report job has three minutes to check all its parts, restore prompt order, and score the full set. Download the `research-phase-*` artifacts within one day. The `slice-phase-*` artifacts contain intermediate results.

## Test speech excitation and consonant contrasts

Run `phase-flow` to compare excitation settings and check the singing renderer, then use `phase-listen` for the pinned comparison. Reproduce the choice with `python3 training/flow_select.py path/to/research-phase-flow`. The selector uses only 48 retired prompts, rejects any increase in either recognizer's errors or a mean UTMOS loss above 0.03, and requires fewer total edits or at least 0.03 more UTMOS.

[Fourteen settings](https://github.com/vaportown/voxel/actions/runs/51369431538) varied glottal flow, inverse filtering, voiced constrictions, and aspiration. None qualified. The diagnostic combination `ft2` moved Wav2Vec2 and Whisper edits from 31 and 18 to 34 and 16. The 48 singing cases each matched the reference samples across five settings.

[Separate evaluation](https://github.com/vaportown/voxel/actions/runs/51370386470) used 48 new sentences with 289 words. Intervals for paired differences between the two Voxel settings included zero for both error rates and predicted quality. On the 96-sentence regression set, edits fell from 62 and 20 to 60 and 17.

| Voice | New Wav2Vec2 edits | New Whisper edits | Mean UTMOS | Individual choices out of 64 | Both correct out of 32 pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| sm2 | 56 | 29 | 2.875 | 50 | 18 |
| ft2 | 55 | 26 | 2.880 | 52 | 20 |
| Kokoro bf_emma | 24 | 9 | 4.307 | 64 | 32 |

For each recording in [the common-word test](listening.json), compare the CTC losses of two candidate sentences that differ by one consonant. Count individual choices and pairs with both choices correct. Joint assignment reached 32 of 32 for every voice, so use individual choices and open transcription to track progress. The rare-word test remains a regression check. These scores measure model behavior and cannot establish human listening preference.

## Predict periodicity for speech

Choose `phase-periodicity` to fit the [four-band predictor](cycle_fit.py) on a public CPU runner. Run `phase-cycle` to evaluate the committed weights. Recompute the selection with `python3 training/flow_select.py path/to/research-phase-cycle cycle`. Run `phase-hearing` to compare the frozen setting on separate speech, repeated word contrasts, and regression cases.

[The fit](https://github.com/vaportown/voxel/actions/runs/51371199016) used 8,465 frames from 56 training sentences and validated on 1,243 frames from eight others. The network maps 178 phone features through 24 hidden units to four autocorrelation estimates. Only the training labels require aligned Kokoro audio and pitch estimates. Playback uses 4,396 parameters and the planned phones. The [split](cycle-power.mjs) moves power from the tone to the aspiration target in voiced frames.

| Band | Validation mean absolute error | Training mean as prediction |
| --- | ---: | ---: |
| 0 to 1 kHz | 0.143 | 0.422 |
| 1 to 3 kHz | 0.150 | 0.344 |
| 3 to 6 kHz | 0.144 | 0.258 |
| 6 to 10 kHz | 0.064 | 0.061 |

[Development](https://github.com/vaportown/voxel/actions/runs/51372258562) compared 11 learned settings with a fixed training mean. At 20% blend, learning raised mean UTMOS from 2.207 to 2.669 and reduced Wav2Vec2 edits from 44 to 35 at 15 Whisper edits. The reference scored 2.785 with 31 and 18 edits. No setting qualified. The diagnostic `cy0` used a 7% blend. All 240 singing outputs matched the reference samples.

[Independent evaluation](https://github.com/vaportown/voxel/actions/runs/51373266995) found fewer errors with the weak mix. On 96 sentences, Wav2Vec2 and Whisper edits fell from 62 and 20 to 58 and 15. Across 194 repeated sentences, total edits fell from 381 to 356. Individual common-word choices rose from 50 to 51 of 64.

| Voice | New edits on Wav2Vec2 | New edits on Whisper | Mean UTMOS |
| --- | ---: | ---: | ---: |
| sm2 | 77 | 16 | 2.872 |
| cy0 | 73 | 15 | 2.840 |
| Kokoro bf_emma | 31 | 10 | 4.327 |

The [48 new sentences](cycle-lines.json) contain 307 words. The paired 95% intervals for both word error differences include zero. Predicted quality fell by 0.032 points, with a paired interval from −0.046 to −0.017. Keep `sm2` as the reference. These results motivate testing which voiced frames benefit from the extra aspiration.

## Test low harmonics in voiced fricatives

Use `phase-fricatives` to compare the [four settings](bar.mjs) with `sm2` and Kokoro. For eligible /v/, /z/, and /ð/ onsets, measure the following vowel or approximant's first two harmonics against the oscillator phase. Extend them back up to 50 ms after the spectral filters. Preserve higher frequencies, protect silent intervals, and skip a segment when its low-frequency energy already exceeds the target. Compare two strengths and restrict each to a preceding obstruent in a second condition.

The [48 sentences](bar-lines.json) cross two voicing directions with vowel and stop contexts. Each four-clip block shares a worker. Report the results descriptively because the 24 contrasts use nine lexical pairs, including only *thigh* and *thy* for the dental fricatives. The carrier words also change across contexts. The regression run uses the stronger unrestricted setting `vb1` regardless of the contrast scores.

[The comparison](https://github.com/vaportown/voxel/actions/runs/51374195020) found 22 of 24 correct CTC choices after vowels and 15 of 24 after stops for all five Voxel settings, including the reference. Kokoro scored 20 of 24 in each context. The stronger unrestricted setting changed the RMS level in 19 of 24 voiced cases, including all 12 after stops. The unvoiced control recordings kept their levels.

On 96 sentences, Wav2Vec2 and Whisper edits increased from 62 and 20 to 65 and 21. Across 194 prompts, total edits increased from 381 to 385. The five singing settings reproduced all 240 reference renders. Keep the low-frequency edit experimental.

## Change upper harmonic phase or restrict aspiration

Run `phase-dispersion` on the retired speech panel. [The harmonic phase experiment](dispersion.mjs) projects vowel tone onto a bank of harmonics synchronized to the oscillator. Four settings rotate selected upper partials, and two smooth the relative phase between adjacent cycles. Remove leakage into the fundamental and match total vowel tone power before mixing the separate aspiration signal. [Degottex and Erro](https://link.springer.com/article/10.1186/s13636-014-0038-1) describe the role of phase variation in modeling source noise. These six settings are a separate engineering test of that idea.

Eight additional settings test smaller doses of the learned periodicity adjustment. Two apply a 2% or 4% blend to all voiced frames. Six apply 7% to a subset defined by consonants, distance to phone boundaries, or frequency. Each comparison changes one path at a time.

The [corrected sweep](https://github.com/vaportown/voxel/actions/runs/51375892841) used half-cosine crossfades across successive pitch periods. Recompute its [decision](dispersion-choice.json) with `python3 training/flow_select.py path/to/research-phase-dispersion dispersion`. The comparison excludes a cancelled run with discontinuous crossfades.

Four of six phase settings tied the reference at 31 Wav2Vec2 and 18 Whisper edits. The diagnostic `pd2` changed mean UTMOS from 2.785 to 2.787. All eight aspiration settings added at least three Wav2Vec2 edits. None of the 14 settings qualified for a fresh test. All 240 singing comparisons matched.

## Separate a stop release from /s/ and /z/

Choose `phase-sibilants` to compare the same [eight word pairs](jet-lines.json) after *try*, *type*, and *write*. The carrier words share /aɪ/ and vary in other sounds. Each runner keeps all six recordings of a contrast together. The vowel context is an untreated control.

The [sibilant experiment](jet.mjs) changes energy above 3.2 kHz following a damped stop release. Test a dip at the boundary, a shift in peak time, and a 4 dB boost for /s/ or cut for /z/. Compare all seven combinations against the unmodified speech reference. The fixed regression candidate `jt6` applies all three changes. Use the matched panel for /z/ because the 96 sentences have no eligible stop-to-/z/ join.

[The run](https://github.com/vaportown/voxel/actions/runs/51376927480) found 24 of 48 individual CTC choices correct for `sm2`, 26 for `jt6`, and 35 for Kokoro. Both gains were after *type*, on *zone* and *zag*. The vowel controls kept the same levels, CTC costs, and transcripts. Open transcription on those 48 clips went from 98 and 50 edits to 99 and 51. On the 96-sentence regression set, `jt6` changed ten recordings and tied `sm2` at 62 and 20 edits. All 240 singing comparisons matched.

### Recheck an archived speech comparison

Run the paired scorer on saved transcripts with a named comparison voice. It validates the 96 sentences and the saved counts, then resamples whole sentences with the trial and comparison together. The interval describes variation across those sentences. Reuse of the same prompts limits conclusions about new text.

```sh
python3 training/paired_96.py path/to/jetcheck.json
python3 training/flow_audit.py flow path/to/passage.json
python3 training/flow_audit.py cycle path/to/cycletext.json
```

The last two commands look for target words both decoders recover from Kokoro. Of 96 targets, 80 met this criterion. Both decoders missed seven of those on `sm2`, including six in the aspirated group. This diagnostic excludes some hard prompts and counts exact spellings. Keep the original full-set scores alongside it. Inspect the whole word before attributing a miss to its initial consonant.

## Compare excitation changes on the same words

Use `phase-shared` to measure the learned 7% blend `cy0`, the inverse filter and consonant setting `ft2`, and their combination `fx0` against `sm2` and Kokoro. [All 48 sentences](dispersion-lines.json) were separate from the previous panels. The test uses the same dictionary, target words, and sentence draws across all five voices. Kokoro supplies its own timing. The primary comparison tests `cy0` against `sm2`. The other settings describe how the two changes interact.

Count a primary improvement only if the total number of edits drops, neither recognizer makes more errors, and mean UTMOS drops by at most 0.03. Count exact target misses separately. The [scorer](flow_audit.py) keeps the original order of ordinary, voiced, and aspirated prompts when it calculates paired intervals.

[The shared comparison](https://github.com/vaportown/voxel/actions/runs/51378335408) did not reproduce the improvement in the 96-sentence regression. Each row covers 291 words and 48 targets. Counts list Wav2Vec2 first and Whisper second.

| Voice | Word edits | Target misses | Mean UTMOS |
| --- | ---: | ---: | ---: |
| sm2 | 65 / 29 | 25 / 8 | 2.817 |
| cy0 | 68 / 29 | 25 / 9 | 2.778 |
| ft2 | 60 / 32 | 25 / 8 | 2.824 |
| fx0 | 65 / 28 | 24 / 8 | 2.784 |
| Kokoro bf_emma | 25 / 12 | 12 / 2 | 4.311 |

The primary trial lost 0.0385 UTMOS points, with a paired 95% interval from −0.053 to −0.023. Both word error rate intervals include zero. The combination had one fewer Whisper edit and lost 0.033 predicted quality points. Keep `sm2` as the experimental reference. All 240 singing comparisons matched the reference samples.

## Test stop identity at a vowel boundary

Run `gh workflow run envelope.yml -f model=phase-place -f runners=4` to compare the [vowel transition and release](place.mjs) on frozen speech models. [Tests of English final stops](https://pubmed.ncbi.nlm.nih.gov/10450075/) and [a study of Dutch initial stops](https://pubmed.ncbi.nlm.nih.gov/8969486/) motivate testing the two cues separately. The contrast rule and the 40 ms window are experimental choices.

The second prediction swaps every /p/ with /k/ and every /k/ with /p/ in the IPA score. Subtract the level difference, add the remaining spectral difference to the original prediction, and match each frame's power within a 6 dB limit per band. The primary trial `pc2` changes the stop burst and the nearest vowel segment within the syllable. A cosine taper reaches zero 40 ms from the boundary. `pc0` changes only the vowel, and `pc1` changes only the burst. An intervening /ɹ/ or /j/ blocks the vowel change in three of the 16 pairs. On lines with multiple stops the second pass measures their joint effect.

[The four-runner evaluation](https://github.com/vaportown/voxel/actions/runs/51381582435) used [48 new sentences](place-lines.json) with 300 words. Each of 32 sentences has one /p/ or /k/. The other 16 have neither. The [16 matched pairs](place-pairs.json) use different target words. Each choice compares the two full spellings for one recording. A pair assignment compares the cost of both correct spellings with the cost of swapping them. The [scorer](place_audit.py) excludes the two motivating sentences and their swapped versions from all fresh scores.

| Voice | Wav2Vec2 / Whisper edits | Target misses | Mean UTMOS | Correct choices out of 32 | Both correct out of 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sm2 | 52 / 18 | 17 / 6 | 2.791 | 21 | 5 |
| pc0 | 49 / 17 | 15 / 6 | 2.794 | 22 | 6 |
| pc1 | 50 / 13 | 15 / 4 | 2.790 | 22 | 6 |
| pc2 | 49 / 18 | 15 / 6 | 2.793 | 24 | 8 |
| Kokoro bf_emma | 12 / 6 | 0 / 2 | 4.295 | 31 | 15 |

The three fewer Wav2Vec2 edits for `pc2` came from the coda group. Its paired 95% interval for the overall change ran from −2.81 to +0.35 percentage points. Both recognizers recovered “tip” in the original example. Only Whisper recovered “palm.” On the separate pairs, `pc2` got 16 assignments right versus 15 for `sm2`. Individual choices improved from 8 to 10 for /p/ and from 13 to 14 for /k/. The interval for the change in choice accuracy included zero.

The primary trial met the [initial criteria](https://github.com/vaportown/voxel/pull/31). On the 96-sentence benchmark it reduced edits from 62 / 20 to 61 / 18. The 50 rare sentences improved from 131 / 114 to 125 / 101, but the 24 probes rose from 21 / 4 to 22 / 8 and the 24 phrases from 24 / 5 to 24 / 8. Keep `sm2` as the reference pending independent replication. All 240 singing waveforms matched the [reference](https://github.com/vaportown/voxel/commit/8963867e3229bdba9f5db56817ddbac8035afac9).

## Check which side of a stop benefits from contrast

Use `gh workflow run envelope.yml -f model=phase-clock -f runners=4` to test `pc3`. It changes the burst at the start of a syllable and the vowel approaching /p/ or /k/ at the end. [The second panel](replicate-lines.json) has 48 sentences, 302 words, and different targets from the first panel. The two panels match stressed vowels, sentence positions, and punctuation for the 32 stop targets. Each includes 16 sentences without either stop.

[The second run](https://github.com/vaportown/voxel/actions/runs/51383853974) also revisited the 16 spelling contrasts. Both Voxel readings follow the [/p/ member's planned timing and pitch inputs](place-clock.mjs). The accent model can adjust the pitch trajectory. Kokoro uses its own timing. These repeated words are a separate diagnostic.

The extra prediction keeps four frames of temporal context plus the widest 12-frame predictor lag on either side of each change. On the 32 new sentences with a stop, `pc3` sent 1,058 of 5,680 active frames through that second prediction. [The equivalence test](place.test.mjs) checks the outermost dependencies against full prediction. The main prediction and waveform synthesis run for the full utterance.

| Voice | Wav2Vec2 / Whisper edits | Target misses | Mean UTMOS | Matched timing choices out of 32 |
| --- | ---: | ---: | ---: | ---: |
| sm2 | 52 / 36 | 16 / 13 | 2.815 | 23 |
| pc1 | 54 / 37 | 18 / 13 | 2.813 | 24 |
| pc2 | 56 / 37 | 18 / 13 | 2.815 | 25 |
| pc3 | 54 / 38 | 17 / 14 | 2.814 | 24 |
| Kokoro bf_emma | 21 / 13 | 8 / 6 | 4.294 | 31 |

The first panel's improvement did not repeat. Across both panels (602 words), `sm2` had 104 / 54 edits, `pc2` had 105 / 55, and `pc1` had 104 / 50. The four fewer Whisper edits for `pc1` came from a gain of five on the first panel and a loss of one on the second. Exact word scoring also counts homophones as misses. For the target “poll,” Wav2Vec2 changed “cole” to “pole” under all three trials. Check the pair scores separately before attributing a spelling error to a particular sound.

With matched phone boundaries, all five settings assigned 16 of 16 pairs correctly. The individual choices revealed more variation. For /p/ the reference, `pc3`, and `pc2` scored 8, 9, and 10 out of 16. For /k/ they each scored 15. In the original sentence both recognizers heard “tip” with `pc3`. Whisper heard “palm” while Wav2Vec2 heard “calm.”

On the 96-sentence benchmark, `pc3` reduced edits from 62 / 20 to 61 / 18. The 50 rare sentences improved from 131 / 114 to 125 / 104. The 24 probes rose from 21 / 4 to 21 / 5, and the 24 phrases from 24 / 5 to 24 / 6. Whisper changed “stop” to “start” and “tap” to “tab.” These two increases failed the [regression criteria](https://github.com/vaportown/voxel/pull/32). Keep `sm2` as the experimental reference. All 240 singing waveforms matched the reference samples.

## Learn /p/ transitions from aligned teacher speech

Run `gh workflow run envelope.yml -f model=phase-labial-fit -f runners=1` to fit the transition table. Run `gh workflow run envelope.yml -f model=phase-labial -f runners=6` to evaluate the [pinned table](labial-model.json) with both recognizers and check singing. The second command uses the committed weights. The fit exports a new table and report for comparison.

[Generate two nonce words per prompt](labial-data.mjs), one with /p/ before a stressed vowel and one with /p/ after it. The [fit](https://github.com/vaportown/voxel/actions/runs/51388467399) uses 12 examples per side for each of 15 vowels. Four sentence frames vary the position of the words. The surrounding consonants are /n/, /l/, and /s/. Reserve /m/ for 120 validation transitions in the same frames.

[Align the teacher spectrum](align-contacts.mjs) to Voxel's phone boundaries and locate the release inside each stop. Measure the difference between Kokoro bf_emma and `sm2` relative to their difference farther inside the vowel. [Fit eight points](labial-fit.mjs) spanning closure, release, and up to 45 ms of vowel. Give each example equal weight per point and shrink each vowel's estimate toward the pooled estimate with the weight of six examples. [Apply the correction](labial.mjs) to single /p/ onsets and codas adjacent to a vowel. This leaves phone durations and the excitation source intact.

The [fit report](labial-report.json) measures mean absolute error in the predicted spectral change relative to the vowel interior. It compares 40 smoothed log-power bands before waveform synthesis. Score each edge separately to keep the reference inside the vowel fixed. This matters for one cached utterance with /pæp/. The renderer applies both edges together. In the [775 cached utterances](labial-cache.mjs), 110 initial and 58 final transitions qualified. Those utterances trained the base predictor and serve as a transfer check for the table.

| Spectral error in dB | Held-out onset | Held-out coda | Cached onset | Cached coda |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 5.77 | 4.70 | 4.56 | 4.45 |
| Pooled by position `pv0` | 5.40 | 4.67 | 4.30 | 4.40 |
| Vowel and position `pv1` | 5.12 | 4.44 | 4.26 | 4.32 |
| Vowel, position, and level `pv2` | 5.09 | 4.43 | 4.26 | 4.32 |

The [speech comparison](https://github.com/vaportown/voxel/actions/runs/51389745001) fixes `pv1` as primary. It preserves frame power and uses the two spectra that `sm2` predicts for the original sentence. The [48 sentences](labial-lines.json) contain 16 initial /p/ targets, 16 final /p/ targets, and 16 controls without /p/. The [16 pairs](labial-pairs.json) contrast /p/ with /b/, /t/, and /k/ at each word's own timing. The 80 distinct target spellings are absent from Voxel's 775 cached training texts.

| Voice | Wav2Vec2 / Whisper edits on 296 words | Misses on 48 target words | Mean UTMOS | Correct choices out of 32 |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 61 / 37 | 19 / 16 | 2.810 | 28 |
| Pooled `pv0` | 59 / 35 | 19 / 15 | 2.805 | 28 |
| Vowel and position `pv1` | 60 / 35 | 17 / 15 | 2.804 | 29 |
| With level `pv2` | 61 / 35 | 17 / 15 | 2.796 | 28 |
| Kokoro bf_emma | 21 / 14 | 7 / 6 | 4.294 | 32 |

Conditioning on the vowel lowered held-out spectral error by about 5% relative to pooling in both positions. The sentence test gives little evidence of an intelligibility advantage over pooling. The paired 95% intervals for word error rate and predicted quality include zero against both `pv0` and `sm2`. Both recognizers recovered “paddle” with `pv1`. Whisper lost “pudding,” and Wav2Vec2 changed “nap” to “nat.”

All voices assigned the two recordings to the correct words in all 16 pairs. In [individual forced choices](labial_audit.py), `pv1` gained “pod” over “cod.” Its /p/ score margin increased on 11 of 16 words relative to `sm2`. In open transcription, exact /p/ hits fell from 5 / 6 to 4 / 5. Six pairs contain a spelling in [earlier evaluation or drill vocabulary](place-history.mjs). Excluding the pairs for pearl, pile, heap, grip, snap, and gap leaves ten pairs and changes the choice comparison from 28 versus 29 to 17 versus 18.

Keep `sm2` as the experimental reference. On the 96-sentence benchmark, `pv1` changed edits from 62 / 20 to 65 / 18. On 50 rare sentences the counts fell from 131 / 114 to 129 / 111. The 24 probes went from 21 / 4 to 19 / 5, and the 24 phrases from 24 / 5 to 24 / 6. Whisper heard “start” for “stop” and “tab” for “tap.” These increases fail the [criteria for adoption](https://github.com/vaportown/voxel/pull/33). The [singing check](flow-song.mjs) matched all 240 waveform hashes across 48 scores and five settings.

## Learn stop contrasts on the rendered waveform

Run `gh workflow run envelope.yml -f model=phase-wave-fit -f runners=2` to fit onsets and codas in parallel. To evaluate the [pinned model](stop-wave-model.json), run `gh workflow run envelope.yml -f model=phase-wave -f runners=4`. The fit exports a model and a report. The evaluation reads the committed weights.

Each [training quartet](stop-wave-data.mjs) changes only the stop among /p/, /b/, /t/, and /k/ in the written IPA. Kokoro bf_emma and Voxel follow their own timing. Align the stop closure, release, and adjacent vowel on each clock. For each position, use 15 vowels in three training contexts, then validate in a fourth frame with a different surrounding consonant. The [fit](https://github.com/vaportown/voxel/actions/runs/51393324960) uses 360 examples for training and 120 for validation.

[Measure the final samples](stop-wave-fit.mjs) in eight bands at three intervals during closure, four during release, and three in the adjoining vowel. Express band power in dB relative to the middle of the vowel. For all six pairs in a quartet, subtract the two stops' readings in the same order for each voice. Fit the difference between the two voices' contrasts with a Huber loss. Backpropagate through the analysis filters and [output gain curves](stop-wave.mjs) while keeping the speech predictor and excitation fixed. The gains depend on stop and position and are shared across vowels. The model limits the magnitude of each gain control point to 5 dB in closure, 6 dB in release, and 2 dB in the adjacent vowel segment of up to 24 ms. Interpolation blends neighboring gains across segment boundaries.

The primary setting `sw1` uses five updates. Compare the first update `sw0` and the final curves restricted to the stop `sw2`. The shorter edit also moves the fade on the stop side of the boundary. The [validation report](stop-wave-report.json) gives the mean absolute error of the signed contrasts. Lower is better.

| Setting | Onset error in dB | Coda error in dB |
| --- | ---: | ---: |
| Reference `sm2` | 5.672 | 4.463 |
| One update `sw0` | 5.478 | 4.329 |
| Five updates `sw1` | 5.375 | 4.252 |
| Stop only `sw2` | 5.436 | 4.330 |

The five updates reduced error on five of six contrasts in each position. Initial /p/ versus /t/ rose from 5.23 to 5.33 dB and final /p/ versus /k/ from 3.76 to 3.88 dB. Coda closure error fell from 5.78 to 5.19 dB while coda release error rose from 2.88 to 3.01 dB.

[Research on differentiable signal processing](https://arxiv.org/abs/2001.04643) describes learning through interpretable synthesis components. [Experiments on natural stop consonants](https://pubmed.ncbi.nlm.nih.gov/20370041/) found that release bursts and vowel transitions can carry competing information. Voxel's band limits, time windows, and loss are experimental choices. Test identification on words separately from the acoustic fit.

[Evaluate](https://github.com/vaportown/voxel/actions/runs/51394379307) on [48 sentences](stop-wave-lines.json) and [16 pairs](stop-wave-pairs.json). Each position has four sentence targets for each stop. The 16 controls contain none of the four stops. Each word in a pair uses its own timing. All 80 target spellings are absent from the 775 cached training utterances. A [whole-word phone comparison](stop-wave-pairs.test.mjs) found one match in the IPA drills, the control “egg.” All 64 treated targets are distinct from both the cache and the new fit by whole-word pronunciation.

For each pair of recognition counts below, read Wav2Vec2 first and Whisper second. Word edits and target misses cover the 48 sentences. Forced choices count correct identifications on the 32 recordings of paired words. UTMOS estimates quality from the signal.

| Voice | Word edits | Target misses | Mean UTMOS | Correct choices |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 68 / 28 | 15 / 8 | 2.743 | 30 |
| One update `sw0` | 70 / 30 | 16 / 8 | 2.736 | 31 |
| Five updates `sw1` | 70 / 24 | 18 / 7 | 2.735 | 31 |
| Stop only `sw2` | 69 / 24 | 16 / 7 | 2.740 | 31 |
| Kokoro bf_emma | 15 / 12 | 4 / 3 | 4.328 | 32 |

Keep `sm2`. The paired 95% bootstrap intervals for both word error rate changes and the quality change from `sm2` to `sw1` include zero. Across the 32 sentences with a stop, edits changed from 46 / 21 to 48 / 17. The 16 controls had identical transcripts across Voxel settings. Excluding “egg” gives the same change in word edits. In a follow-up count without spaces, character edits on the 32 sentences changed from 64 / 35 to 69 / 27.

All voices assigned both recordings to the right words in all 16 pairs when required to use each word once. Scoring each recording separately, `sw1` gained “pools” against “tools.” The open transcripts read “gooles” and “coals.” Exact target hits across the paired recordings stayed at 11 / 13 for `sm2` and `sw1`. Compare each word against more than one competing consonant in the next test.

On the 96 benchmark sentences, word edits rose from 62 / 20 to 63 / 22. The two extra Whisper edits split “somebody” into “some body.” Its character edits without spaces stayed at 51. Edits fell from 131 / 114 to 123 / 110 on 50 rare sentences, rose from 21 / 4 to 22 / 6 on 24 probes, and rose from 24 / 5 to 25 / 5 on 24 phrases. All 240 singing renders matched their pinned hashes.

## Measure the interval from release to voicing

Keep `sm2` for speech. To reproduce the [fit](https://github.com/vaportown/voxel/actions/runs/51398826995) and [evaluation](https://github.com/vaportown/voxel/actions/runs/51399584358), dispatch these workflows separately. Evaluation reads the committed [timing settings](vot-model.json).

```sh
gh workflow run envelope.yml -f model=phase-vot-fit -f runners=2
gh workflow run envelope.yml -f model=phase-vot -f runners=4
```

Voice onset time measures the interval from the release burst to the start of periodic voicing. [Sonderegger and Keshet](https://pubmed.ncbi.nlm.nih.gov/23231126/) trained an estimator on human annotations. Voxel uses a [heuristic detector](vot-detect.mjs) on each final waveform. The score bounds its search for a transient and sustained low-frequency periodicity. Tests with known landmarks check the detector on synthetic signals. Human annotations were unavailable for the voices in this experiment.

The [fit](vot-fit.mjs) tested 25 combinations of burst and voicing shifts per example. Each stop gets one setting across 15 vowel nuclei. The [renderer](vot.mjs) crossfades displaced sections of the same recording. Short intervals can limit or prevent a shift. The detector measured both voices in 132 of 135 training examples and all 45 validation examples. A missing measurement after an edit costs 120 ms on the same set of examples.

| Stop | Requested burst advance | Requested voicing advance | Reference error | Combined error |
| --- | ---: | ---: | ---: | ---: |
| /p/ | 6 ms | 0 ms | 10.07 ms | 13.07 ms |
| /t/ | 12 ms | 0 ms | 5.93 ms | 9.47 ms |
| /k/ | 12 ms | 8 ms | 16.93 ms | 18.07 ms |

[Mean absolute error](vot-report.json) fell from 14.45 to 10.59 ms in training and rose from 10.98 to 13.53 ms in a fourth carrier. The voicing adjustment alone reduced validation error to 10.24 ms.

### Test words with four competing onsets

The [48 sentences](vot-lines.json) use 271 words, including 16 /p/ targets, eight /t/, eight /k/, and 16 controls. The targets avoid earlier evaluation words and cached training pronunciations. The [six quartets](vot-choices.json) add a separate test. Each of 24 recordings competes against all four spellings in the same sentence. Some alternatives are names. Three comparison words appeared in earlier panels, “call,” “cut,” and “tall.” The first two also occurred in the training cache. All six /p/ targets are new.

Read Wav2Vec2 first and Whisper second. Edits, misses, and predicted quality use the sentences. Choices use the quartets.

| Voice | Word edits | Missed targets | Mean UTMOS | Correct choices out of 24 |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 73 / 51 | 24 / 15 | 2.837 | 22 |
| Release `vt0` | 78 / 55 | 25 / 17 | 2.831 | 21 |
| Combined `vt1` | 77 / 55 | 26 / 17 | 2.829 | 21 |
| Voicing `vt2` | 73 / 51 | 23 / 15 | 2.835 | 22 |
| Kokoro bf_emma | 25 / 10 | 10 / 4 | 4.319 | 23 |

The eight /t/ sentences accounted for three extra Wav2Vec2 edits and all four extra Whisper edits with `vt1`. All 16 control transcripts stayed the same. The primary edit changed the measured RMS on 30 of the 32 eligible sentences. Equalizing active levels and trimming the edges gave mean UTMOS values of 2.876 for `sm2` and 2.878 for `vt1`. Paired 95% bootstrap intervals for the change in word error rate spanned −0.37 to +3.40 percentage points for Wav2Vec2 and +0.36 to +2.99 for Whisper.

On the 96 benchmark sentences, edits rose from 62 / 20 to 65 / 21. On 50 rare sentences they rose from 131 / 114 to 132 / 115. The 24 probes went from 21 / 4 to 20 / 7 and the 24 phrases stayed at 24 / 5. All 240 singing hashes matched.

### Separate the effects of context

The [context test](https://github.com/vaportown/voxel/actions/runs/51400371783) uses `gh workflow run envelope.yml -f model=phase-vot-context -f runners=1`. It crosses /si/ and /sid/ with two word endings and two punctuation marks across five vowels and three stops. The [alternative rule](vot-context.mjs) chooses an edit per recording to approach the original training medians of 45, 71, and 61 ms for /p/, /t/, and /k/. It uses the rendered candidate measurements alone when selecting an edit.

Across 120 new prompts, mean error was 12.12 ms for `sm2`, 15.10 ms for fixed shifts, and 14.23 ms for the alternative. The alternative helped /p/ alone, from 11.00 to 10.48 ms. Adding the preceding /d/ reduced mean lag by 3.83 ms in Kokoro and 4.10 ms in `sm2` across 60 matched comparisons. These measurements cover one carrier.

### Test the opposite direction for /p/

All six /p/ recordings had smaller margins against the nearest competing spelling when the burst moved earlier. The four-way choice switched from “posts” to “coasts.” The open Wav2Vec2 transcript changed from “posts” to “costs.”

Run `gh workflow run envelope.yml -f model=phase-vot-later -f runners=4` to reproduce the [follow-up](https://github.com/vaportown/voxel/actions/runs/51401077038). Each of the [24 further sentences](vot-later.json) has one eligible /p/. Six targets begin the utterance, eight follow vowels, and ten follow consonants. The comparison fixed a 6 ms delay before scoring. Only the /p/ release can move.

| Setting | Word edits | Missed targets | Mean UTMOS |
| --- | ---: | ---: | ---: |
| Reference `sm2` | 45 / 29 | 19 / 9 | 2.737 |
| 6 ms earlier `lt0` | 46 / 31 | 19 / 10 | 2.733 |
| 6 ms later `lt1` | 44 / 30 | 18 / 9 | 2.738 |
| 12 ms later `lt2` | 47 / 29 | 18 / 8 | 2.740 |
| Kokoro bf_emma | 12 / 8 | 7 / 4 | 4.309 |

The 6 ms delay changed the RMS on 22 of the 24 sentences. Wav2Vec2 recovered “parent.” Whisper added an edit on “Pork roasts slowly over wood.” The paired 95% intervals for both word error changes and the quality difference include zero. The 12 ms delay recovered “parish” in Whisper, but Wav2Vec2 made two extra word edits overall.

The 6 ms delay affected seven of the 96 benchmark sentences by RMS. Edits went from 62 / 20 to 62 / 19 as Whisper recovered “puppy” from “coffee.” The 24 probes went from 21 / 4 to 21 / 5 as Whisper changed “stop” to “start” in the airport question. Counts stayed at 131 / 114 on the rare set and 24 / 5 on the phrases. All 240 singing hashes matched again. Keep the delays experimental.

## Train /p/ with recognition feedback

Keep `sm2` as the reference voice. Half gain helped Whisper recover two more words in conversational sentences, but it gave no gain in the matched neutral phrases. Both benchmark corrections involved the same word, “puppy.”

Run the [training comparison](https://github.com/vaportown/voxel/actions/runs/51403881843) and [evaluation](https://github.com/vaportown/voxel/actions/runs/51404949130) separately. Evaluation uses the [committed gains](feedback-model.json).

```sh
gh workflow run envelope.yml -f model=phase-feedback-fit -f runners=2
gh workflow run envelope.yml -f model=phase-feedback -f runners=4
```

[Liu and colleagues](https://speech.ee.ntu.edu.tw/~tlkagk/paper/asr-guided-tacotron.pdf#page=3) used a pretrained recognizer to guide speech synthesis during style transfer. Here [the optimizer](feedback_fit.py) backpropagates Wav2Vec2 recognition errors through the final waveform. It adjusts 35 gains shared by all eligible /p/ onsets. [The renderer](feedback.mjs) applies seven bands at five positions across closure, release, and up to 24 ms of the next vowel. Pitch, phone timing, and the speech model stay fixed. Rendering needs neither recognizer.

Each of the [12 training words](feedback-train.json) occurs in three sentences. For “pot,” the other labels use “tot,” “cot,” and “got.” Each quartet has the same rhyme in CMUdict. Some alternatives are names. The primary filter (`fb1`) penalizes close competitors as well as the CTC cost of the intended sentence. A second fit (`fb0`) uses the intended sentence alone. A third setting (`fb2`) halves the primary gains in decibels. The [training report](feedback-report.json) records eight passes per fit. On four separate development words in three sentences each, `fb1` raised correct four-way choices from 5 to 9 of 12. Unconstrained Wav2Vec2 transcripts contained the exact word in 1 of 12 cases with either voice.

Whisper tiny.en received only audio. We fixed the training procedure and chose `fb1` as the primary filter for the first panel before scoring with Whisper. Count exact target words in its unrestricted transcriptions of [32 new /p/ sentences](feedback-lines.json). The [panel tests](feedback-lines.test.mjs) exclude prior spellings and pronunciations and cover all 15 full vowel nuclei. Word edits and mean predicted quality include 16 more sentences with /k/, /t/, or /g/ and no /p/, for 279 words in total.

| Voice | Whisper /p/ hits | Wav2Vec2 /p/ hits | Whisper edits | Wav2Vec2 edits | Mean UTMOS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference `sm2` | 20 | 16 | 46 | 56 | 2.813 |
| Contrastive `fb1` | 21 | 18 | 44 | 53 | 2.815 |
| Target only `fb0` | 20 | 17 | 45 | 56 | 2.813 |
| Half gain `fb2` | 22 | 18 | 42 | 54 | 2.814 |
| Kokoro bf_emma | 28 | 28 | 18 | 20 | 4.316 |

For `fb1`, the paired 95% bootstrap interval for the change in target accuracy spans -9.4 to +15.7 percentage points across 2,000 sentence resamples.

Whisper recovered “pardon,” “puddles,” and “pint,” and lost “pilots” and “packet.” The [waveform check](feedback-locality.mjs) found no changes outside the eligible windows and no changes to any control. The four-way Wav2Vec2 diagnostic rose from 29 to 30 of 32. In separate comparisons out of 32, the intended spelling beat the k alternative 29 times with `sm2` and 30 with `fb1`. It beat t 32 times with both voices and g 30 and 32 times, respectively. This diagnostic changes the first letter of the target and can produce nonwords. It measures a spelling preference, which can depend on the sentence and the recognizer.

### Check the half gain on different words

Whisper recovered two extra targets at half gain and lost none on the first panel. That result motivated a [second evaluation](https://github.com/vaportown/voxel/actions/runs/51406533526). Run it with `gh workflow run envelope.yml -f model=phase-feedback-context -f runners=4`.

The second evaluation fixes `fb2` as primary before scoring [32 more words](feedback-repeat.json). Each appears in a short neutral phrase and a conversational sentence. Both takes run on one worker. [The audit](feedback_repeat.py) resamples words with both contexts together. Each hit column counts words out of 32. “Both” requires the same target to appear in both transcripts. Edits cover all 309 words in the 64 sentences.

| Voice | Whisper neutral | Whisper conversation | Whisper both | Wav2Vec2 neutral | Wav2Vec2 conversation | Wav2Vec2 both | Whisper edits | Wav2Vec2 edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference `sm2` | 17 | 19 | 11 | 9 | 15 | 6 | 46 | 72 |
| Half gain `fb2` | 17 | 21 | 12 | 13 | 17 | 10 | 44 | 66 |
| Full gain `fb1` | 17 | 22 | 12 | 13 | 18 | 11 | 43 | 65 |
| Kokoro bf_emma | 27 | 27 | 24 | 22 | 27 | 21 | 18 | 30 |

Whisper recovered “poncho” and “paste” in conversation at half gain, with no lost targets. Across both contexts, the paired change in Whisper target accuracy was +3.1 percentage points. Its 95% bootstrap interval ran from 0.0 to +7.8 points. Mean UTMOS was 2.935 for `sm2`, 2.940 at half gain, and 4.290 for Kokoro.

### Check the earlier prompts

Word edits appear in Whisper / Wav2Vec2 order. The reference transcripts match across runs for all 194 prompts.

| Set | Reference | Full gain | Half gain |
| --- | ---: | ---: | ---: |
| 96 benchmark sentences | 20 / 62 | 18 / 64 | 18 / 62 |
| 24 probes | 4 / 21 | 5 / 21 | 4 / 21 |
| 24 phrases | 5 / 24 | 5 / 24 | 5 / 24 |
| 50 rare sentences | 114 / 131 | 114 / 132 | 113 / 132 |

All 240 singing hashes matched across 48 cases and five settings. The second evaluation reused the same renderer and weights. Recognizer scores and UTMOS cannot establish listener preference.

## Learn a correction across speech sounds

Fit three speech filters on public CPU runners. The second command evaluates the [committed weights](field-model.json). It does not replace them with the result of the first command.

```sh
gh workflow run envelope.yml -f model=phase-field-fit -f runners=4
gh workflow run envelope.yml -f model=phase-field -f runners=4
```

[Training](https://github.com/vaportown/voxel/actions/runs/51409710008) used 112 sentences for three passes. Each fit learned 987 gains on the final 24 kHz signal. The [renderer](field.mjs) interpolates between three positions per phone across seven frequency bands up to 8 kHz. It treats stop closures and bursts separately. Corrections stay within 3 dB for vowels and 5 dB for consonants. Of 47 entries, 43 changed. The other four, /ɒ/, /ɜ/, /ɾ/, and /ʔ/, retain unity gain. Speech playback needs neither teacher audio nor a recognizer.

The [joint fit](field_fit.py) adds Wav2Vec2 transcript loss to 24 times the mean cosine distance from Kokoro bf_emma at encoder layers 4 and 8. Compare intermediate representations on each recording's own time axis by aligning phone and release landmarks. [Wang et al.](https://www.isca-archive.org/ssw_2023/wang23_ssw.pdf) studied intermediate speech representations. The layers and weighting here are choices for this experiment.

On 16 additional training-corpus sentences, the joint fit reduced transcript loss from 1.664 to 1.656 and cosine distance from 0.193 to 0.185. Transcript loss alone reached 1.497 and 0.208. Feature matching alone reached 1.691 and 0.183. These diagnostics reuse material from the base model.

[Evaluation](https://github.com/vaportown/voxel/actions/runs/51411611111) fixed the joint fit as the primary candidate before scoring. The [first two panels](field-lines.json) each contain 24 ordinary sentences and 24 with difficult transitions. Whisper tiny.en transcribed audio without access to the text. Wav2Vec2 also supplied the training gradients. UTMOS estimates quality on the original signal and on a copy with trimmed edge silence and matched levels.

| Voice | First 281 words, Whisper / Wav2Vec2 edits | Mean UTMOS | Next 286 words, Whisper / Wav2Vec2 edits | Mean UTMOS |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 17 / 56 | 2.878 | 22 / 62 | 2.861 |
| Transcript `fd0` | 17 / 56 | 2.609 | | |
| Features `fd2` | 15 / 50 | 2.872 | | |
| Joint `fd1` | 15 / 49 | 2.825 | 18 / 47 | 2.810 |
| Kokoro bf_emma | 4 / 25 | 4.324 | 5 / 23 | 4.322 |

Over both panels, Whisper edits fell from 39 to 33. The paired 95% interval for the word error rate change spanned −2.31 to +0.18 percentage points. Wav2Vec2 edits fell from 118 to 96, with an interval from −6.50 to −1.43 points. Predicted quality fell 0.052 points, beyond the 0.03 limit. Keep `sm2` as the reference. All 240 singing hashes matched the previous run.

### Test a neural decoder on the physical voice

On a [third panel](resynthesis-lines.json), feed each Voxel waveform through the [Vocos](https://arxiv.org/abs/2306.00814) mel encoder and decoder. The [pinned model](https://huggingface.co/charactr/vocos-mel-24khz/blob/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21/config.yaml) uses the voice's own 100-channel mel spectrogram. It receives no teacher audio. Reconstruction can change both phase and spectral detail. Match active RMS, cap peaks at 0.98, and retain every clip's length.

On those 308 words, adding Vocos to `fd1` raised predicted quality from 2.711 to 2.994 and moved Whisper edits from 33 to 30. Adding it to `sm2` raised predicted quality from 2.772 to 3.043 and moved edits from 34 to 35. Choose the combination `vc1` for a [separate confirmation](https://github.com/vaportown/voxel/actions/runs/51413141830) on [48](rebuild-lines.json) plus [48 more sentences](restore-lines.json). Keep the first observation out of this estimate.

```sh
gh workflow run envelope.yml -f model=phase-field-repeat -f runners=6
```

Download the `research-phase-fieldrebuild` and `research-phase-fieldrestore` artifacts. To recompute the paired scores, run this from the repository root with both reports in your current directory. Each of the 2,000 draws resamples sentences within each panel and group. The `voxel-examples` artifact contains four Voxel settings on sentences 1, 3, 25, and 27 of the first confirmation panel.

```sh
python3.11 -m training.resynthesis fieldrebuild.json fieldrestore.json
```

| Voice on 587 new words | Whisper edits | Wav2Vec2 edits | UTMOS | Matched UTMOS |
| --- | ---: | ---: | ---: | ---: |
| Reference `sm2` | 38 | 113 | 2.833 | 2.876 |
| Joint `fd1` | 39 | 101 | 2.775 | 2.822 |
| Reference with Vocos `vc0` | 47 | 126 | 3.099 | 3.124 |
| Joint with Vocos `vc1` | 39 | 115 | 3.060 | 3.082 |
| Kokoro bf_emma | 26 | 45 | 4.326 | 4.326 |

Against `sm2`, `vc1` improved UTMOS on 83 of 96 sentences. The mean change was +0.227 (95% interval +0.185 to +0.267). This closes 15.2% of the predicted quality gap to Kokoro. At matched levels the gain was +0.206 (+0.165 to +0.247). Whisper edits changed by +3 and −2 on the two panels. The joint word error rate change was +0.17 percentage points (−1.19 to +1.53). Only the quality gain replicated. Neither recognizer nor UTMOS establishes human preference.

The reference with Vocos alone scored highest among the Voxel variants for predicted quality but added nine Whisper edits. The joint filter recovered eight of them. On the 48 ordinary sentences, `vc1` made 19 Whisper edits against 16 for `sm2`. On the 48 transition sentences it made 20 against 22. Neither subset establishes a recognition gain.

| Repeated set | Reference Whisper / Wav2Vec2 | Joint filter | Joint filter with Vocos |
| --- | ---: | ---: | ---: |
| 96 sentences | 20 / 62 | 15 / 59 | 19 / 64 |
| 50 rare-word prompts | 114 / 131 | 97 / 127 | 104 / 128 |
| 24 stop probes | 4 / 21 | 4 / 16 | 6 / 23 |
| 24 short phrases | 5 / 24 | 5 / 18 | 6 / 25 |

Keep resynthesis optional. The combined version took 207 ms per second of audio on the confirmation workers, including 50 ms for Vocos. These are warm elapsed times on shared CPUs excluding loading, disk access, and text processing. The [WAV adapter](vocoder.py) takes 20 ms to 30 seconds of mono 24 kHz PCM16 audio. Use the CPU dependencies from [the workflow](../.github/workflows/research.yml). The first call downloads 54.4 MB of pinned assets. Evaluation feeds float samples directly to Vocos, so results from a 16-bit WAV can differ.

```sh
python3.11 -m training.vocoder ./cache fd1.wav vc1.wav
```

## Preserve consonants during neural reconstruction

Use the [planned consonant times](protect.mjs) to retain parts of the input to Vocos. Compare the high-frequency correction (`pr1`) with the same reconstruction before correction (`vc1`). Run the [speech and singing comparison](https://github.com/vaportown/voxel/actions/runs/51416357631) on public CPU workers.

```sh
gh workflow run envelope.yml -f model=phase-protect -f runners=4
```

The [first](protect-lines.json) and [second](retain-lines.json) panels each contain 24 ordinary sentences and 24 with difficult transitions. Each group covers 15 stressed vowels and 24 consonants. The test excludes three-word sequences in the earlier panels and training lists. All three corrections share one joint filter render (`fd1`) and one Vocos decode per sentence. Kokoro bf_emma uses the same pronunciations on its own clock.

The [correction](protect.py) uses the original speech on stop releases and fricatives. It fades in over the preceding 4 ms and out over the following 12 ms. Overlapping fades take the larger weight. Outside these intervals the decoder samples stay unchanged.

| Setting | Signal inside the interval |
| --- | --- |
| `pr1`, primary | Add the high-frequency part of `fd1` minus `vc1` using a symmetric 97-tap filter at 1.6 kHz. |
| `pr2` | Replace the entire frequency range with `fd1`. |
| `pr3` | Adjust short-time magnitudes above a 1.3 to 1.9 kHz crossover toward `fd1` while retaining decoder phase. Limit the gain to 0.25 through 4. |

[Measure the change from the physical source](release_error.py) with 8 ms Hann windows centered in each event. Average absolute level changes across windows and four bands from 2 to 11.5 kHz, then give each burst or fricative equal weight within its group. These values measure fidelity to `fd1`. Use open transcription separately to measure intelligibility.

| Setting | 554 bursts, dB | 492 fricatives, dB | Whisper edits | Wav2Vec2 edits | UTMOS | Matched UTMOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Voxel reference `sm2` | | | 40 | 103 | 2.886 | 2.910 |
| Joint filter `fd1` | | | 38 | 81 | 2.843 | 2.866 |
| Vocos `vc1` | 3.381 | 1.974 | 36 | 94 | 3.143 | 3.155 |
| High frequencies `pr1` | 0.011 | 0.007 | 34 | 89 | 3.124 | 3.135 |
| Full band `pr2` | 0.003 | 0.001 | 41 | 86 | 3.041 | 3.053 |
| Magnitudes `pr3` | 2.134 | 1.506 | 33 | 87 | 3.140 | 3.151 |
| Kokoro bf_emma | | | 14 | 44 | 4.318 | 4.320 |

On 559 words, `pr1` retained 92.7% of the predicted quality gain that `vc1` had over `sm2`. Compared with `vc1`, mean UTMOS fell 0.019 points (paired 95% interval −0.028 to −0.010), or 0.020 after level matching and edge trimming (−0.032 to −0.008). Both means met the 0.03 loss limit. The matched interval includes slightly larger losses. Against `sm2`, the gain was 0.238 (0.198 to 0.279). The correction added 1.19 ms per second of speech to the warm render on the CPU workers.

Whisper tiny.en counted 17 edits for both `vc1` and `pr1` on the first panel. On the second, edits fell from 19 to 17. The combined word error rate change was −0.36 percentage points (−1.77 to +0.92). Normalizing spellings and numbers gave the same counts. Dictionary consonant edits from the Whisper transcripts fell from 35 to 33 out of 1,453 reference consonants. Kokoro had 15. The pronunciation dictionary lacked two transcript words for `vc1`, one for `pr1`, and one for Kokoro.

The high-frequency correction passed the acoustic preservation test. The recognition change remains uncertain. For example, Whisper recovered “closed our garage” but changed “delayed” to “to lay” on another sentence. Full-band replacement reproduced more of the source energy and lost 0.102 UTMOS points. The magnitude correction kept more predicted quality but left larger energy differences. The two alternatives were diagnostic. None of these measures establishes listener preference.

### Check for regressions

On 194 repeated prompts, Whisper counted six fewer edits with `pr1` than with `vc1`. Wav2Vec2 counted nine more. Each cell below lists Whisper edits followed by Wav2Vec2 edits. Keep these prompts separate from the two new panels.

| Voice | 96 sentences | 50 rare targets | 24 stop probes | 24 phrases |
| --- | ---: | ---: | ---: | ---: |
| Voxel reference `sm2` | 20 / 62 | 114 / 131 | 4 / 21 | 5 / 24 |
| Vocos `vc1` | 19 / 64 | 104 / 128 | 6 / 23 | 6 / 25 |
| High frequencies `pr1` | 17 / 66 | 102 / 132 | 5 / 27 | 5 / 24 |

All 240 singing output hashes matched the [previous reconstruction study](https://github.com/vaportown/voxel/pull/37) across 48 scores and five settings. The correction remains optional for speech. Neither default voice changed.

### Recompute scores or try a new line

Download `research-phase-fieldprotect` and `research-phase-fieldretain` and put their reports alongside the [pinned dictionary](https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict). The [scorer](protect_audit.py) takes 2,000 paired draws of whole sentences within each panel and group. The [secondary scores](consonant_audit.py) normalize selected spellings and small numbers across all voices. Compare dictionary consonant sequences with one unmatched symbol per unknown transcript word. Transcripts can miss acoustic distinctions.

```sh
python3.11 -m training.protect_audit fieldprotect.json fieldretain.json cmudict.dict
```

For one Voxel speech WAV on the default clock, supply the same text and dictionary that produced the audio. This example uses the built-in lexicon. The timing check verifies duration and sample rate. Two sentences of the same length can have different consonant times. Use the [Vocos dependencies](../.github/workflows/research.yml) for the last command.

```sh
node speak.mjs "Please put the box on the table." --out line.wav
node training/protect.mjs "Please put the box on the table." line.json
python3.11 -m training.vocoder ./cache line.wav protected.wav --events line.json
```

This example uses the command-line voice. The evaluation used the experimental joint filter and floating-point input. Omit `--events` for Vocos alone. With timing supplied, use `--mode pr2` or `--mode pr3` to try the two alternatives.

## Test moving vowels and word boundaries before reconstruction

Run [the speech comparison](https://github.com/vaportown/voxel/actions/runs/51420423077) to measure the two source changes together and separately. All four reconstructed voices use the [same Vocos weights](vocoder.py), [consonant correction](protect.py), and speech clock.

```sh
gh workflow run envelope.yml -f model=phase-nuclei -f runners=4
```

The [first panel](nuclei-lines.json) and [second panel](joins-lines.json) each contain 24 ordinary sentences and 24 with consonant transitions. The [panel test](field-lines.test.mjs) checks the phoneme inventory and excludes three-word sequences in the other panels and the 775 cached training examples. The two panels contain 601 words and 505 word boundaries, including 73 joins between vowels. Kokoro bf_emma takes the same dictionary pronunciations on its own clock.

- `njv` treats the two parts of a [diphthong](nuclei.mjs) as one vowel for aspiration and pitch-cycle averaging. Both controls used to taper to zero at the internal split. Across 168 diphthongs, 503 of the 1,821 frame centers at least 30 ms inside the vowel fell in that zero region. The continuous gate stays open there. Vowels in separate syllables keep separate gates.
- `njw` marks word starts with the tokenizer. A second prediction resets the spectral history and the contrast smoother at those boundaries and sets phrase onset and release flags. It keeps the local phone and contact features. A cosine fade blends up to 40% of the level-adjusted spectral difference into each side over 60 ms. Limit each band to 3 dB of change and match frame power. The renderer adds no pauses.
- `nj1` applies both changes. Compare it with `pr1` as specified [before evaluation](https://github.com/vaportown/voxel/pull/39). Compare their inputs `nj0` and `fd1` separately to measure the effect before reconstruction.

| Voice | Whisper edits | Wav2Vec2 edits | UTMOS | Matched UTMOS |
| --- | ---: | ---: | ---: | ---: |
| Voxel reference `sm2` | 47 | 128 | 2.767 | 2.793 |
| Joint filter `fd1` | 44 | 117 | 2.714 | 2.741 |
| Joint filter with both source changes `nj0` | 44 | 116 | 2.744 | 2.772 |
| Prior reconstruction `pr1` | 42 | 130 | 2.963 | 2.985 |
| Continuous diphthongs `njv` | 42 | 133 | 2.990 | 3.009 |
| Word boundaries `njw` | 41 | 128 | 2.969 | 2.988 |
| Both changes `nj1` | 41 | 131 | 2.996 | 3.014 |
| Kokoro bf_emma | 20 | 51 | 4.310 | 4.314 |

Predicted quality rose on both panels. The combined source change gained 0.030 UTMOS points before reconstruction (paired 95% interval 0.021 to 0.041) and 0.033 after reconstruction (0.011 to 0.055). After matching levels and trimming edge silence the gain was 0.029 (0.007 to 0.052). These estimates do not establish listener preference. Comparing each change separately with `pr1` gave 0.027 for diphthongs (0.009 to 0.047) and 0.006 for word boundaries (−0.005 to 0.017). These are diagnostic intervals without adjustment for multiple comparisons. On the 15 sentences without diphthongs, the gate change preserved the measured signal levels, quality scores, and transcripts.

Whisper tiny.en edits changed from 13 to 11 on the first panel and 29 to 30 on the second. Wav2Vec2 edits went from 68 to 71 and 62 to 60. The paired change in Whisper word error rate was −0.17 percentage points (−0.67 to +0.34). The combined voice remained 3.49 points above Kokoro (1.30 to 5.90). The recognition test required fewer Whisper edits on both panels, an interval below zero, and no increase in pooled Wav2Vec2 edits. The combined voice failed all three criteria.

The [transcript diagnostics](join_audit.py) compare dictionary vowel sequences without stress, count adjacent word pairs, and check words containing a diphthong. Cap matches at each sentence's reference counts. A missing pair can follow from a single word substitution. These scores cannot locate acoustic boundaries.

| Voice | Vowel edits out of 844 | Missing pairs out of 505 | Diphthong words matched out of 165 |
| --- | ---: | ---: | ---: |
| `pr1` | 23 / 105 | 57 / 160 | 153 / 134 |
| `njv` | 24 / 106 | 57 / 162 | 153 / 134 |
| `njw` | 22 / 113 | 55 / 164 | 153 / 132 |
| `nj1` | 23 / 110 | 55 / 164 | 153 / 131 |
| Kokoro bf_emma | 15 / 33 | 27 / 62 | 160 / 152 |

Each cell lists Whisper followed by Wav2Vec2. An unknown word contributes one unmatched vowel symbol. For `pr1`, the dictionary lacked 4 / 42 transcript words. For `nj1` it lacked 4 / 47 and for Kokoro 5 / 11. Whisper recovered “soup” from “suit” and restored a missing “shoes” but lost the ending of “agreed” on the second panel.

### Check repeated prompts and singing

Each cell gives Whisper / Wav2Vec2 word edits. Keep the 194 repeated prompts separate from the new panels.

| Voice | 96 sentences | 50 rare targets | 24 stop probes | 24 phrases |
| --- | ---: | ---: | ---: | ---: |
| `pr1` | 17 / 66 | 102 / 132 | 5 / 27 | 5 / 24 |
| `nj1` | 16 / 67 | 105 / 133 | 5 / 27 | 7 / 27 |

The 194 `pr1` transcripts from each recognizer matched the [prior run](https://github.com/vaportown/voxel/actions/runs/51416357631). Durations matched. Reconstructed levels varied slightly between runs, with maximum absolute differences below 0.000056 for peak and 0.000000020 for RMS on a unit scale. All 240 singing hashes matched across 48 cases and five settings.

The public CPU workers took 230 ms per second of speech with `pr1`, 256 with `njv`, 313 with `njw`, and 307 with `nj1`. These observations include reconstruction in a fixed evaluation order. They exclude Vocos loading, audio file transfers, and text processing. The first source render includes lazy initialization of predictor and filter weights. The extra spectral prediction costs time and gave mixed recognition results. Keep the changes experimental and leave the speech and singing defaults unchanged.

### Recompute the speech comparisons

Download `research-phase-fieldnuclei` and `research-phase-fieldjoins`. Place their reports and [CMUdict](https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict) in the repository root. Run the [paired scorer](nuclei.py) with Python 3.11.

```sh
python3.11 -m training.nuclei fieldnuclei.json fieldjoins.json cmudict.dict
```

Read `combined.paired.pr1` for the effect of the source changes. The scorer resamples whole sentences 2,000 times within each panel and group. Use `combined.diagnostics` for the separate source and single-factor comparisons. The separate `gapClosure` entry compares with `sm2`. The `voxel-examples` artifact includes seven Voxel versions of the four statements at positions 0, 2, 24, and 26 in the first panel.

## Render the experimental singing voice

Use `lowNotch` to reduce energy between harmonics in sustained high vowels. The renderer follows the oscillator through slides and vibrato, subtracts the fractional components below the third harmonic, and matches sustained vowel energy. The command runs offline from a source checkout with Node.js.

```sh
node training/lyric-replay.mjs take.wav '@104 F4 sing G4 me A4:1.5 home G4 - R:.5 E4 in F4 the A4:2 star G4:2 light'
```

Choose a new file path for every take. Pass `upper` as the last argument to hear the preceding cycle filter, or `speechCore` for the reference before pitch correction. Import `renderLyric(line, voice)` from [lyric-replay.mjs](lyric-replay.mjs) for a 24 kHz mono buffer. These research settings render a whole score at once.

The [initial run](https://github.com/vaportown/voxel/actions/runs/51356810069) compared three filters. Select the lowest mean word error rate across both recognizers plus half the pitch failure rate. A pitch window fails if Praat misses voicing or the error exceeds six semitones. The [second run](https://github.com/vaportown/voxel/actions/runs/51357824682) kept `lowNotch` fixed and changed both the melody and the 12 lyrics. Each panel used two registers, two durations, and a tied final note.

| Panel | Praat failures, upper → lowNotch | Independent tracker failures | Wav2Vec2 edits | Whisper edits |
| --- | ---: | ---: | ---: | ---: |
| Development | 419 → 241 of 2,020 | 317 → 215 | 146 → 143 | 59 → 59 |
| New lyrics | 698 → 307 of 1,972 | 449 → 226 | 116 → 114 | 37 → 38 |

Both pitch trackers found fewer failures on all 12 new lyrics. The Praat failure rate fell 19.8 percentage points, with a paired 95% interval of 13.0 to 27.1 points. Resample the 12 lyrics as groups to keep repeated words, tempos, and overlapping windows together. Both recognizers' intervals for the word error change include zero. The `speechCore` reference had more pitch failures (1,342) and fewer lyric edits (101 and 23) than either filtered voice on this panel. These scores cannot establish a listener preference.

On [12 additional lyrics](https://github.com/vaportown/voxel/actions/runs/51358767869), extending the subtraction to lower pitches cut Praat failures in the low register from 83 to 13 of 983 windows. High-register failures stayed at 150 of 983. Wav2Vec2 and Whisper counted 111 and 25 edits respectively for all three depths. Pass `halfDepth` or `fullDepth` to the replay command to try those settings. This panel informed the choice of depth.

On [12 new lyrics and a different melody](https://github.com/vaportown/voxel/actions/runs/51362576727), the fixed `fullDepth` setting reduced low-register failures from 86 to 2 of 1,036 windows. Eight lyrics improved and four tied. The reduction was 8.1 percentage points, with a paired 95% interval of 4.2 to 12.4 points. The independent tracker counted 264 and 106 failures. Sustained level differed by less than 0.001 dB on each of the 48 takes.

Across both registers, Wav2Vec2 edits rose from 155 to 156 and Whisper edits fell from 44 to 40 on 240 words. Both word error intervals include zero. High-register results differed by tracker. Praat flagged 121 of 1,036 windows for both settings. The independent tracker flagged zero for both. A pitch track alone cannot tell us which take a listener would prefer.

```sh
node training/lyric-replay.mjs low.wav '@104 F3 sing G3 me A3:1.5 home G3 - R:.5 E3 in F3 the A3:2 star G3:2 light' fullDepth
```

## Measure the transition into a high vowel

Use `fullEntry` to smooth voiced onsets on notes at F4 and above. The filter mixes samples from one oscillator cycle before and after each sample, with a taper at both edges. It acts on the final sonorant and up to 30 ms of the vowel. The renderer matches entry energy subject to gain and peak limits. It leaves the measured sustained vowel samples alone.

```sh
node training/lyric-replay.mjs high.wav '@104 F4 sing G4 me A4:1.5 home G4 - R:.5 E4 in F4 the A4:2 star G4:2 light' fullEntry
```

The [diagnostic](https://github.com/vaportown/voxel/actions/runs/51365066611) reused the previous 12 lyrics and compared three corrections against `fullDepth`. Score 40 ms windows centered 10 ms into each vowel that follows a voiced sonorant within the same syllable. Smoothing the consonant alone left 57 of 60 high entries outside the Praat pitch tolerance. Extending full smoothing into the vowel reduced failures from 60 to 17 with Praat and from 60 to 20 with the independent tracker. This comparison informed the choice of `fullEntry`.

The [confirmation test](https://github.com/vaportown/voxel/actions/runs/51366258265) used a different melody and 12 new lyrics. The 144 entries include equal numbers of /m/, /n/, /ɹ/, /l/, /w/, and /j/ at each register and duration.

High-register attack failures fell from 72 to 31 of 72 with Praat and from 72 to 27 with the independent tracker. The paired 95% intervals for the reductions were 37.5 to 75.0 and 47.2 to 77.8 percentage points respectively, grouping by lyric. Low-register transcripts and pitch tracks matched the reference.

On the same high notes, Praat sustained failures went from 124 to 99 of 876. The independent tracker flagged two windows under each setting. The sustained audio windows were unchanged. Praat uses the whole take to estimate pitch, so a different onset can affect the track beyond the edited samples.

Across 248 words in both registers, Wav2Vec2 edits went from 96 to 106 and Whisper edits went from 36 to 37. Both paired intervals for the error rate change include zero. Keep the correction optional given the extra lyric edits. The singing comparison uses Voxel voices throughout.

## Test vowel identity and stop releases

Use [the frozen selection](word-choice.json) to replay one diagnostic against `sm2`. The [fit](https://github.com/vaportown/voxel/actions/runs/51362576727) estimated 15 vowel profiles from 44,882 interior frames of the cached training split. Remove level and spectral tilt, smooth over five mel bands, and weight by approximate inverse duration. The renderer skips missing profiles, including /ɒ/. Each vowel correction preserves frame power, with a 4 dB limit per band. A separate intervention transfers energy between adjacent frames at a stop release.

The [development sweep](https://github.com/vaportown/voxel/actions/runs/51363571346) tested four vowel corrections, four stop corrections, and two combinations. Require fewer total edits than `sm2`, no increase on either recognizer, and at most 0.03 loss in mean predicted quality. None qualified on the 48 development sentences. The fallback ranking selected `wb0` for diagnosis. It transfers high-frequency energy into an undamped stop burst. Its 32 and 19 edits exceeded the 31 and 18 for `sm2`.

| Voice on [48 new sentences](https://github.com/vaportown/voxel/actions/runs/51364520429) | Wav2Vec2 edits | Whisper edits | Mean UTMOS |
| --- | ---: | ---: | ---: |
| rp2 | 56 | 19 | 2.737 |
| sm2 | 55 | 18 | 2.790 |
| wb0 | 55 | 20 | 2.790 |
| Kokoro bf_emma | 30 | 3 | 4.317 |

The reference contains 290 words. The panel includes 16 ordinary sentences, 16 with stop clusters, and 16 with a polysyllabic target. Both extra Whisper edits for `wb0` occurred on “Trot around the field before jumping.” Mean UTMOS differed from `sm2` by −0.00056, with a paired 95% interval from −0.00113 to 0.00001. Matching active level and padding gave 2.813 for both. Predicted quality fell short of Kokoro on all 48 sentences.

On the [96-sentence benchmark](https://github.com/vaportown/voxel/actions/runs/51364520429), `sm2` scored 62 and 20 edits, compared with 61 and 20 for `wb0`. Across 194 regression prompts, total edits fell from 381 to 377. Each voice recovered 11 of 50 rare targets with Wav2Vec2 and 13 with Whisper. Keep `sm2` as the reference for further research.

The `wb0` render took 131 ms on average for 2.09 seconds of audio over four warm runs of one sentence on a hosted CPU. Breath, effort, tract scale, and roughness each moved their signal measurement in the requested direction on eight vowels. The probes measure acoustic changes and cannot establish how independently a listener perceives the controls.

On the [same 50 rare sentences](https://github.com/vaportown/voxel/actions/runs/51365066611), Voxel and Kokoro received the same pronunciation choices, including numbered dictionary variants and compound words. Scoring used the normalized text. Both Voxel settings reproduced every transcript from the regression run.

| Voice | Wav2Vec2 edits | Whisper edits | Exact targets recovered by Wav2Vec2 | Exact targets recovered by Whisper |
| --- | ---: | ---: | ---: | ---: |
| sm2 | 131 | 114 | 11 | 13 |
| wb0 | 130 | 112 | 11 | 13 |
| Kokoro bf_emma | 95 | 66 | 10 | 18 |

Count a target as recovered when at least one recognizer returns the exact word or phrase. Neither recognizer recovered 29 targets on either `sm2` or Kokoro. Six more went unrecognized only on `sm2`. Shared misses can reflect the dictionary, synthesis, accent, transcription, or spelling. Use this comparison to prioritize investigation. These counts cannot measure English coverage.

Choose `phase-timbre` in the manual workflow to fit the vowel profiles and test low-register singing. Use `phase-diction` for selection on retired text, `phase-wordcheck` for the paired speech tests, `phase-onsets` for the rare-word and singing diagnostics, and `phase-landing` for singing confirmation. Selection uses the stored profiles and a pinned run. After downloading the `research-phase-diction` artifact into `diction`, verify the choice from the repository root.

```sh
python3.11 -B training/word_select.py diction | cmp - training/word-choice.json
```

## Compare phone corrections on new speech

The [phone classifier](https://github.com/vaportown/voxel/actions/runs/51356259272) trained on 121,727 cached teacher frames. A linear layer estimates 38 phone and release classes from level-normalized spectra and their change over 40 ms. It matched the planned class on 56.5% of 15,501 probe frames. Guessing the most frequent training class matched 8.4%. The [five classifier-guided corrections](phone-guide.mjs) failed to reduce total word edits against `rp2` on the development panel.

The [development ranking](phone-choice.json) selected `sm2` from nine interventions. It blends half the difference in broad spectral shape from a second predictor and uses noise for planned unvoiced regions. The correction preserves frame power and limits movement to 3 dB per band. It runs independently of the phone classifier.

| Voice on [48 fresh sentences](https://github.com/vaportown/voxel/actions/runs/51357824682) | Wav2Vec2 edits | Whisper edits | Mean UTMOS |
| --- | ---: | ---: | ---: |
| m4 | 65 | 34 | 2.552 |
| rp2 | 61 | 34 | 2.710 |
| sm2 | 61 | 33 | 2.755 |
| Kokoro bf_emma | 31 | 10 | 4.308 |

On the 309 fresh words, `sm2` raised predicted quality over `rp2` on 37 of 48 sentences. The mean gain was 0.045 with a paired 95% interval of 0.030 to 0.063. After matching levels and end padding the gain was 0.053. Both word error intervals include zero. The [96-sentence test](https://github.com/vaportown/voxel/actions/runs/51357824682) went from 67 and 20 edits to 62 and 20, but the 50 difficult sentences went from 128 and 105 to 131 and 114. Across all 194 regression prompts the two recognizers counted 379 edits for `rp2` and 381 for `sm2`.

The [control run](https://github.com/vaportown/voxel/actions/runs/51359063111) compares `sm2` with `st0`, which shifts vowel energy before projecting the pitch. At 200 Hz, `st0` moved the scale measurement in the requested direction on eight of eight vowels, up from zero. Breath, effort, and roughness each passed all eight probes for both settings. All 45 neutral waveforms matched byte for byte. Both voices passed 72 envelope-direction checks at four other pitches. These tests check signal changes. They cannot establish perceived independence.

Use `phase-phonetics` for the classifier fit, `phase-articulate` for development, `phase-verify` for the paired speech and lyric tests, `phase-registers` for the low-register experiment, and `phase-tract` for the control run. The evaluation jobs use the saved classifier and retained model artifacts. Those upstream artifacts can expire. The singing replay uses the bundled model profiles.

## Choose a training batch without listening to clips

Run the [manual workflow](../.github/workflows/envelope.yml) with `audit` to find missing sounds and check the controls. Choose `judge` to fit and score a /p/ correction. Choose `adapt` to train the last spectrum layer on the first 75 selected pronunciations or [extend the pilot](#measure-300-more-pronunciations). Choose `heldout` to compare the saved profiles on 50 new sentences. Use `phrases` to [train on connected phrases](#train-on-connected-phrases) and `research` to [compare acoustic changes in parallel](#compare-acoustic-changes-in-parallel).

```sh
gh workflow run envelope.yml -f model=audit
```

Each job uses one standard Linux runner in a public repository. The audit has a three-minute limit. The training and recognition options have ten minutes each and limit numerical libraries to one thread per process. No job schedules another run, installs weights, or calls a paid model API. Download the artifacts within one day.

### Check controls and pick new pronunciations

The [audit](https://github.com/vaportown/voxel/actions/runs/51234316367) took 11 seconds on its runner. Its `coverage` artifact includes the full ranking, the first batch of IPA drills, phonetic counts, and two control reports. To reproduce it locally, [download CMUdict](../README.md#prepare-english-lyrics-offline) first. Choose a new output path for the plan.

```sh
node training/auto-listen.mjs 1729
node training/english-coverage.mjs ../cmudict.dict --plan ../plan.json
node training/drills.mjs ../cmudict.dict ../plan.json 75
```

[Check four controls](auto-listen.mjs) by changing one setting at a time. Each of eight held vowels gets a random setting and a balanced assignment of the changed clip to A or B. Score the direction of one [acoustic measurement](#measure-filtered-voice-quality) before reading the answer. A change within the configured tolerance counts as a tie. At 200 Hz, 32 of 32 Source changes and 31 of 32 singing changes moved in the expected direction. One sung formant shift moved the centroid the other way. All 64 same-setting feature comparisons tied across 16 repeated renders. These tests detect signal changes. They cannot establish perceived differences or naturalness.

[Count sounds and contexts](english-coverage.mjs) from the 410 acoustic training lines against 135,158 vowel-bearing [CMUdict pronunciations](https://github.com/cmusphinx/cmudict). Eight entries had no vowel. Each pronunciation variant counts once. Join adjacent syllables within a word. Count diphthongs and affricates as single units. Ignore stress labels after mapping vowels. The occurrence column weights each sequence by its count in the dictionary, which differs from conversation frequency.

| Within-word sequence | Distinct types seen | Types seen at least three times | Occurrences of seen types |
| --- | ---: | ---: | ---: |
| Single sound | 41 / 41 | 41 | 100% |
| Two sounds | 532 / 1,396 | 379 | 84.1% |
| Three sounds | 749 / 19,797 | 307 | 21.2% |

Unaided speech lookup matched a dictionary variant on 21,471 of 125,120 eligible headwords (17.2%). That includes 385 matches from 402 entries read without guessing and 21,086 matches from 124,473 guesses. Another 245 spellings failed. This checks exact sound sequences for individual spellings. It cannot predict sentence accuracy, context-dependent readings, or other accents.

The ranking picks the pronunciation adding the most missing sequence types at each step. It favors long words. At the same budget of 409 syllables, the first 75 choices add 210 pairs and 736 triples. One seeded random draw of 163 pronunciations adds 105 pairs and 507 triples. The ranking counts potential training examples. Each context needs further testing after fitting.

| Coverage target | Additional pronunciations in this order | Additional syllables |
| --- | ---: | ---: |
| 95% of pair occurrences | 75 | 409 |
| 95% of distinct pairs | 1,480 | 5,131 |
| 95% of triple occurrences | 3,316 | 9,990 |
| All distinct pairs | 4,925 | 13,778 |
| 95% of distinct triples | 8,281 | 21,947 |
| 19,794 of 19,797 distinct triples | 9,267 | 24,400 |

Three triples occur only outside the accepted spelling format. The estimates exclude word boundaries, regional variants outside the dictionary, prosody, and sung delivery. The plan measures first exposure. It gives no threshold for mastering a sound.

### Fit the release of /p/

```sh
gh workflow run envelope.yml -f model=judge
```

[Fit the blend](coda.py) between the filtered and physical signals during lip closure and release. Fit separate pairs of weights for phrase endings and linked speech. Test nine settings per context on 24 CMUdict sentences. Rank by missing target words, then sentence word edits, then mean length-normalized Wav2Vec2 loss. A target counts if the transcript contains that word. Keep the timing, accent, and spectrum weights fixed.

The [run](https://github.com/vaportown/voxel/actions/runs/51233553688) took 4 minutes and 36 seconds. It chose physical fractions of 1 and 0.5 at phrase endings and 0.5 and 0 in linked speech. On 24 other sentences with 12 disjoint target words, Wav2Vec2 target hits rose from 9 to 11. Whisper tiny.en stayed at 17. Neither recognizer used reference text for decoding.

| Word edits | Source | Experimental blend |
| --- | ---: | ---: |
| Wav2Vec2, 152 probe words | 35 | 28 |
| Whisper, 152 probe words | 16 | 16 |
| Wav2Vec2, 658 regression words | 84 | 84 |
| Whisper, 658 regression words | 27 | 27 |

The paired 95% bootstrap interval for Wav2Vec2 on the probe spans −9.68 to +0.63 percentage points. The result is inconclusive. The regression set reuses the 96 sentences that motivated the experiment. Only eight renders changed, so each recognizer processed 104 clips instead of 192. Inspect the transcripts in `coda-report.json`. The fitted blend is experimental.

### Reuse teacher features for acoustic training

```sh
gh workflow run envelope.yml -f model=adapt
```

[Generate aligned Kokoro features](adapt.py) on the first 75 ranked pronunciations. Reserve the next 25 for 12 drill probes. Score ordinary speech on 32 separate sentences from [unseen](unseen.json) and [novel](novel.json). The [ridge fit](ridge.py) updates 3,880 of 56,952 parameters. It freezes the hidden layers and penalizes changes to the last layer, including biases, by 0.05 times the training frame count. Compare the quantized candidate with the original on mean absolute error across 40 bands. Only a reduction on both probe sets triggers transcription of the 24 and 96 sentences.

To include 410 earlier examples, pass `-f replay=RUN_ID` with a successful Contacts run while its two feature artifacts are available. The input fingerprint must match the [410 training lines and 32 ordinary probes](https://github.com/vaportown/voxel/actions/runs/51225475309). This also reuses those probes. They stay outside the fit. The `adaptation` artifact contains the weights, acoustic scores, and any transcription report. Extract `ridge-features` into a scratch directory to repeat the fit with Python 3.11, NumPy, and CPU PyTorch.

```sh
python training/ridge.py ../ridge-features
```

The command writes `adapted.json` and `ridge.json` in the extracted directory. It needs no teacher checkpoint, recordings, or recognizer. Use a separate copy to preserve earlier results.

[Training only on the new drills](https://github.com/vaportown/voxel/actions/runs/51235050024) reduced error on the 25 other pronunciations and increased error on ordinary sentences. The workflow skipped transcription. [Including the earlier training examples](https://github.com/vaportown/voxel/actions/runs/51235963418) lowered error on both sets. The fit used 68,647 training frames. All 7,657 probe frames stayed separate.

| Mean absolute error | Original | Drills only | With earlier examples |
| --- | ---: | ---: | ---: |
| 12 drill probes | 5.7187 dB | 5.5165 dB | 5.6730 dB |
| 32 sentence probes | 4.3657 dB | 4.4883 dB | 4.3477 dB |

On the 24 /p/ sentences, word edits fell from 35 to 30 with Wav2Vec2 and from 16 to 15 with Whisper. On the reused 96 sentences, Wav2Vec2 went from 84 to 83 edits and Whisper stayed at 27. Wav2Vec2 improved on four sentences and regressed on two. The paired 95% interval for its word error rate change spans −1.05 to +0.76 percentage points. Exact Wav2Vec2 transcriptions fell from 45 to 44. Both recognizers missed “stop” in all three regression sentences with either voice. Keep this profile experimental.

The first run took 140 seconds, including 84.4 seconds for feature preparation and 27 ms for the output layer update. The run with earlier examples took 297 seconds including transcription and artifact upload. Its output update took 283 ms. These single-run timings exclude queue time. The fitting measurements exclude file loading and evaluation.

To try a candidate without installing it, extract `adaptation` into a scratch directory. Choose a new WAV path.

```sh
node training/preview.mjs ../adaptation/adapted.json 'Did the driver miss our stop?' ../candidate.wav ../cmudict.dict
```

### Measure 300 more pronunciations

The [continuation](https://github.com/vaportown/voxel/actions/runs/51239104001) took 5 minutes 50 seconds on one standard Linux runner. It preserved all 68,647 training frames from the [75-pronunciation pilot](https://github.com/vaportown/voxel/actions/runs/51235963418) and added 24,277. Only the 300 training pronunciations at ranks 101–400 and 50 probes at ranks 401–450 needed new teacher features. The 25 probes at ranks 76–100 stayed out of training. The fit used the same frozen hidden layers and original output weights as its starting point. It took 0.377 seconds to update the 3,880 output parameters.

| Acoustic test | Pilot | With 300 more |
| --- | ---: | ---: |
| 50 fresh pronunciations in 22 drills | 5.5407 dB | 5.4533 dB |
| 25 earlier pronunciations in 12 drills | 5.6730 dB | 5.5743 dB |
| 32 ordinary sentences | 4.3477 dB | 4.3303 dB |

All 22 new drills had lower mean absolute error across 40 bands. The frame-weighted change was −0.0874 dB. A 95% bootstrap interval from 10,000 paired draws of whole drills spans −0.100 to −0.075 dB. These numbers measure agreement with the teacher.

A separate 79-second [recognition run](https://github.com/vaportown/voxel/actions/runs/51240221905) placed each of the 50 reserved pronunciations in [a new sentence](heldout.json). It used the specified dictionary variants for playback and split hyphenated words for scoring. The list includes names and uncommon spellings. Compare the two profiles within each row. The other two sets repeat earlier tests.

| Word edits | Pilot | With 300 more | Paired 95% interval for change in word error rate |
| --- | ---: | ---: | ---: |
| Wav2Vec2, 50 fresh sentences | 132 | 138 | −0.29 to +3.83 pp |
| Whisper, 50 fresh sentences | 112 | 110 | −2.60 to +1.16 pp |
| Wav2Vec2, 24 /p/ sentences | 30 | 31 | −1.92 to +4.00 pp |
| Whisper, 24 /p/ sentences | 15 | 15 | −1.99 to +1.96 pp |
| Wav2Vec2, 96 regression sentences | 83 | 81 | −0.92 to +0.30 pp |
| Whisper, 96 regression sentences | 27 | 28 | −0.62 to +1.08 pp |

The intervals use 2,000 paired resamples of whole sentences and report percentage points. All include zero. On the 342 fresh words, neither recognizer recovered any additional target spellings. Wav2Vec2 matched the same 9 of 50 target words. Whisper dropped from 10 to 8, losing “flavorists” and “unreliability.” Exact spelling penalizes plausible transcriptions of unfamiliar names. These results support keeping the candidate experimental.

#### Estimate remaining English coverage

The 607 training rows cover all 41 mapped sounds. The 300 additions increased pair coverage from 742 to 1,050 distinct types and triple coverage from 1,485 to 3,404. Counting within words across 135,158 dictionary pronunciations gives the following estimates. Exclude both reserved ranges and continue at rank 451. The percentages in the third column weight each context by its dictionary count.

| Sequence | Distinct types seen | Occurrences covered | More pronunciations for 95% of types | More for 95% of occurrences |
| --- | ---: | ---: | ---: | ---: |
| Two sounds | 1,050 / 1,396 (75.2%) | 99.1% | 1,336 | 0 |
| Three sounds | 3,404 / 19,797 (17.2%) | 61.6% | 7,963 | 3,374 |

Only 387 triple types appear at least three times in training. Even the remaining 8,817 entries leave two pairs and 129 triples unseen when the probes stay reserved. Preparing 1,359 new syllables took 151.7 seconds. At that rate the 9,406 additional syllables for 95% of triple occurrences would take about 18 runner minutes for features alone. Exclude setup, further probes, and transcription from that estimate. Dictionary coverage cannot establish conversational accuracy, perceived quality, or singing performance.

#### Reuse the saved profiles

While the one-day artifacts are available, the manual workflow accepts `model=adapt` with `previous=51235963418` for this continuation. The [cache checks](replay.py) pin the pilot, frozen weights, plan, and feature bytes. To score the saved profiles without training, run the following command.

```sh
gh workflow run envelope.yml -f model=heldout -f previous=51235963418 -f candidate=51239104001
```

The `heldout` artifact contains the transcripts and candidate digest. In both continuation reports, `source` refers to the pilot and `fitted` to the new profile. To repeat the comparison offline from the combined `ridge-features`, pass `--previous` to [ridge.py](ridge.py) with a directory containing the pilot’s `adapted.json`. Keep the pilot in a separate directory. The combined cache stores the 22 new probes before the 12 earlier drills and 32 ordinary sentences. All 11,377 probe frames remain outside the fit.

### Train on connected phrases

Use the saved [300-pronunciation run](https://github.com/vaportown/voxel/actions/runs/51239104001) as the reference while its one-day artifacts are available.

```sh
gh workflow run envelope.yml -f model=phrases -f previous=51239104001
```

The [phrase run](https://github.com/vaportown/voxel/actions/runs/51241943559) added 168 short sentences to 607 cached training rows. The [corpus](phrases.json) assigns eight examples to each of 21 words. Each word occurs at the beginning, middle, and end of a sentence. The [pronunciation checks](phrases.mjs) require a following vowel, fricative, stop, and pause across the examples. For example, compare “Wrap each gift in paper,” “Wrap some bread for the journey,” “Can you wrap both presents?” and “Which parcel should I wrap?”

The batch used 1,119 training syllables. The 24 new probes add 160 separate syllables. The [fit](ridge.py) kept both hidden layers frozen and solved once for the output projection using the same starting weights as before. The previous fitted profile served as the reference for scoring. This measures the effect of adding these examples to that cache. It cannot isolate the benefit of phrases versus more training data.

The [tests](phrases.test.mjs) exclude three-word sequences shared with the four recognition sets. The 24 new phrases use four sentences each for “bump,” “switch,” “trunk,” “tap,” “brush,” and “stamp.” Training excludes those exact spellings. Related forms such as “brushed” can occur. The 96 benchmark sentences, 50 rare-word sentences, and 24 /p/ sentences repeat earlier evaluations.

Counting mapped phone pairs across word boundaries gives 568 distinct pairs before training on phrases and 651 afterward. Include boundaries within IPA drills and count hyphenated words as spoken. In the 96 sentences, 408 of 562 boundaries had at least three training examples before the batch, rising to 462. In the 50 rare-word sentences, that count rose from 194 to 224 of 287. This measures exposure.

The connected phrases reduced acoustic error on 23 of 24 new sentences. Recognition gains were small and varied by recognizer. Whisper recovered “stamp” in “She collects every new stamp” and “unreliability” on the 50 rare-word sentences. Wav2Vec2 matched the same target spellings with both profiles. All eight paired word error intervals include zero. Keep the phrase fit experimental.

| Word edits | Saved | With phrases | Paired 95% interval for change in word error rate |
| --- | ---: | ---: | ---: |
| Wav2Vec2, 96 benchmark sentences | 81 | 82 | −0.62 to +0.92 pp |
| Whisper, 96 benchmark sentences | 28 | 25 | −1.23 to 0.00 pp |
| Wav2Vec2, 50 rare-word sentences | 138 | 136 | −2.03 to +0.87 pp |
| Whisper, 50 rare-word sentences | 110 | 108 | −1.48 to 0.00 pp |
| Wav2Vec2, 24 new phrases | 28 | 28 | 0.00 to 0.00 pp |
| Whisper, 24 new phrases | 15 | 14 | −2.29 to 0.00 pp |
| Wav2Vec2, 24 /p/ sentences | 31 | 31 | 0.00 to 0.00 pp |
| Whisper, 24 /p/ sentences | 15 | 15 | 0.00 to 0.00 pp |

Intervals use percentage points and 2,000 paired resamples of whole sentences. The new phrases share six target spellings, so the intervals describe this set. Each of the 24 sentences has one target. The following table counts exact matches anywhere in the transcript.

| New phrases | Wav2Vec2 word edits | Whisper word edits | Wav2Vec2 target hits | Whisper target hits |
| --- | ---: | ---: | ---: | ---: |
| Saved profile | 28 | 15 | 13 | 18 |
| With phrases | 28 | 14 | 13 | 19 |
| Kokoro | 9 | 2 | 24 | 24 |

| Acoustic error | Saved | With phrases |
| --- | ---: | ---: |
| 24 new phrases | 5.1389 dB | 5.1164 dB |
| 32 ordinary sentences | 4.3303 dB | 4.3255 dB |
| 50 pronunciations in 22 drills | 5.4533 dB | 5.4335 dB |
| 25 pronunciations in 12 drills | 5.5743 dB | 5.5477 dB |

Mean absolute error across 40 bands fell by 0.0225 dB on the new phrases. The 95% interval for the change was −0.032 to −0.015 dB across 10,000 paired resamples of the six target words, keeping their four sentences together and weighting by frame count. Among the five frame groups, stop releases had the largest drop, from 7.3939 to 7.3436 dB. They also had the highest remaining error. Those frames cover the full sentences. Agreement with the teacher does not establish naturalness.

The job took 292 seconds on one standard public Linux runner. Feature preparation took 91.1 seconds and the output layer fit took 0.395 seconds. All 92,924 cached training frames matched byte for byte. The 11,377 cached probe frames kept their features and targets. Only their sentence indices changed. The combined archive contains 121,727 training frames and 15,501 probe frames. Both recognizers reproduced all 340 earlier reference transcripts.

In the `adaptation` artifact, `adapt-report.json` calls the saved reference `source` and the phrase fit `fitted`. On the 24 new phrases, `teacher` is Kokoro with `bf_emma` driven by Voxel’s CMUdict phone mapping. That comparison includes the teacher’s own timing. The `ridge-features` archive keeps 775 training rows and 90 probes. The probe order is 24 phrases, 22 later drills, 12 earlier drills, and 32 ordinary sentences. The `advance` flag in `ridge.json` tracks the two older acoustic checks. The phrase run always scores all four recognition sets and leaves the default voice unchanged.

### Compare acoustic changes in parallel

[Run a search](tournament.py) on the [cached phrase features](#train-on-connected-phrases) with one public Linux job for speech candidates and another for acoustic and singing diagnostics. A third job scores two finalists. Each job has a ten-minute limit. The [workflow](../.github/workflows/research.yml) requires the original `ridge-features`, `coverage`, and `adaptation` artifacts from [run 51241943559](https://github.com/vaportown/voxel/actions/runs/51241943559). The hosted copy expires after one day. The validation job depends on the shortlist and can overlap with diagnostics.

```sh
gh workflow run envelope.yml -f model=research
```

For an archived run, download `research-diagnose` and `research-validate` into the same directory. [Recalculate comparisons](rescore.py) from `diagnose.json` and `validate.json` without inference. The output `paired.json` keeps repeated target words and lyrics together in 2,000 paired bootstrap draws. It also reports a secondary edit count after folding a fixed list of spelling variants. The per-sentence intervals in the input files describe individual takes.

```sh
python3.11 training/rescore.py /path/to/results
```

The [eight physical variants](intervene.mjs) and 16 output projections share one speech score and the same projection renderer. Four physical variants shift the predicted release of /p t k/ by up to 10 or 20 ms in either direction. Four vary low-frequency energy during closure or move its onset after an aspirated release. These are spectral changes. The excitation and phone clock stay fixed. The [16 output projections](weight_search.py) fit the output weights and bias from 121,727 cached frames. Combine four frame weightings with two strengths of regularization and an optional penalty on errors in the change between adjacent frames. Keep the earlier fit as a control.

1. Screen on [12 sentences](search-lines.json) with Wav2Vec2. Keep the leading candidate in each group, two more by score, and one seeded draw from the rest. Rank by word edits, then target matches, character edits, and normalized CTC loss.
2. On 28 different sentences, rank the six by summed word edits across Wav2Vec2 and Whisper, then target matches and character edits.
3. Score the two finalists on 194 regression sentences. Reuse the saved phrase model's transcripts after matching the model and inputs by digest and rechecking 12 examples with both recognizers. Lock the challenger with fewer total edits, breaking ties on character edits.
4. Compare that challenger, the earlier phrase fit, the shipped Source voice, and Kokoro bf_emma on 48 sentences with 12 new target words. Use CMUdict for all four and Kokoro's own timing for its reference. These sentences retire from blind testing after this run.

[The parallel run](https://github.com/vaportown/voxel/actions/runs/51245570221) fitted all 16 output layers in 2.22 seconds including process startup. The randomly retained candidate, `w12`, gave stop closures three times and releases eight times the weight of vowel centers. It used a ridge penalty of 0.005 and no derivative penalty. It reached the final alongside `late10`, which delayed the release envelope. The 28 development sentences produced 38 / 24 word edits with the earlier fit, 36 / 22 with the delay, and 33 / 26 with the weighted fit. All pairs below list Wav2Vec2 first and Whisper second.

| Regression set | Words | Earlier phrase fit | Delayed release | Stop-weighted projection |
| --- | ---: | ---: | ---: | ---: |
| 96 benchmark | 658 | 82 / 25 | 83 / 27 | 82 / 25 |
| 50 rare words | 342 | 136 / 108 | 142 / 111 | 138 / 100 |
| 24 /p/ | 152 | 31 / 15 | 35 / 16 | 33 / 15 |
| 24 connected phrases | 136 | 28 / 14 | 33 / 16 | 29 / 13 |

The earlier fit scored 439 edits across all regression sets and both recognizers. The two challengers scored 463 and 435. The search locked `w12` before the fresh test. On the same 96 sentences, [Classic](https://github.com/vaportown/voxel/actions/runs/51225475309) scored 95 / 42 edits, and the [historical comparison](https://github.com/vaportown/voxel/actions/runs/51229016639) reported 84 / 27 edits for Source and 37 / 13 for Kokoro with native British English text processing.

A separate [71-second Classic check](https://github.com/vaportown/voxel/actions/runs/51248024891) used the same 48 prompts and dictionary after selection. Run `gh workflow run envelope.yml -f model=research-classic` to score only the default voice. Its `research-classic` artifact contains `classic.json`.

| Fresh test, 239 words | Word edits | Target hits out of 48 | Exact sentences out of 48 |
| --- | ---: | ---: | ---: |
| Classic default | 104 / 66 | 12 / 19 | 2 / 13 |
| Optional Source | 87 / 71 | 12 / 17 | 5 / 9 |
| Earlier phrase fit | 89 / 88 | 11 / 18 | 4 / 12 |
| Stop-weighted projection | 82 / 86 | 12 / 20 | 5 / 12 |
| Kokoro bf_emma | 20 / 12 | 42 / 41 | 37 / 39 |

Relative to the earlier phrase fit, the challenger improved 9 sentences and regressed on 2 with Wav2Vec2. Whisper improved on 2 and regressed on 1. The 95% intervals for the change in word error rate were −6.28 to 0.00 and −2.93 to +0.84 percentage points, resampling 12 target words with four contexts each.

The [control test](search-controls.mjs) recorded 32 of 32 changes in the predicted direction for the challenger and 32 for the earlier fit. Four warm renders of one 2.09-second sentence averaged 66.7 ms for the challenger and 63.7 ms for the earlier fit on the same Linux runner. These timings exclude text preparation and startup.

**Keep the stop-weighted projection experimental.** Classic remains the default. Source is opt-in. The stop-weighted model tied the earlier phrase fit on the 96 sentences. It made seven fewer Wav2Vec2 errors and two fewer Whisper errors on the 48 fresh sentences, but both intervals included zero. Kokoro retained a large lead. These short sentences concentrate on difficult consonants. They do not estimate English coverage.

One five-word sentence, “She earned a special treat,” produced 24 Whisper edits from repeated letters with both experimental fits and zero with Classic, Source, or Kokoro. Keeping every sentence gives 86 errors for the stop-weighted model, 66 for Classic, and 71 for Source. Omitting that sentence gives 62, 66, and 71 on 234 words. Keep the full result for decisions. Folding spelling variants changed none of the fresh counts. On the 96, the folded counts were 80 / 24 for the challenger and 79 / 23 for the earlier fit.

### Where the speech errors changed

A [diagnostic substitution](intervene.mjs) replaced the predicted 40-band envelope with aligned Kokoro targets on the 24 connected phrases. Voxel supplied the excitation, pitch, timing, and projection in every condition. The control matched the unmodified renderer sample for sample. Smooth the mask over one adjacent frame on each side. A complementary mask replaces everything except the named region. The table counts word edits out of 136 words.

| Region | Only this region, Wav2Vec2 | Only this region, Whisper | All except this region, Wav2Vec2 | All except this region, Whisper |
| --- | ---: | ---: | ---: | ---: |
| Stop closures and bursts | 30 | 11 | 23 | 8 |
| Vowel edges | 28 | 8 | 22 | 6 |
| Other consonants | 25 | 10 | 28 | 9 |
| Vowel centers | 28 | 13 | 19 | 6 |

The phrase fit made 28 and 14 edits. Replacing all regions gave 21 and 6. The [original teacher audio](#train-on-connected-phrases) scored 9 and 2. Replacing consonants and vowel edges together fixed more sentences than it damaged, 9 to 1 on Wav2Vec2 and 5 to 1 on Whisper. Replacing only non-stop consonants recovered “trunk” in all four contexts on both recognizers, up from two each. The substitution affected the entire sentence. It cannot isolate /r/ from the surrounding sounds or supply a deployable correction. Only six target words contributed to the comparison.

### Which filter carries the lyrics

[Cross two filters](crossover.mjs) at full strength on 16 lyrics, each sung at F3 and F4 with 270 and 560 ms notes. Keep consonants and the nearest 30 ms of the vowel together. Fade to the center filter over the next 60 ms. Word edits cover 340 words. Pitch and level changes are means across 64 takes. Pitch tracking searches within two semitones of the score and cannot detect octave errors. Ripple measures the mean absolute level change over a 20 ms hop inside held vowels.

| Consonants and edges | Vowel centers | Wav2Vec2 edits | Whisper edits | Pitch error in cents | Ripple in dB |
| --- | --- | ---: | ---: | ---: | ---: |
| Singing | Singing | 193 | 78 | 10.5 | 0.73 |
| Speech | Singing | 197 | 77 | 11.1 | 0.62 |
| Singing | Speech | 189 | 48 | 14.9 | 0.53 |
| Speech | Speech | 180 | 51 | 15.0 | 0.41 |

With singing edges, switching to speech vowel centers improved Whisper on 18 takes and hurt it on 4. The 95% interval for the word error change runs from −13.4 to −4.4 percentage points when resampling entire lyrics. Wav2Vec2 improved on 15 and regressed on 15, with an interval from −6.9 to +4.5 points. Of the 30 fewer Whisper errors, 24 came from the 560 ms notes. The speech centers also raised average sustain level by 2.2 dB and increased measured pitch error. Test level-matched vowel centers on new lyrics before drawing conclusions about the filter. No listener preference was measured.

### Compare temporal and excitation models

[Run the speech and singing experiments](../.github/workflows/research.yml) on standard public Linux runners. Two speech branches fit independent corrections, then evaluate their finalists as soon as they are ready. Singing runs in parallel. The last speech job waits for all four finalists.

```sh
gh workflow run envelope.yml -f model=lab
```

The [six jobs](https://github.com/vaportown/voxel/actions/runs/51249788740) have a ten-minute limit each. The workflow requires the [phrase features](https://github.com/vaportown/voxel/actions/runs/51241943559) and the [previous challenger](https://github.com/vaportown/voxel/actions/runs/51245570221). The hosted artifacts expire after one day. The previous challenger is the stop-weighted projection called `w12` in the earlier search. The [ledger](lab_ledger.py) keys each variant by run and name because identifiers repeat across rounds.

For saved artifacts, put the earlier `research-search` and `research-validate` files together in one directory. Extract `research-lab-final` to a second directory. Build the cumulative speech ledger without loading the voices or either recognizer.

```sh
python3.11 training/lab_ledger.py previous final > experiments.jsonl
```

Both branches use the same frozen projection and 121,727 cached training frames. The last 32 ordinary probes supply the acoustic development scores. They never supply gradients.

- The [temporal model](lab_fit.py) learns corrections from neighboring spectra, the current spectrum, and 64 transition cues. Two output heads share 48 hidden units. One emphasizes consonants and vowel edges. Compare 32 residual settings, 32 settings for how far and in which direction to look, and 32 mixtures of the two heads, including extrapolations.
- The [source model](lab_source.py) learns amplitudes for 12 harmonics and five noise bands through a differentiable frequency analysis. It also learns a correction to the 40 predicted bands. The cache lacks waveform phase and fundamental frequency. The training approximation uses 175 Hz. The [renderer](lab-source.mjs) follows the oscillator at playback. Compare eight source mixtures, eight correction settings, and eight attempts to reverse the spectral smoothing from overlapping filters. Phase variants tie in the acoustic approximation.

[Selection](lab.py) keeps 13 settings by acoustic rank within each family and makes three seeded draws from the rest. Evaluate 16 variants on 24 inspected prompts from the previous round. Keep two finalists from each branch. For selection, cap each sentence's word edits at its reference length to limit the influence of decoder repetitions. Break ties by missed targets, uncapped word edits, then character edits. The tables report uncapped counts, Wav2Vec2 first and Whisper second.

| Model | 96 benchmark | 50 rare words | 24 /p/ | 24 connected phrases | Total edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen phrase fit | 82 / 25 | 136 / 108 | 31 / 15 | 28 / 14 | 439 |
| Temporal residual, r26 | 76 / 24 | 133 / 104 | 32 / 20 | 30 / 13 | 432 |
| Neighbor weighting, c09 | 81 / 27 | 133 / 105 | 38 / 17 | 30 / 13 | 444 |
| Spectral correction, d2 | 78 / 26 | 133 / 103 | 32 / 17 | 26 / 13 | 428 |
| Learned excitation, e1 | 83 / 17 | 150 / 114 | 34 / 19 | 29 / 14 | 460 |

The best temporal residual came from a random draw. The learned excitation made the fewest Whisper errors on the 96 sentences. It regressed on the other sets. The search selected d2 using the combined regression sets before opening the [48 fresh prompts](lab-lines.json). That setting uses the correction learned through harmonic and noise reconstruction and keeps the original excitation.

| Fresh test, 239 words | Word edits | Target hits out of 48 | Exact sentences out of 48 |
| --- | ---: | ---: | ---: |
| Classic default | 100 / 70 | 11 / 23 | 1 / 14 |
| Frozen phrase fit | 83 / 46 | 16 / 30 | 6 / 24 |
| Previous stop-weighted fit | 76 / 47 | 18 / 28 | 9 / 23 |
| Spectrum correction, d2 | 84 / 47 | 18 / 31 | 6 / 24 |
| Kokoro bf_emma | 21 / 9 | 47 / 45 | 31 / 41 |

All five voices used the same CMUdict pronunciations. Kokoro used its own timing. Relative to the previous stop-weighted fit, d2 improved 4 sentences and regressed on 10 with Wav2Vec2. Whisper improved on 7 and regressed on 7. The 95% intervals for the change in word error rate were −0.84 to +8.37 and −3.35 to +3.35 percentage points, respectively. The 2,000 paired draws resample 12 target words, keeping all four contexts together. These difficult transitions do not estimate English coverage.

For the four isolated vowel controls, 32 of 32 changes moved the measured feature in the expected direction. On one 2.09-second line, four warm renders averaged 56.0 ms with d2 and 52.1 ms with the phrase fit on the same public Linux runner. These measurements exclude startup and text processing.

The previous challenger made fewer errors on the fresh prompts with Wav2Vec2 and tied with Whisper. The new correction recovered one more “limp” with Wav2Vec2 but left “slip” difficult. Across its four sentences, Wav2Vec2 matched “slip” once and Whisper never matched it. Kokoro scored four and three. Classic stays the default.

The [first two rounds](experiments.jsonl) cover 144 speech configurations. Merge another completed search with the ledger using `python3.11 training/lab_ledger.py training/experiments.jsonl final > combined.jsonl`. Each entry names the run, code revision, parent profile, selection seed, settings, and observed scores. The program refuses conflicting entries with the same run and variant.

[Predict speech quality](lab_quality.py) on the first two prompts per target, 24 sentences per voice. The [UTMOS22 strong model](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) scores each 16 kHz mono clip separately. These predictions cover initial and medial targets. They do not measure human preference, singing, or sentence-final targets. The report also records clipping, abrupt sample changes, quiet gaps, pitch jumps, and pitch and level spans. None of these measurements participates in selection.

Mean predicted ratings were 1.72 for Classic, 1.79 for the frozen fit, 1.77 for the previous challenger, 2.04 for d2, and 4.31 for Kokoro. On repeated Kokoro clips the largest rating difference was 0.0000. Adding equal-power white noise lowered the prediction on 24 of 24 clips, to a mean of 1.30.

The predicted gain over the prior challenger averaged 0.27 and was positive in all 12 target groups. The paired 95% interval over target words ran from +0.22 to +0.32. This interval measures variation across these texts. It cannot account for systematic errors in the quality predictor.

On the 24 prompts, the mean range between the 10th and 90th pitch percentiles was 4.32 semitones for d2 and 5.95 for Kokoro. The mean fraction of adjacent voiced frames with pitch jumps over six semitones was 2.62% and 0.29%, respectively. Both clips and the pitch estimator can produce jumps. Neither voice had any samples at or above 0.999 absolute amplitude in that subset.

### Check pitch after matching the sung vowels

The [first comparison](#which-filter-carries-the-lyrics) changed the strength of sustained vowels. The [second comparison](lab-song.mjs) matches their RMS level while preserving a 30 ms margin at each end. It uses 12 new lyrics at F3 and F4 with 270 and 560 ms notes. Measure only 40 ms windows that start at least 60 ms into a note and end at least 70 ms before its end or coda. Shorter vowels without eligible windows receive no level correction. The matching applies to sustained vowel windows. Whole clips can differ in loudness.

[Check pitch](https://github.com/vaportown/voxel/actions/runs/51250525480) by comparing the oscillator's phase advance with [Praat autocorrelation](https://parselmouth.readthedocs.io/en/stable/api_reference.html) on the audio. The tracker's 75 to 1,200 Hz range permits octave errors. It recovered control tones at 175, 350, and 700 Hz within 0.01 Hz. Reconstructing the spectrum introduced energy between the expected harmonics. The effect was strongest in the upper register. In F4 takes the median ratio of energy at odd half-harmonics to energy at harmonics rose from −40.9 dB on the unfiltered carrier to −8.3 dB with the singing model.

```sh
gh workflow run envelope.yml -f model=lab-pitch
gh workflow run envelope.yml -f model=lab-harmonics
```

The [follow-up](https://github.com/vaportown/voxel/actions/runs/51250992340) applies a [symmetric comb filter](lab-harmonics.mjs) to the sustained part of each vowel. Take half the current sample and a quarter each from one period earlier and later. Follow the programmed pitch and match vowel power again. The job uses the pinned `research-lab-song` artifact for the original transcripts. All conditions share the same consonants and note timing.

| Vowel model | Word edits out of 268 | Voiced windows out of 2,572 | Pitch errors over 600 cents | Matched median error | Matched mean error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unfiltered carrier | Unscored | 2,572 | 0 | 4.5 cents | 7.2 cents |
| Singing | 131 / 50 | 2,442 | 1,292 | 1,190.9 cents | 735.9 cents |
| Equal blend | 128 / 45 | 2,535 | 1,342 | 1,190.6 cents | 717.1 cents |
| Speech | 136 / 34 | 2,540 | 1,337 | 1,189.8 cents | 715.5 cents |
| Singing with comb | 148 / 57 | 2,554 | 379 | 5.1 cents | 259.2 cents |
| Speech with comb | 145 / 33 | 2,571 | 307 | 4.9 cents | 204.9 cents |

Word edits list Wav2Vec2 first and Whisper second. Count large errors over all voiced windows for each condition. The last two columns compare only the 2,427 windows voiced in every condition. Long notes supplied 2,354 of the 2,572 windows. The speech filter with the comb reduced the median F4 half-harmonic ratio to −42.6 dB. Its 307 large errors all occurred in F4 takes. Pitch estimates can follow subharmonics and do not establish perceived pitch.

The correction reduced pitch errors but increased Wav2Vec2 edits. With speech vowel centers it changed Whisper edits from 34 to 33. The 95% intervals for the change in error rate were −0.77 to +7.46 and −4.23 to +4.92 percentage points when resampling lyrics. The filter was designed after inspecting this grid. Test a gentler correction on new lyrics before changing playback.

### Test pitch, context, and spectral detail

[Compare the candidate families](phase.py) on 24 development prompts. Twelve come from the earlier conversational probes. Twelve exercise previously tested consonant transitions. Compute the [UTMOS22](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) mean on every other prompt within each group. Predicting how a listener might rate speech cannot establish human preference. Word edits list Wav2Vec2 first and Whisper second.

The [first search](https://github.com/vaportown/voxel/actions/runs/51334585251) compared direct harmonic synthesis, ten vowel blends, and a [neural correction](phase_fit.py) to the stop-weighted model w12. The correction sees both sides of each 10 ms frame at 20, 60, and 120 ms. Features stop at rests and sentence boundaries. The [second run](https://github.com/vaportown/voxel/actions/runs/51335491340) tested glottal carriers, pitch, and filtering. It also rebuilt the context network because the first report had replaced its weights. The maximum absolute difference in peak or RMS across 48 paired renders was 0.00057. Both recognizers reproduced all 24 n5 transcripts, and mean predicted quality changed by less than 0.001. The [selection](phase-selection.json) uses the retained fit for n5.

The [sequence study](https://github.com/vaportown/voxel/actions/runs/51336299880) compared a [bidirectional GRU](phase_gru.py), a [dilated convolution](phase_conv.py), and a [pitch-dependent filter](phase-filter.mjs). All three neural fits used the cached training frames. The filter redistributes energy among low bands near the requested pitch and its harmonics. The [last development run](https://github.com/vaportown/voxel/actions/runs/51336611787) compared [synthetic impulses](phase-impulse.mjs) and [spectral contrast](phase-detail.mjs). The contrast settings restore peaks and movement that the prediction smooths over. They preserve integrated frame power before clipping to the supported band range.

| Development voice | Word edits | Predicted quality |
| --- | ---: | ---: |
| Stop weighting, w12 | 32 / 15 | 1.65 |
| Previous correction, d2 | 36 / 14 | 1.91 |
| Longer context, n5 | 29 / 6 | 2.23 |
| Pitch redistribution, a4 | 29 / 7 | 2.39 |
| Bidirectional GRU, g6 | 30 / 8 | 2.31 |
| Dilated convolution, c6 | 29 / 10 | 2.31 |
| Contrast with pitch redistribution, m4 | 24 / 9 | 2.62 |
| Contrast without redistribution, m5 | 20 / 11 | 2.57 |

For selection, cap each sentence’s edits at its word count per recognizer. Divide by twice the total reference words and subtract 0.15 times mean predicted quality. The [ranking script](phase_select.py) gives m4 a narrow lead over m5 across 68 settings. The table shows uncapped edits. m5 had the fewest combined word edits. The two settings differ in spectral and temporal contrast as well as pitch redistribution. The development scores reflect repeated tuning.

On 16 development sentences the [carrier diagnostic](phase_oracle.py) measured 4.36 for Kokoro and 4.36 after projecting its original waveform onto its measured spectrum. Replacing its waveform with impulses driven by its measured pitch and voicing scored 3.47. A noise carrier scored 1.46. All three reconstructions used exact teacher timing and band targets. These diagnostic scores require teacher audio. They cannot predict quality with text alone.

The [confirmation run](https://github.com/vaportown/voxel/actions/runs/51337521921) measured the previously selected models on 194 repeated prompts. The last column sums both recognizers over all four sets. On the 96 sentences, the [earlier native Kokoro comparison](https://github.com/vaportown/voxel/actions/runs/51229016639) scored 37 / 13 with its own text processing. Across all 194 cases, m4 reduced the previous d2 total from 428 to 367. It made three more Whisper errors on rare words.

| Model | 96 sentences | 50 rare words | 24 /p/ | 24 phrases | Total edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen phrase fit | 82 / 25 | 136 / 108 | 31 / 15 | 28 / 14 | 439 |
| Longer context, n5 | 69 / 22 | 124 / 97 | 21 / 18 | 26 / 6 | 383 |
| Selected contrast, m4 | 68 / 15 | 117 / 106 | 17 / 15 | 22 / 7 | 367 |
| Lower development edit count, m5 | 66 / 22 | 121 / 106 | 18 / 16 | 21 / 8 | 378 |

The [48 confirmation prompts](phase-lines.json) contain 157 words of conversation and 151 words in phrases with difficult transitions. The five voices used the same CMUdict pronunciations. Kokoro bf_emma used its own timing. Each quality estimate covers all 48 sentences. The [analysis](phase_audit.py) makes 2,000 paired draws, resampling 24 sentences within each group. The two groups have equal weight for quality, and each reference word has equal weight for word error rate.

| Voice | Ordinary edits | Difficult edits | All edits | Predicted quality |
| --- | ---: | ---: | ---: | ---: |
| Stop weighting, w12 | 21 / 4 | 37 / 28 | 58 / 32 | 1.56 |
| Previous correction, d2 | 17 / 3 | 34 / 28 | 51 / 31 | 1.79 |
| Longer context, n5 | 14 / 4 | 23 / 23 | 37 / 27 | 2.18 |
| Selected contrast, m4 | 18 / 4 | 24 / 22 | 42 / 26 | 2.53 |
| Kokoro bf_emma | 11 / 3 | 8 / 8 | 19 / 11 | 4.26 |

The predicted score increased on all 48 sentences against d2, by 0.75 on average (95% interval 0.69 to 0.81). The change in word error rate was less certain. The intervals ran from −7.07 to +0.96 percentage points on Wav2Vec2 and from −4.49 to +0.97 on Whisper. Most gains came from difficult phrases. On ordinary sentences m4 made one extra edit on each recognizer compared with d2. The simpler n5 made four fewer total edits than m4 across both sets.

Kokoro led m4 by 1.73 predicted points (1.66 to 1.81). The excess word error rate for m4 was 7.47 percentage points (3.62 to 11.65) on Wav2Vec2 and 4.87 points (0.96 to 9.15) on Whisper. These intervals describe the two prompt groups and automated judges. They do not measure English coverage or listener preference.

The [control probes](search-controls.mjs) moved in the expected direction on all eight vowels each for breath, effort, and roughness. Tract scale moved the spectral centroid in the expected direction on only one of eight. On the same public Linux runner, four warm renders of a 2.09-second line averaged 78.7 ms for m4 and 51.7 ms for the frozen phrase fit. These measurements exclude startup and text processing. Classic remains the default.

### Measure errors near half and one-third of the sung pitch

The [register-dependent filter](phase-song.mjs) selected on the original grid fades in between 250 and 320 Hz. On a second grid with 12 new lyrics it reduced large pitch errors from 1,286 to 391. Of those 391 errors, 176 estimates were near half the requested frequency, and 215 were near one-third. Lyric edits changed from 123 / 54 to 130 / 50.

A five-tap filter combines each sample with the samples one and two oscillator periods on either side with weights [1, 3, 4, 3, 1] divided by 12. It starts at 225 Hz and reaches full strength at 260 Hz. Both earlier grids informed its design. The [next test](phase_song.py) used a third set of 12 lyrics, four scores per lyric, 260 words, and 2,610 eligible windows. A large error exceeds 600 cents. The last two columns compare windows where all three estimates were voiced.

| Filter | Lyric edits | Large errors | Voiced windows | Median error | Mean error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speech envelope | 135 / 28 | 1,376 | 2,581 | 1,191.0 cents | 728.4 cents |
| Three taps | 148 / 29 | 361 | 2,608 | 5.5 cents | 206.5 cents |
| Five taps | 147 / 58 | 294 | 2,610 | 5.3 cents | 143.0 cents |

The five-tap filter reduced errors near one-third of the target from 163 to 3. Errors near half increased from 192 to 291, and Whisper lyric edits doubled. A smaller median pitch error can hide those losses. Neither filter replaces the playback defaults.

### Reproduce a speech result

Use Node 22 and Python 3.11. From the repository root, set `work` to a directory containing the saved run. Replay checks the model hashes, renders the first confirmation sentence, and compares the waveform level with the hosted result. Give it an additional text argument to render another sentence. The destination must be a new file.

```sh
node training/phase-replay.mjs "$work" "$work/check.wav"
node training/phase-replay.mjs "$work" "$work/example.wav" "Where did you put the keys?"
python3.11 training/phase_select.py "$work/development" > "$work/decision.json"
cmp training/phase-selection.json "$work/decision.json"
```

Use the following layout for the [saved inputs](phase.py).

| Path | Contents |
| --- | --- |
| `out/` | The `research-phase-confirm` artifact, including the retained weights and transcripts |
| `cache/adapted.json` | The frozen projection from the [phrase fit](https://github.com/vaportown/voxel/actions/runs/51241943559) |
| `prior/w12.json` | The [stop-weighted projection](https://github.com/vaportown/voxel/actions/runs/51245570221) |
| `cmudict.dict` | The [pinned dictionary](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690) |
| `development/<lane>/` | The report for each of the ten [speech searches](phase_select.py) and the three context models |

Replay requires the saved models and dictionary. It runs offline without any recorded speech or a copy of Kokoro. The [hosted comparison](../.github/workflows/research.yml) also needs training features, prior diagnostics, teacher weights, and recognition models. Its input artifacts expire after one day. Save the outputs of each job before expiry. The first context fit has a separate report and a replacement model. Use the retained weights to reproduce the confirmation.

## Compare vowel control and consonant clarity

The [new 48 sentences](shape-lines.json) gave k4 a higher predicted quality than m4 on 41 sentences, with more total word edits on both recognizers. Use k4 to test the voice controls. Keep m4 as a speech reference. Classic remains the default.

| Voice | Ordinary edits, 138 words | Difficult edits, 148 words | All edits | UTMOS22 | Matched levels and padding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context model n5 | 26 / 6 | 33 / 22 | 59 / 28 | 2.21 | 2.24 |
| Contrast model m4 | 30 / 4 | 33 / 21 | 63 / 25 | 2.59 | 2.62 |
| Split source k4 | 32 / 5 | 37 / 23 | 69 / 28 | 2.74 | 2.78 |
| Kokoro bf_emma | 15 / 3 | 16 / 11 | 31 / 14 | 4.32 | 4.33 |

Read the edit counts as Wav2Vec2 / Whisper. The [confirmation run](https://github.com/vaportown/voxel/actions/runs/51343720634) used shared CMUdict pronunciations and let Kokoro use its own timing. For the last column, [trim the edges](shape_check.py), aim for active RMS of 0.05 subject to peak headroom, and add 150 ms at both ends. The predicted scores do not establish listener preference.

Across [2,000 paired resamples](shape_audit.py), the mean predicted gain for k4 over m4 was 0.151 points (95% interval 0.106 to 0.197). The change in word error rate was +2.10 percentage points on Wav2Vec2 (−1.39 to +5.54) and +1.05 on Whisper (−0.70 to +3.44). The intervals include zero for both recognizers. Kokoro led k4 by 1.58 predicted points (1.52 to 1.64), 13.29 percentage points on Wav2Vec2 (7.07 to 19.72), and 4.90 on Whisper (1.38 to 8.63).

### Select the voice before opening new sentences

The [first search](https://github.com/vaportown/voxel/actions/runs/51341838794) tested 37 settings on 24 retired sentences. Six jobs varied the pitch contour, spectral contrast, network architecture, correction strength, training objective, and noise source. The [eight-epoch fit](shape_train.py) reused 121,727 frames. It penalized missed spectral peaks and changes across 10 and 30 ms, with extra weight on voicing changes. Absolute error rose from 3.97 to 4.02 dB on 5,402 validation frames.

Use the [shortlist](shape-shortlist.json) to compare six finalists and twelve combinations on the [other 24 sentences](https://github.com/vaportown/voxel/actions/runs/51342840250). Apply the previous capped edit rate minus 0.15 times predicted quality. The [selection](shape-selection.json) favored k4 with 13 / 3 edits and 2.73 predicted quality. Without separate aspiration filtering, k0 scored 14 / 6 and 2.73. Restricting the k0 contrast to vowel interiors produced l0 with 11 / 3 and 2.54. The control m4 scored 14 / 5 and 2.62.

The [k4 renderer](shape-render.mjs) puts the middle pitch knot near the energy center of the vowel and expands excursions around the phrase median by 30%. It [filters aspiration separately](shape-source.mjs) with a crossover at 6.8 kHz and smooths the periodic signal across neighboring oscillator cycles in sustained vowels. Four warm renders of a 2.09-second line averaged 140 ms on one Linux runner, about 14.9 times playback speed. The phrase baseline took 88 ms. Timings exclude startup and text processing.

| Voice | 96 sentences | 50 rare targets | 24 stop probes | 24 phrases | Raw edits across 194 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous m4](https://github.com/vaportown/voxel/actions/runs/51337521921) | 68 / 15 | 117 / 106 | 17 / 15 | 22 / 7 | 367 |
| k4 | 69 / 15 | 122 / 106 | 21 / 6 | 21 / 7 | 367 |
| l0 | 69 / 20 | 124 / 98 | 22 / 7 | 20 / 8 | 368 |

### Separate changes in pitch, energy, and spectrum

The [first diagnostic](https://github.com/vaportown/voxel/actions/runs/51342523883) used 16 retired sentences and a synthetic pulse source. Using measured voicing in place of the planned mask raised the predicted score from 2.22 to 2.42, below the physical source at 2.80. With measured voicing and the predicted spectrum, substituting measured pitch raised mean quality by 0.05. With programmed pitch, substituting the aligned teacher spectrum raised it by 0.40. The teacher spectrum retains harmonic detail, so the two factors can interact.

The [second diagnostic](https://github.com/vaportown/voxel/actions/runs/51344512448) held the m4 carrier, pitch, and timing fixed. Replacing frame levels alone reduced predicted quality from 2.80 to 2.55. Replacing the broad envelope alone scored 2.75 and cut edits from 12 / 3 to 7 / 2. Replacing both reached 2.99 with 8 / 3 edits. These interventions require teacher audio. Kokoro scored 4.36 on the same lines.

A [six-epoch fit](shape_broad.py) then learned separate shape and level targets from cached frames. Broad shape error fell from 3.41 to 3.35 dB and level error from 2.88 to 2.78 dB. Across all 48 retired prompts, swapping only the k4 network for this fit changed edits from 39 / 18 to 41 / 16 and the predicted score from 2.66 to 2.65. Improving the training measures did not reduce the combined edits.

### Check whether the voice controls survive filtering

On the eight 200 Hz probes k4 moved breath, effort, and roughness in the expected direction eight times each. Tract scale failed the centroid test on all eight. The [kt0 setting](shape-scale.mjs) redistributes band power before the pitch adjustment. It passed all four checks on all eight vowels. All 45 neutral renders matched k4 byte for byte.

On nine other vowels with two scale settings, the [smoothed envelope](shape-probe.mjs) moved in the expected direction for both voices on all 72 trials. Mean absolute level change fell from 2.01 to 0.20 dB at 150 and 285 Hz, and from 1.89 to 0.17 dB at 180 and 315 Hz. Neither voice had a missing pitch or a median error above a semitone on those trials. The centroid and envelope tests measure different effects. Neither measures a listener's perception of vocal tract size.

### Test the sung fundamental separately

Use [12 lyrics at four settings](shape_song.py), covering 248 words and 2,448 pitch windows. The upper-register filter gave 507 errors above 600 cents and 150 / 110 lyric edits. Replacing the vowel core with harmonics gave 566 errors and 171 / 135 edits. [Reinforcing the fundamental](shape-anchor.mjs) at up to 10% of local power gave 462 errors and 149 / 113 edits. The additional pitch estimator found 460 and 394 large errors for the upper filter and the reinforced version respectively. It also recovered the requested pitch within a semitone in 493 of 535 windows where Praat reported half pitch for harmonic replacement. The trackers can disagree even when the lyric regression is measurable.

### Keep the two recognizers separate

The [clarity comparison](https://github.com/vaportown/voxel/actions/runs/51345154227) tested 12 additional settings on the same 48 retired prompts. Four [restore older predictions](shape-edge.mjs) around selected consonants. Four [emphasize weak consonants](shape-cues.mjs) relative to nearby vowels. Four [mix network weights](shape-weights.mjs) from the parent and its fine-tune, including a setting that keeps the original output filters in the top 12 bands. The pitch rule stays fixed, but a different energy contour can move the accent.

The [selection rule](shape_compare.py) requires fewer raw edits in total than k4, equal or fewer edits on each recognizer, and a predicted quality loss of at most 0.03. This threshold is a development choice. It does not estimate a perceptual threshold. Apply the previous ranking to eligible settings only.

[None of the 12](shape-pick.json) qualified. Mixing 35% of the tuned weights into the parent gave 38 / 18 edits against 39 / 18 for k4, but predicted quality fell by 0.062. Restoring the original context prediction around obstruents with m4 contrast gave 37 / 19 and 2.62. Boosting both noisy consonants and sonorants gave 38 / 24 and 2.67. The [next 48 sentences](shape-holdback.json) stayed out of the selection. They share no three-word sequence with the two previous panels.

### Compare voicing and pitch range independently

The [voicing experiment](https://github.com/vaportown/voxel/actions/runs/51346530870) kept the m4 prediction fixed on the 16 diagnostic lines. Replace the carrier with [level-matched noise](shape-oracle.mjs) when the phone plan marks a frame unvoiced. This raised the mean predicted score from 2.80 to 2.87, improved 15 sentences, and cut edits from 12 / 3 to 10 / 3. Full replacement on frames where Praat found no pitch in the aligned teacher reduced the mean to 2.74 with the same 10 / 3 edits. The teacher mask brought the average number of detected voiced frames closer to Kokoro (131 versus 128). Matching that count does not predict the better voice.

The [pitch range comparison](shape-accent.mjs) tested four settings with k4 on the original 48 development sentences. The [selected setting](shape-range.json), rp2, multiplies vowel excursions by 1.65 and shared boundary excursions by 1.30. It widened the mean tracked span from 4.26 to 5.13 semitones. Predicted quality rose from 2.66 to 2.74, and edits fell from 39 / 18 to 35 / 16. This met the same two-recognizer rule. The pitch comparison and the voicing experiment use different prompts and different models.

### Check the pitch setting on new text

The [second confirmation](https://github.com/vaportown/voxel/actions/runs/51347585578) used 24 ordinary sentences and 24 more with obstruent boundaries, liquid or nasal clusters, and stops before vowels. Compare models within each panel. The first and second confirmation panels have different texts.

| Voice | Ordinary edits, 139 words | Difficult edits, 144 words | All edits | Predicted quality | Matched levels and padding |
| --- | ---: | ---: | ---: | ---: | ---: |
| m4 | 19 / 3 | 32 / 13 | 51 / 16 | 2.67 | 2.69 |
| k4 | 25 / 4 | 34 / 12 | 59 / 16 | 2.82 | 2.84 |
| rp2 | 21 / 4 | 32 / 13 | 53 / 17 | 2.82 | 2.84 |
| Kokoro bf_emma | 13 / 4 | 12 / 6 | 25 / 10 | 4.33 | 4.33 |

Mean pitch span reached 5.34 semitones for rp2, compared with 4.44 for k4 and 5.72 for Kokoro. Against k4 the predicted quality change was −0.003 points (95% interval −0.036 to +0.029). The word error rate changes were −2.12 percentage points (−6.25 to +1.74) on Wav2Vec2 and +0.35 (−1.39 to +2.47) on Whisper. Against m4, rp2 gained 0.141 predicted points (0.099 to 0.181).

On the 194 repeated prompts rp2 scored 67 / 20 for the 96 sentences, 128 / 105 for rare words, 23 / 8 for stops, and 22 / 6 for phrases. These sum to 379 edits versus 367 for m4. Keep rp2 for testing pitch changes. Four warm renders of the 2.09-second line took 79 ms on average with rp2, compared with 48 ms for the phrase baseline on the same runner. The k4 timing came from a different job.

The [rt0 setting](https://github.com/vaportown/voxel/actions/runs/51347751790) applies the kt0 scale change to rp2. It repeated the 32 directional wins and 45 byte-identical neutral comparisons against rp2. The vowel probes have fixed pitch. They cannot measure how a changing speech accent interacts with scale. On one connected line with a fixed seed, all four combinations of the two pitch rules and two scale values had distinct waveforms of 50,179 samples each.

### Check whether the noise switch transfers

Apply the [planned noise switch](shape-source.mjs) before projecting the periodic carrier. Keep the aspiration path separate. Full and half strength correspond to replacing all or half the planned unvoiced carrier power after each 5 ms transition. These variants use the phone plan alone and leave score gaps unchanged.

| Base voice on the 48 retired prompts | Original | Full strength | Half strength |
| --- | ---: | ---: | ---: |
| k4 edits | 39 / 18 | 39 / 20 | 41 / 17 |
| k4 predicted quality | 2.662 | 2.705 | 2.696 |
| rp2 edits | 35 / 16 | 35 / 18 | 35 / 17 |
| rp2 predicted quality | 2.739 | 2.772 | 2.763 |

All four settings raised predicted quality slightly. Each also increased total edits against its own parent. The combined ranking favored half strength with rp2. That setting beats k4 on both recognizers. Against its own parent rp2, it adds one Whisper edit and leaves Wav2Vec2 unchanged. It fails the same criteria when rp2 is the baseline. The 16-sentence diagnostic on m4 and this comparison change both the voice and the sentences, so the results cannot isolate which difference mattered.

### Reproduce the speech decisions and a control change

Use Node 22 and Python 3.11. Set `work` to the absolute path of the unpacked run. The directory uses the [previous replay inputs](#reproduce-a-speech-result) for the phrase profile, dictionary, and w12. Put the files from the `research-phase-held` artifact in `out/`. Put each first-stage report under `dev/<lane>/` with `dynamic.json` in `dev/refine/`. Put the three second-stage reports under `mid/<lane>/` and the additional comparison reports under `clarify/<lane>/`. Put the pitch development report in `voice/ranges/ranges.json`. For the second replay, repeat the dictionary, phrase profile, and w12 layout under `pitch/` and put the `research-phase-holdback` artifact in `pitch/out/`. The workflow pins prior model files by run ID and checks their hashes. Replaying a saved run avoids relying on the temporary hosted artifacts.

```sh
python3.11 training/shape_select.py "$work/dev" > "$work/first.json"
cmp training/shape-shortlist.json "$work/first.json"
python3.11 training/shape_select.py "$work/mid" 51342840250 duel combine localized > "$work/second.json"
cmp training/shape-selection.json "$work/second.json"
python3.11 training/shape_compare.py "$work/clarify" > "$work/pick.json"
cmp training/shape-pick.json "$work/pick.json"
python3.11 training/shape_compare.py "$work/voice" ranges > "$work/range.json"
cmp training/shape-range.json "$work/range.json"
node training/phase-replay.mjs "$work" "$work/k4.wav"
node training/phase-replay.mjs "$work/pitch" "$work/rp2.wav"
node training/shape-probe.mjs "$work" winner
```

To change tract scale for a single line, pass a control value to the [experimental renderer](shape-render.mjs). This example writes four 24 kHz WAV files with the same text and random seed. Choose new output names on each run.

```sh
node --input-type=module - "$work" <<'JS'
import { writeFileSync } from "node:fs";
import { speech } from "./speech.mjs";
import { wav } from "./wav.mjs";
import { renderer } from "./training/shape-render.mjs";

const work = process.argv[2];
const render = renderer(work);
const { line } = speech("Please put the box on the table.");
for (const voice of ["kt0", "rt0"]) {
  for (const scale of [0.91, 1.15]) {
    const pcm = render(voice, line, { seed: 1729, scale });
    const name = work + "/scale-" + voice + "-" + scale + ".wav";
    writeFileSync(name, wav(pcm), { flag: "wx" });
  }
}
JS
```

## Measure filtered voice quality

```sh
node training/quality-audit.mjs
node training/quality-listen.mjs voice-test.html
gh workflow run envelope.yml -f model=quality
```

[Probe the four controls](quality-audit.mjs) one at a time on /ɑ/ at a nominal 200 Hz, using the interval from 150 to 500 ms of a 600 ms note. Compare the same seed, pitch targets, and durations. The voice tracks the control values at the center of each 30 ms window, even when playback requests smaller blocks. The [source](../singer.mjs) supplies the periodic and turbulent components. The [filter](../quality.mjs) moves the voiced envelope and adjusts its slope. Where the filter fades out, the stream retains the physical signal.

- Breath adds irregular energy. Compare correlations at a lag of two pitch periods.
- Roughness alternates pulse amplitude. Compare the correlation at two periods minus the correlation at one.
- Effort changes the relative power above 2 kHz versus below 1 kHz.
- Formant scale moves resonances. Compare the power-weighted center frequency from 350 Hz to 3.5 kHz.

The [evaluation run](https://github.com/vaportown/voxel/actions/runs/51229016639) measured the following changes from neutral. Each row changes one setting and resets the others.

| Setting | Measurement | Source speech | Learned singing |
| --- | --- | ---: | ---: |
| Breath 0.92 | Two-period correlation | 0.977 → 0.747 | 0.942 → 0.462 |
| Effort 0.96 | High to low power ratio | −18.79 → −13.53 dB | −8.95 → −5.88 dB |
| Formant scale 0.88 | Center frequency | 662 → 649 Hz | 1,017 → 929 Hz |
| Roughness 0.9 | Difference in correlations | 0.007 → 0.380 | −0.009 → 0.710 |

These are acoustic indicators. To check audibility, open `voice-test.html` and listen to both clips before answering. Each pair has equal whole-clip RMS before PCM rounding. Four pairs use Source speech and four use the learned singer. Matching RMS does not guarantee equal perceived volume.

### Compare speech rendering methods

The public workflow runs two CPU jobs with a ten-minute limit each. It uses the frozen speech models without training or changing the score. The [validation job](quality96.py) ranks four methods on the first 12 rows of [challenge](challenge.json) and all 16 rows from each of [unseen](unseen.json) and [novel](novel.json), totaling 44 sentences and 262 words. These are previously used evaluation sentences separate from the 96 test sentences. Rank by summed word edits across Wav2Vec2 and Whisper tiny.en, breaking ties by character edits and then row order below. Contacts serves as the control.

| Method | Excitation and filter | Wav2Vec2 edits | Whisper edits |
| --- | --- | ---: | ---: |
| Pulse | Mix the glottal source into the voiced carrier before filtering | 36 | 7 |
| Projection | Recheck and correct the band powers twice after the first transfer | 32 | 7 |
| Hybrid | Combine pulse and projection | 35 | 7 |
| Blend | Combine projection with a second estimate from Classic in voiced frames | 31 | 10 |
| Contacts | Physical source with one transfer | 32 | 7 |

Projection won among the candidates and tied Contacts on validation word edits. It made 61 character edits across both recognizers versus 65 for Contacts. The second job verifies the validation transcripts and recomputes the selection before rendering the 96 sentences. Only the winner, Contacts, and Kokoro bf_emma enter the comparison. The two Voxel conditions use neutral Lyric controls. The benchmark measures speech transcription with these settings. It does not measure intelligibility under strong voice edits.

Choose **Source** in the studio or pass `--model source` to use Projection. The [96-sentence run](https://github.com/vaportown/voxel/actions/runs/51229016639) counted word edits in the order **Contacts / Source / Kokoro bf_emma**. Both recognizers reproduced every Contacts and Kokoro transcript from the [previous comparison](#train-consonant-transitions).

| Speech test | Words | Wav2Vec2 | Whisper tiny.en |
| --- | ---: | ---: | ---: |
| Challenge | 235 | 26 / 22 / 11 | 10 / 10 / 4 |
| Confirm | 214 | 35 / 34 / 16 | 6 / 6 / 7 |
| Generalization | 209 | 32 / 28 / 10 | 12 / 11 / 2 |
| All 96 sentences | 658 | 93 / 84 / 37 | 28 / 27 / 13 |

Compared with Contacts, Wav2Vec2 made fewer errors on 8 sentences, tied on 86, and made more on 2. Exact transcriptions rose from 42 to 45. Whisper improved on 3 sentences, tied on 91, and regressed on 2. Exact transcriptions rose from 76 to 77. Whisper recovered “a” three times and spelled “neighbors” as “neighbours” twice. The scorer counts both spelling changes as errors.

Resampling the 96 paired sentences 2,000 times gave 95% bootstrap intervals for the change in word error rate (Source minus Contacts). The Wav2Vec2 interval ran from −2.68 to −0.15 percentage points. The Whisper interval ran from −0.78 to +0.46 points and includes zero. These intervals describe variation within the reused sentences. They leave performance on new text, listener preference, and sung lyrics open.

The `quality96` artifact contains `quality96.json` and `quality-audit.json`. Download it within one day. To check both unchanged systems against a saved [Contacts run](#train-consonant-transitions), run `python3 training/quality96.py ../quality96 verify ../fit/benchmark96.json` from the repository root after extracting the artifacts into the named directories.

## Train consonant transitions

```sh
gh workflow run envelope.yml -f model=contacts
```

Two CPU jobs generate acoustic features in parallel. A third job restores the original order, fits the model, and runs the comparison. Each job has a ten-minute limit. The temporary feature files contain band levels and phonetic inputs. The teacher recordings stay on the generating runner.

[Generate 72 more sentences and 98 IPA sequences](coverage.mjs) alongside the 240 Classic sentences. The sequences place eight voicing pairs before, between, and after vowels and cover 30 initial clusters and 30 final clusters. [Align the consonants](align-contacts.mjs) inside each cluster to Kokoro token boundaries. Estimate stop releases from local increases in high frequency energy. A single affricate token covers both parts of /tʃ/ or /dʒ/. Interpolate the 40 band levels onto the Voxel timeline.

[Start from the Classic weights](contacts.py) and add [64 inputs](../contacts.mjs) for neighboring phone features, vowel targets, clusters, and release shape. Give more weight to consonants and the first or last 30 ms of vowels next to consonants. Train for 40 passes on band levels and changes between adjacent frames. Keep the two sides of a pause separate. Quantize weights to eight bits before scoring. Recognizers only transcribe the final audio.

[Measure the model](benchmark96.py) on the same 32 test sentences from each of [challenge](challenge.json), [confirm](confirm.json), and [generalization](generalization.json). These sentences have appeared in previous evaluations. No benchmark sentence enters training. Classic and Contacts use the same pronunciation, pitch, timing, and physical source. Kokoro bf_emma reads the text through its British English pipeline at speed 1.

[The acoustic run](https://github.com/vaportown/voxel/actions/runs/51225475309) fit 56,952 parameters on 60,586 active frames from 2,659 syllables. For example, the number of final /b/ sounds in the training text rose from 0 to 18 and final /p/ from 16 to 54. [Audit the counts](#check-english-sound-coverage) to see which sounds remain absent.

The acoustic check uses [16 sentences](unseen.json) and [16 further sentences](novel.json) held out of training and separate from the 96-sentence benchmark. It compares band predictions with aligned teacher targets before playback. Both models use the same target alignment and a −105 dB target floor. These errors measure the acoustic prediction only. The fit changes coverage, alignment, features, network size, and training loss together, so it cannot establish which change caused the difference.

| Frames | Count | Classic mean absolute error | Contacts mean absolute error |
| --- | ---: | ---: | ---: |
| All | 5,402 | 4.96 dB | 4.37 dB |
| Consonants and neighboring vowel edges | 4,023 | 5.34 dB | 4.57 dB |
| Stop closures | 532 | 7.73 dB | 5.94 dB |
| Stop releases | 276 | 7.95 dB | 6.34 dB |
| Other consonants | 1,897 | 4.94 dB | 4.12 dB |
| Vowel edges | 1,318 | 4.42 dB | 4.29 dB |
| Remaining vowels | 1,379 | 3.83 dB | 3.77 dB |

Each table cell below counts word edits in the order **Classic / Contacts / Kokoro bf_emma**. Lower counts mean closer transcriptions.

| Speech test | Words | Wav2Vec2 | Whisper tiny.en |
| --- | ---: | ---: | ---: |
| Challenge | 235 | 30 / 26 / 11 | 11 / 10 / 4 |
| Confirm | 214 | 33 / 35 / 16 | 12 / 6 / 7 |
| Generalization | 209 | 32 / 32 / 10 | 19 / 12 / 2 |
| All 96 sentences | 658 | 95 / 93 / 37 | 42 / 28 / 13 |

Whisper transcribed 76 Contacts sentences exactly, versus 70 for Classic and 84 for Kokoro. On individual sentences, Contacts had fewer edits than Classic on 15, tied on 77, and had more on 4. Whisper recovered “puppy” in “Did the puppy make that noise?” but lost “museum” in “This train goes right by the museum.” Wav2Vec2 had 14 improvements, 69 ties, and 13 regressions.

Resampling the 96 paired sentences 2,000 times gave a 95% bootstrap interval for the change in word error rate (Contacts minus Classic) of −4.07 to −0.31 percentage points with Whisper and −2.30 to +1.77 with Wav2Vec2. These intervals describe variation within the reused test sentences. They leave performance on new text, listener preference, sung lyrics, and explicitly retimed speech open.

Download the `vowel-filter` artifact within one day for `benchmark96.json`, `contacts-metrics.json`, `contacts.json`, and `contacts.html`. To install a reviewed model, extract the files into `../fit` and run `node training/install-contour.mjs ../fit contacts`. This leaves Classic as the default.

Run `python3 training/pack_comparison.py contacts.html` from the repository root to [listen blind](#listen-blind) with the bundled weights. The Contacts page pairs Classic and Contacts on every twelfth prompt starting with the second across all 96 sentences. This selection avoids the prompts used on the earlier listening pages.

## Compare speech with Kokoro

Run the [delivery experiment](../.github/workflows/envelope.yml) on a public Linux runner. The job caps numerical libraries at one thread per process and times out after ten minutes.

```sh
gh workflow run envelope.yml -f model=delivery
```

Download the completed run's `vowel-filter` artifact within one day. Open `comparison.html` offline. It contains synthetic audio for evaluation. The Voxel runtime ships coefficients alone. The runner keeps the teacher checkpoints, training audio, and intermediate files out of the artifact.

### Listen blind

Listen to A, enter any words you heard, and play B. You can replay A before B locks the transcript. Vote for the voice you prefer or choose a tie. The page hides the sentence and identities until all eight pairs are complete. The Kokoro comparisons use every fourth test sentence starting with the first. Each page shuffles the pairs and gives each system four turns as A. The two takes in a pair have equal whole-clip RMS with a peak ceiling of 0.97. Differences in silence and perceived loudness can remain.

Review the takes or save a JSON file with the experiment name, assignments, preferences, replay counts, and edit counts. The answers and audio stay out of the export. The page sends nothing over the network. Closing or restarting it clears your session.

### Fit and evaluate

[Fit the model](delivery.py) on the same 240 training sentences used by the speech spectrum model. Use Voxel's [phone mapping](phones.mjs) for Kokoro to align onset, vowel, and coda durations. Fit a ridge regression for each interval. Track fundamental frequency in [40 ms windows](pitch.py) at 10 ms intervals. Center each training phrase on its median voiced pitch and fit semitone offsets to the same smooth curves and shared boundary points that the sound source plays. A second fit downweights pitch residuals above 2.5 semitones.

The [challenge](challenge.json) has 12 validation sentences and 32 test sentences. All words have dictionary readings. No sequence of three words repeats within the challenge or across the earlier corpora. This tests new combinations of familiar words. It leaves spelling guesses, names, long sentences, and singing unmeasured.

[Generate the reference](reference.py) from text with Kokoro's British English pipeline, bf_emma, and speed 1. Use each system's own pronunciation. On validation, rank four Voxel settings by summed Wav2Vec2 and Whisper tiny.en word edits, breaking ties by character edits and then pitch, half, full, and timing in that order. Keep Classic as a separate control. Freeze the winner before scoring the test set.

[The timing run](https://github.com/vaportown/voxel/actions/runs/51216795630) fit 600 coefficients on 1,421 syllables and 23,348 voiced frames. Learned timing won among the four variants. Classic had one fewer total word edit on validation. Each test column below reports edits over 235 words. A lower count means a closer transcription.

| Speech | Wav2Vec2 edits | Whisper tiny.en edits | Exact sentences with Whisper |
| --- | ---: | ---: | ---: |
| Kokoro bf_emma | 11 | 4 | 28/32 |
| Voxel Classic | 30 | 11 | 25/32 |
| Voxel learned timing | 32 | 9 | 28/32 |

[Mean absolute phrase duration error](prosody_score.py) against Kokoro rose from 91 to 111 ms. Mean pitch shape error rose from 1.48 to 1.52 semitones. The latter comparison centers each pitch curve, samples 101 points between the first and last voiced frames, and interpolates unvoiced gaps. Timing changes can move a pitch target along that grid. These metrics leave perceived quality open. Classic remains the default.

The run exports `delivery-metrics.json`, `comparison.html`, and `delivery.json`. To replace the bundled pitch and timing coefficients with a reviewed run, unpack it into `../fit` and run `node training/install.mjs ../fit delivery`. The installer preserves the default setting.

### Check spectral contrast

```sh
gh workflow run envelope.yml -f model=clarity
```

Reuse the 12 validation sentences and hold out [32 other test sentences](confirm.json). Check three [filters](../clarity.mjs) at 175 Hz, then test 150 Hz with and without the combined filter. Keep Classic phrasing throughout. Rank the candidates on validation by word edits and then character edits, as above. Each run exports `clarity-metrics.json` with mismatched transcripts and a separate `comparison.html`. Use a different download folder for each experiment.

[The contrast run](https://github.com/vaportown/voxel/actions/runs/51218649397) selected Attacks. It cut Wav2Vec2 edits from 15 to 12 on validation, with four Whisper edits for both takes. That gain did not carry over to the 214 test words.

| Speech | Wav2Vec2 edits | Whisper tiny.en edits | Exact sentences with Whisper |
| --- | ---: | ---: | ---: |
| Kokoro bf_emma | 16 | 7 | 26/32 |
| Voxel Classic | 33 | 12 | 23/32 |
| Voxel Attacks | 34 | 17 | 22/32 |

Both recognizers transcribed “puppy” as “coffee” for both Voxel takes. Some mismatches reflect writing conventions. Whisper transcribed “ten” and “forty” as digits for all three systems. The scores count those substitutions. The optional filter defaults to off.

### Tune the spectrum with a recognizer

```sh
gh workflow run envelope.yml -f model=student
```

[Render the original 240 training sentences](student.mjs) with Classic phrasing. Save the dry physical signal and the feature vectors used by the speech model. [Reproduce the filter in PyTorch](transfer.py) so an error in a transcript can change the model's predicted spectrum. The workflow compares the waveform on a synthetic fixture with [the JavaScript filter](../trajectory.mjs) and tests that the derivatives are finite before training.

[Start with the 32,824-parameter spectrum model](student.py). Freeze Wav2Vec2 and train the spectrum model for two passes. Minimize the connectionist temporal classification loss of the known text plus a penalty for moving band levels away from the original predictions. The optimizer gets no challenge audio or text. Use one quantized checkpoint per pass. Evaluate both in JavaScript and choose on the same 12 validation sentences by word edits and then character edits. Compare Classic, the selected checkpoint, and Kokoro on [32 further sentences](generalization.json) totaling 209 words. Each sentence has new three-word sequences across all three tests.

Wav2Vec2 supplies the training signal. Whisper tiny.en supplies no gradients but participates in checkpoint selection on validation. Treat both test results as recognition checks. The listening page compares the selected model with Kokoro. It cannot establish a listener preference over Classic.

The artifact contains `tuned.json`, `student-metrics.json`, and `comparison.html`. In every scorecard, `baseline` means Classic at 175 Hz and `delivery` denotes the selected alternative. The errors list contains mismatches on the public synthetic test sentences. The metrics exclude listener responses.

[The two-pass run](https://github.com/vaportown/voxel/actions/runs/51220191998) selected the second checkpoint. Mean training loss for the transcription term fell from 1.235 to 1.039. The validation word edit counts were 15, 14, and 12 for Wav2Vec2 and 4, 4, and 5 for Whisper, in order of Classic, the first pass, and the second pass. Both recognizers made more edits with the selected checkpoint than with Classic on the 209 test words.

| Speech | Wav2Vec2 edits | Whisper tiny.en edits | Exact sentences with Whisper |
| --- | ---: | ---: | ---: |
| Kokoro bf_emma | 10 | 2 | 30/32 |
| Voxel Classic | 32 | 19 | 22/32 |
| Voxel tuned | 35 | 20 | 22/32 |

The runtime keeps the original spectrum weights. To audition a downloaded checkpoint without replacing the default, run this from the repository root with the extracted file in `../fit/tuned.json`.

```sh
node --input-type=module <<'JS'
import { readFileSync, writeFileSync } from "node:fs";
import { speech } from "./speech.mjs";
import { renderWithProfile } from "./voice.mjs";
import { wav } from "./wav.mjs";
const profile = JSON.parse(readFileSync("../fit/tuned.json", "utf8"));
const { line } = speech("Did the puppy make that noise?");
writeFileSync("tuned.wav", wav(renderWithProfile(line, {}, profile)), { flag: "wx" });
JS
```

## Check English sound coverage

```sh
node training/phonetic-audit.mjs
node training/phonetic-audit.mjs --render
```

The first command counts vowel nuclei, initial consonants, and final consonants in the training text. Read the three counts as Classic (240 sentences), Contacts (410 utterances), and [practice](practice.json) (36 sequences). The conversation set lacks standalone /a e o ɒ/, /ɪə ɛə ʊə/, and final /b/, among other gaps. The 216 practice syllables include the original 24 nuclei and all 24 original consonants in both positions. Some combinations are uncommon in English. Classic used conversation alone. The singing model used conversation and practice.

The second command renders 530 probes. Each of 106 inputs runs through two speech settings and three singing settings. The inputs are 25 vowel nuclei, their 25 nasalized forms, four syllabic consonants, and 26 consonants in each position. Consonants occur before or after /ɑ/. The checks detect silence, nonfinite samples, duplicate signals within a group, and filters with no effect. A difference in a waveform cannot establish that people hear two different sounds. [The teacher transcription](phones.mjs) also approximates some vowels, including /a/ with /ɑ/ and /ɚ/ with /ə/.

### Keep untrained gestures audible

The [planner](../plan.mjs) assigns 26 ms to an isolated tap and 58 ms to a glottal closure before speed changes or limits on note length. [The singer](../singer.mjs) briefly attenuates a tap and stops the source during glottal closure. A notch and partial nasal coupling change the resonances of nasalized vowels and syllabic nasals. The timing and filter frequencies are design estimates.

The models have no dedicated training examples for these gestures or /ɜ/. [The feature extractor](../contour.mjs) uses the /d/, /t/, and /ə/ columns for /ɾ/, /ʔ/, and /ɜ/ in neighboring frames. It preserves each syllabic consonant’s own channel. The spectrum filter passes the source through taps and glottal closures. For /ɜ/, syllabic consonants, and nasalized vowels, it keeps at least 80% of the source. Transitions last up to 12 ms on either side. The learned vowel filter can also affect the source.

## Compare minimal pairs

Choose `pairs` in the manual workflow, or run these commands after installing the CPU dependencies [below](#reproduce-the-experiment).

```sh
work=$(mktemp -d)
node training/pairs.mjs "$work"
python training/pairs.py "$work"
cat "$work/pairs-metrics.json"
```

[The run](https://github.com/vaportown/voxel/actions/runs/51212728578) rendered both sides of the [12 core pairs](../contrasts.mjs) for each setting. That gives 24 clips per setting and 22 distinct words because “cap” and “sin” each appear twice. The recognizer receives isolated audio. These comparisons bypass dictionary lookup and cover the core words only.

| Voice | Filter | Correct choices / 24 | Both correct / 12 | Matched / 12 | Exact transcripts / 24 |
| --- | --- | ---: | ---: | ---: | ---: |
| Speech | Dry | 15 | 4 | 8 | 1 |
| Speech | Speech | 14 | 2 | 11 | 3 |
| Singing C4 | Dry | 15 | 3 | 11 | 2 |
| Singing C4 | Speech | 13 | 1 | 9 | 2 |
| Singing C4 | Singing | 15 | 3 | 12 | 2 |
| Singing G4 | Dry | 16 | 4 | 9 | 0 |
| Singing G4 | Speech | 15 | 4 | 8 | 0 |
| Singing G4 | Singing | 15 | 3 | 10 | 3 |

- **Correct choices** counts clips where Wav2Vec2 assigned a lower CTC loss to the intended spelling than to the alternative. We score the whole sequence without dividing by word length.
- **Both correct** counts pairs where each clip won its own choice. The recognizer chose the same word twice in 70 of the 96 comparisons.
- **Matched** compares the joint loss for the two correct labels with the loss after swapping them. A fixed preference for one spelling cancels because both assignments use both words. We computed this additional diagnostic from the saved margins after the run. Ties earn no credit.
- **Exact transcripts** counts greedy decodes that matched the word without supplying either choice.

For “light” and “right,” both choices were correct in seven settings. For “full” and “fool,” the recognizer never got both right. Joint matching succeeded in five of eight settings for that pair. Speech switches both the learned vowel filter and spectrum together. Singing uses the same 750 ms note and keeps the learned vowel filter off. These repeated measurements cannot predict a listener’s score, comprehension in sentences, or accent fidelity.

## Compare singing across pitch and note length

```sh
takes=$(mktemp -d)
node training/listen.mjs "$takes" --song
```

Compare “Can you hear me sing?” on short, low notes in `song-low.wav` and long, high notes in `song-high.wav`. Each file plays the speech model first, leaves a one-second gap, and plays the singing model at matched RMS.

[The experiment](https://github.com/vaportown/voxel/actions/runs/51208271672) repeats the same [16 held-out sentences](novel.json) in four settings. Each row counts edits for 85 words. Both models sing the same notes, with a tie down two semitones on the final syllable. Each recognizer gets the audio alone.

| Start and note length | Wav2Vec2 speech model | Wav2Vec2 singing model | Whisper tiny.en speech model | Whisper tiny.en singing model |
| --- | ---: | ---: | ---: | ---: |
| F3, 270 ms | 40 | 40 | 12 | 18 |
| F3, 560 ms | 62 | 53 | 19 | 24 |
| F4, 270 ms | 42 | 38 | 18 | 18 |
| F4, 560 ms | 73 | 62 | 22 | 18 |
| Total | 217 | 193 | 71 | 78 |

The two recognizers agree on a gain for high, long notes. Whisper made more errors at both lower settings. The speech model fades out during a sustained vowel. The singing model stays active through it. This comparison changes training data, model inputs, and how we mix the output. It cannot attribute gains to any one change or tell us how listeners perceive the lyrics.

[Training](song.py) starts with the 32,824-parameter speech network and zeroes the weights for 12 additional inputs, including pitch, note duration, and tie position. [The planner](song.mjs) sets each of 276 utterances to two melodies. The targets are 165,858 frames from Kokoro bf_emma, aligned separately to initial consonants, the vowel, and final consonants. We stretch the speech spectra in time. Both registers share the same speech reference.

[The vowel importer](real_vowels.py) adds pitch measurements for /ɑ ɛ i o u/ from [VocalSet 1.0](https://zenodo.org/records/1193957) by Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We resample to 24 kHz, select 62 stable 800 ms windows from f6, m2, and m11, and normalize each to 0.075 RMS. Crops of 200, 420, and 740 ms contribute 7,316 frames after trimming 30 ms at each edge. Only these five vowels use recordings of singing. The [33,784-parameter profile](../song-profile.mjs) stores quantized weights and biases. Playback uses the synthesized source.

To repeat the fit with the [Python dependencies](#reproduce-the-experiment), run the following from the repository root. After reviewing the results, `node training/install-contour.mjs "$work" song` replaces the singing profile.

```sh
work=$(mktemp -d)
python training/song.py "$work"
cat "$work/song-metrics.json" "$work/song-ctc.json" "$work/song-whisper.json"
```

## Compare consonant context and sung lyrics

[This run](https://github.com/vaportown/voxel/actions/runs/51186508241) kept the timing model and sound source fixed. We added [176 sentences](extended.json) to the 64 conversational training sentences. The two fits used the same 240 sentences and the same 40 spectral targets every 10 ms. The first kept the original 210 inputs. The second added 102 inputs including neighboring sounds, distance to phone boundaries, cluster position, and which stop consonant is being released. The added inputs also increase the number of weights in the first layer.

[The comparison](compare.mjs) renders the [earlier set](unseen.json) and a [fresh set](novel.json) with three speech profiles and three versions of a repeating melody. Each syllable gets a note, sometimes tied to a second pitch. The song uses the same syllables in all three versions. The recognizers receive sound alone. The training and test sentences share words. Every word has a dictionary entry, and the fresh set shares no three-word sequence with the other sets.

Each cell counts word insertions, deletions, and substitutions. The earlier set has 90 words and the fresh set has 85. Both sets have 16 sentences.

| Render | Earlier Wav2Vec2 | Earlier Whisper | Fresh Wav2Vec2 | Fresh Whisper |
| --- | ---: | ---: | ---: | ---: |
| Speech, 64 sentences | 26 | 8 | 30 | 10 |
| Speech, 240 sentences | 14 | 8 | 19 | 2 |
| Speech, 240 with context | 11 | 4 | 13 | 2 |
| Singing, original | 71 | 52 | 65 | 67 |
| Singing, 240 sentences | 52 | 12 | 55 | 17 |
| Singing, 240 with context | 48 | 10 | 54 | 8 |

The [bundled model](../contour-profile.mjs) uses context. It has 32,824 parameters, up from 24,664. Both fits used 32,224 active frames of synthetic Kokoro bf_emma speech. The model with context had the fewest word edits on the earlier set for both tasks with both recognizers. On fresh speech, the two 240-sentence models tied on Whisper word edits. On fresh sung lyrics with context, Whisper got 10 sentences exactly right and Wav2Vec2 got one. These short clips use one melody pattern. Neither recognizer measures listener comprehension or vocal quality.

We also compared predicted band levels with aligned teacher levels on consonants and the adjoining 30 ms of vowel. On the fresh set, mean absolute error over 2,003 such frames dropped from 6.25 dB to 5.54 dB with more data, then to 5.41 dB with context. Teacher audio enters this diagnostic and training only. The [benchmark renderer](compare.mjs) makes all six versions directly from text and model weights.

To hear the bundled profiles without running training, write two volume-matched comparisons to a fresh directory. In `speech-ab.wav` the first take uses the 64-sentence model. In `lyrics-ab.wav` it uses the original singer. The second take in each file uses the model with context after a one-second gap.

```sh
takes=$(mktemp -d)
node training/listen.mjs "$takes" --context
```

To repeat the comparison with the [Python dependencies](#reproduce-the-experiment), run the following from the repository root. The first command creates an empty directory for temporary teacher files, candidate profiles, and measurements.

```sh
work=$(mktemp -d)
python training/experiment.py "$work" --context
cat "$work/ctc.json" "$work/whisper.json" "$work/transitions.json"
```

The fit saves `expanded.json` with the original input set and `contour.json` with context. After reviewing the results, `node training/install-contour.mjs "$work"` replaces the bundled profile with the context fit.

## Predict the speech spectrum

On [16 new sentences](unseen.json), Whisper transcribed nine sentences exactly with the learned spectrum and one without it. Wav2Vec2 matched one sentence exactly in each of those conditions. [The run](https://github.com/vaportown/voxel/actions/runs/51182408370) scored 90 words and 472 characters. The [earlier timing test](#measure-conversational-speech) used 12 different sentences. Compare rows within each experiment.

| Audio | Wav2Vec2 word edits | Wav2Vec2 character edits | Whisper word edits | Whisper character edits |
| --- | ---: | ---: | ---: | ---: |
| Stock Voxel with rhythm and articulation | 70 | 175 | 62 | 201 |
| Stock Voxel with predicted spectrum | 26 | 53 | 8 | 22 |
| Voxel with the teacher's spectrum | 7 | 4 | 3 | 9 |
| Kokoro bf_emma | 7 | 4 | 2 | 6 |

The third row is a **teacher-assisted diagnostic**. We gave Voxel the spectrum of Kokoro speaking each test sentence, aligned to Voxel's timing. This measures what the synthetic source can reproduce given the target spectrum. The second row predicts the spectrum from the planned sounds. [The first speech model](initial-profile.mjs) supplies this baseline for the larger experiment. Pass `--no-contour` to `node speak.mjs` to hear the first row.

[The trainer](experiment.py) aligns Kokoro's output to Voxel at syllable and vowel boundaries on the 64 conversational training sentences. A network with 24,664 parameters predicts 40 mel-spaced band levels every 10 ms from nearby phones, timing, voicing, and gain. After quantizing the weights to signed 8-bit integers, mean absolute error on the 9,708 training frames was 3.878 dB. [The renderer](../trajectory.mjs) adjusts Voxel's own spectrum in overlapping 30 ms windows. Playback needs no teacher audio.

The [control search](search.py) made 358 renders across 105 settings. It narrowed the field on 12 training sentences, then compared two finalists with the stock voice on 16 other training sentences. Wav2Vec2 loss plus penalties for changes in duration, loudness, and pitch favored the stock settings. That is why `search` matches `baseline` and `combined` matches `predicted` in the result files.

[The scorer](evaluate.py) compares normalized transcripts from [Wav2Vec2 Base 960h](recognize.py) and [Whisper tiny.en](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063). Both recognizers use the same 16 kHz resampling and receive no reference text at decoding. The dictionary covers all 126 test syllables. No three-word sequence repeats from either prior corpus, but individual words overlap. The recognizers differ by 18 word edits on the predicted spectrum. This small test leaves human comprehension, naturalness, and singing quality untested.

To reproduce the run locally, install the [Python dependencies](#reproduce-the-experiment) and run these commands from the repository root. The experiment downloads pinned models into the temporary directory. Review the results before running the last command, which writes `contour-profile.mjs`.

```sh
work=$(mktemp -d)
python training/experiment.py "$work"
cat "$work/ctc.json" "$work/whisper.json"
cat "$work/contour-metrics.json" "$work/search-metrics.json"
node training/install-contour.mjs "$work"
```

## Measure conversational speech

[The experiment](https://github.com/vaportown/voxel/actions/runs/51178285789) uses [76 short sentences](conversation.json) written for Voxel. The fit sees 351 words in 64 sentences, with 420 syllables. The test has 60 words in 12 sentences, with 92 syllables. Of 51 distinct test words, 34 are absent from the training sentences. The split shares common words and phonetic contexts. The starter dictionary covers every word. This evaluates speech with supplied pronunciations and excludes spelling guesses.

[The preparation step](conversation.mjs) preserves word boundaries, marks stress, and maps Voxel's American English syllables to approximate Kokoro inputs for bf_emma at speed 1.0. Accent differences remain. [The trainer](conversation.py) uses [Kokoro's token durations](https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py) at 25 ms per frame. It divides each space between the two adjacent sounds, excludes punctuation, and limits trailing silence using the last active 10 ms block. These estimated boundaries can differ from the sound a listener hears.

A ridge fit predicts the lengths of the onset, vowel, and coda in seconds. [The planner](../prosody.mjs) uses the syllable's sounds, stress, neighboring stress, consonant contact, and word and phrase position. Articulation uses separate hand-tuned rules for voicing during closure, stop releases, breath, lip rounding, and vowel transitions. Pitch and loudness contours use the same rules in each condition.

The 234 fitted coefficients lowered mean absolute word duration error by 35% on these sentences. Each component average excludes syllables without that component. These numbers compare planned intervals with estimated teacher intervals. The [first speech trial](#time-speech-from-kokoro) used slower reference speech, fewer sentences, and different segmentation.

| Mean absolute error in ms | Original | Contextual |
| --- | ---: | ---: |
| Onset | 18.09 | 12.91 |
| Vowel | 33.33 | 18.70 |
| Coda | 38.66 | 23.57 |
| Syllable | 44.69 | 28.01 |
| Word | 58.83 | 38.16 |
| Phrase | 140.24 | 89.01 |

| Source | Word edits per 60 words | Character edits per 335 characters |
| --- | ---: | ---: |
| Original timing and consonants | 52 | 166 |
| Articulation only | 47 | 143 |
| Rhythm only | 44 | 136 |
| Rhythm and articulation | 40 | 127 |
| Kokoro bf_emma | 2 | 3 |

This earlier comparison bypassed the learned speech spectrum. Using both controls gave the smallest error of the four Voxel settings. The 66.7% word error rate is too high to rely on the speech for unattended narration.

[The recognition check](recognize.py) uses [Wav2Vec2 Base 960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) with greedy CTC decoding. It resamples each waveform to 16 kHz and decodes it without prompts or a language model. The scorer lowercases the text, drops terminal punctuation, and keeps spaces and apostrophes in character counts. It sums insertions, deletions, and substitutions over sentences. Recognition reflects one model's response to synthetic speech. Only blind transcription by people can tell us how much they understand.

To reproduce the experiment, use the [Python environment](#reproduce-the-experiment) below. Only the final install command replaces the coefficients in the source tree. A local run keeps temporary model files and generated speech in the directory you select. The workflow exports the timing weights and numeric measurements. The first experiment also included automatic transcripts of synthetic speech in its temporary artifact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python training/conversation.py "$work"
python training/recognize.py "$work"
cat "$work/rhythm-metrics.json" "$work/recognition.json"
node training/install.mjs "$work" rhythm
```

## Edit timing weights directly

In the training sentences, 44 of 50 final codas reached the planner's upper limit of 122 ms per consonant. [The comparison](https://github.com/vaportown/voxel/actions/runs/51179708139) tests edits to the final-position and final-stress coda weights without another fit. [Each variant](variants.mjs) uses an independent copy of the model. The experiment also checks two voice settings and one combination.

```sh
work=$(mktemp -d)
node training/variants.mjs "$work"
python training/recognize.py "$work" --variants
```

We rank the candidates by character edits on every fourth training sentence, breaking ties by word edits. We score the winner and the unmodified voice on the 12 test sentences. Those sentences were also used in the first comparison, so this is an exploratory check.

| Candidate | Final codas at limit out of 50 | Character edits out of 412 | Word edits out of 83 |
| --- | ---: | ---: | ---: |
| Fitted weights at 175 Hz | 44 | 114 | 45 |
| Zero final-position weight | 15 | 114 | 43 |
| Halve both weights | 22 | 119 | 46 |
| Set final position to 24 ms and final stress to zero | 3 | 115 | 48 |
| Breath 0.12 and effort 0.75 | 44 | 124 | 50 |
| Pitch 145 Hz | 44 | 106 | 45 |
| 24 ms edit, firmer voice, and 145 Hz | 3 | 118 | 49 |

Hitting the limit less often did not predict better recognition. On the 12 test sentences, 145 Hz produced 39 word edits and 129 character edits. The original 175 Hz setting produced 40 and 127. We kept the fitted weights and 175 Hz default. Try `--pitch 145` to compare the lower voice.

## Time speech from Kokoro

[The speech and singing run](https://github.com/vaportown/voxel/actions/runs/51173479003) used the same 15 training phrases and three test phrases as the [Kokoro experiment](#training-data). The [duration fit](durations.py) learns onset, vowel, and coda lengths from 89 monosyllabic words, counting repeats. It uses 87 ridge coefficients for vowel identity and length, consonant counts and classes, and phrase position. The final punctuation span stays outside the last word. The [planner](../prosody.mjs) limits each prediction, shortens weak syllables, and applies the playback speed. Stress, loudness, pitch contours, and pauses use rules.

On 16 held-out words, the mean absolute duration error against estimated teacher boundaries was **141.75 ms** with the planner and **173.92 ms** using the training set mean for every word. Errors this large can change a rhythm substantially. Sentences with longer words and natural conversational timing need separate tests.

| Speech render | Mean absolute error across 20 centered bands |
| --- | ---: |
| Dry | 6.69 dB |
| Original Kokoro filter | 3.37 dB |
| Filter fitted at speaking pitch | 3.46 dB |

Speech defaults to the original filter at full strength. The run retains the alternative as `speech.json` for comparison. The measurements used the supplied corpus IPA and stress with a 175 Hz pitch center. They exclude text-to-phoneme errors. We used these 16 words to choose the filter, so an independent evaluation needs new phrases.

## Measure a singing voice

[Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, VocalSet: A Singing Voice Dataset, version 1.0](https://zenodo.org/records/1193957), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [importer](vocalset.py) retrieves 40 recordings in eight byte ranges totaling about 22 MB. It verifies each ZIP entry, resamples to 24 kHz, and extracts stable 800 ms windows. It maps the five vowel labels to /ɑ ɛ i o u/ and measures pitch and the spectrum of the central 400 ms. The repository contains a fitted filter and aggregate measurements. Credit the original authors and describe these changes when sharing the results.

[The fit](vowels.py) compares each spectrum with Voxel singing the corresponding pitch with vibrato disabled. It learns spectral adjustments on 62 windows from f6, m2, and m11. The test uses 30 windows from f7, a different singer.

| Singing render | Mean absolute error across 20 centered bands |
| --- | ---: |
| Dry | 7.41 dB |
| Original Kokoro filter | 6.12 dB |
| One shared EQ fitted to VocalSet | 5.48 dB |
| Vowel and pitch filter fitted to VocalSet | 4.97 dB |

The training clips yielded 26 detections of periodic pitch movement on arpeggios marked vibrato, with medians of 5.05 Hz and 56.12 cents. The studio rounds the depth to 56 cents. On straight long tones, 14 detections had medians of 5.00 Hz and 24.01 cents. The exercises differ as well as the technique. Treat the settings as an example. This study covers five isolated vowels and one test singer. It cannot establish how well listeners understand lyrics.

## Reproduce the timing and singing fits

Use the Python environment [below](#reproduce-the-experiment). For singing alone, install only NumPy 1.26.4, skip the teacher and duration scripts, and omit `durations` from the install command. The last two commands install the selected coefficients in the source tree and test them. Review the metrics before replacing a profile.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python training/teacher.py "$work" --speech
python training/durations.py "$work"
python training/vowels.py "$work"
node training/install.mjs "$work" durations singing
node --test
```

Use only `singing` or `durations` after the directory to install one model. The speech teacher writes `speech-times.json` so the timing fit cannot consume the original experiment's punctuation spans.

## Compare the original Kokoro filter

Listen with **Held-out lyrics** and change **Learned vowel filter** from 0 to 1. The recording in the build artifact plays the original first, leaves one second of silence, and plays the same score with the learned filter. Both takes use the same seed and match overall RMS. The slider uses the current level during playback.

## Training data

[The corpus](corpus.json) contains 18 short phrases written for this experiment. Each syllable has a Voxel pronunciation and a separate British English pronunciation for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M/tree/f3ff3571791e39611d31c381e3a41a3af07b4987). The transcription is approximate. For example, the UK vowel in “turn” maps to Voxel’s rhotic vowel.

1. Synthesize each phrase once with Kokoro’s bf_emma at speed 0.83. Match the predicted token durations to vowel spans using a three-frame offset. These are [estimated boundaries](https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py), so short vowels can include part of a neighbour.
2. Sing the same syllables in Voxel at G3, D4, and A4, 550 ms per note. Keep the score in charge of the pitches. Compare the two vowels using three Hann windows per span, 20 overlapping bands below 8 kHz, and log power with mean level removed.
3. Fit ridge regression to the difference in dB on 89 word occurrences in 15 phrases. The inputs are the vowel nucleus, nearest onset and coda consonants, pitch, and a constant. Repeated pitches share one speech reference per word occurrence. Compare with a second fit using only the constant, which gives every syllable the same EQ.
4. Clip predicted band adjustments to ±9 dB and reconstruct a 40-tap filter via the real cepstrum. The clip applies to band targets. The final filter response can differ. Smooth the mix at phone transitions and compensate for level changes. Score audio from [the same JavaScript renderer](../singer.mjs) used during playback.

## Reproduce the experiment

Run the [manual workflow](../.github/workflows/envelope.yml) on a public repository or use a CPU environment with Python 3.11, Node 22, curl, and a fresh virtual environment. Only training needs Python and the teacher assets. The envelope run exports coefficients, metrics, and a synthetic Voxel comparison. Only the student, delivery, and clarity runs package paired teacher and Voxel clips for listening. All runs discard the teacher weights.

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
