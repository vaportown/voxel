import assert from "node:assert/strict";
import { test } from "node:test";
import { diphthongs, plan, syllable, vowel } from "../plan.mjs";
import { frames } from "../contour.mjs";
import { Envelope } from "../envelope.mjs";
import spoken from "../profile.mjs";
import sung from "../singing-profile.mjs";

test("the English inventory reaches the planned phones on either side of a vowel", () => {
  const singles = [..."aeiouɑæɒɔəɚɛɝɪʊʌ"];
  assert.deepEqual(Object.keys(vowel).sort(), singles.sort());
  assert.deepEqual(diphthongs, [
    "aɪ",
    "eɪ",
    "aʊ",
    "oʊ",
    "ɔɪ",
    "ɪə",
    "ɛə",
    "ʊə",
  ]);
  for (const nucleus of [...singles, ...diphthongs]) {
    const { phones } = plan([[62, 0.48, nucleus]]);
    assert.deepEqual(
      phones.map((p) => p.symbol),
      [...nucleus],
    );
    for (const p of phones) assert.equal(p.formants, vowel[p.symbol]);
  }
  for (const symbol of "bdfhɡjklmnŋpɹstvwzðʃʒθ") {
    const text = symbol + "ɑ" + symbol;
    assert.deepEqual(syllable(text), {
      onset: [symbol],
      nucleus: "ɑ",
      coda: [symbol],
    });
    const { phones } = plan([[57, 0.5, text]]);
    assert.deepEqual(
      phones.filter((p) => !p.burst).map((p) => p.symbol),
      [...text],
    );
    assert.equal(
      phones.filter((p) => p.burst).length,
      "ptkbdɡ".includes(symbol) ? 2 : 0,
    );
    for (const p of phones) {
      assert.ok(p.end > p.start && p.formants.every(Number.isFinite));
    }
  }
});

test("IPA aliases preserve canonical timing, contacts, and targets", () => {
  for (const [alias, canonical] of [
    ["ˈgrəʊ", "ɡɹoʊ"],
    ["həʊ̯m", "hoʊm"],
    ["ɡə͡ʊt", "ɡoʊt"],
    ["bɜːrd", "bɝd"],
    ["nɜ˞s", "nɝs"],
    ["wɜ:ɹld", "wɝld"],
    ["ðə˞", "ðɚ"],
    ["hˈiˑt", "hit"],
    ["ˌɹiːd", "ɹid"],
    ["‘sta͜ɪl", "staɪl"],
    ["'tʃi:z", "tʃiz"],
    ["heə", "hɛə"],
    ["t͡ʃɛə", "tʃɛə"],
    ["d͜ʒʌd͡ʒ", "dʒʌdʒ"],
    ["ʧɜɹʧ", "tʃɝtʃ"],
    ["ʤɔɪ̯", "dʒɔɪ"],
    ["maʊ̯θ", "maʊθ"],
    ["səɹ", "səɹ"],
  ]) {
    assert.deepEqual(
      plan([[60, 0.5, alias]]),
      plan([[60, 0.5, canonical]]),
      alias,
    );
  }
  assert.deepEqual(syllable("səɹ"), {
    onset: ["s"],
    nucleus: "ə",
    coda: ["ɹ"],
  });
});

test("one sung syllable accepts one stress mark before its vowel", () => {
  for (const ipa of ["ˈhə", "hˈə", "ˌhə", "hˌə", "'hə"])
    assert.deepEqual(syllable(ipa), syllable("hə"));
  assert.deepEqual(syllable("t͡ʃˈɛə"), syllable("tʃɛə"));
  for (const ipa of [
    "ɪˈə",
    "aˌɪ",
    "əˈʊ",
    "iˈ",
    "kæˌt",
    "ˌˈhi",
    "ˈhˌə",
    "'ˈhi",
  ]) {
    assert.throws(() => plan([[60, 0.5, ipa]]), /IPA/, ipa);
  }
});

test("each affricate closes and releases into contiguous frication", () => {
  for (const [stop, fricative] of [
    ["t", "ʃ"],
    ["d", "ʒ"],
  ]) {
    const phone = stop + "͡" + fricative;
    const { phones } = plan([[60, 0.6, phone + "ɑ" + phone]]);
    for (const i of [0, 4]) {
      const [closure, burst, hiss] = phones.slice(i, i + 3);
      assert.equal(closure.symbol, stop);
      assert.equal(closure.end, burst.start);
      assert.equal(burst.symbol, stop);
      assert.ok(burst.burst && burst.damped && !burst.aspirated);
      assert.equal(burst.end, hiss.start);
      assert.equal(hiss.symbol, fricative);
      assert.ok(hiss.noise && hiss.noise[2] > 0);
      assert.equal(hiss.voice > 0, stop === "d");
    }
  }
});

test("centering vowels keep the first sound through a tie and fit both envelope models", () => {
  for (const nucleus of ["ɪə", "ɛə", "ʊə"]) {
    const line = [
      [56, 0.4, nucleus],
      [59, 0.5, "-"],
    ];
    const score = plan(line);
    const [vowel, schwa] = score.phones;
    assert.equal(vowel.symbol, nucleus[0]);
    assert.ok(vowel.end > score.notes[1].start);
    assert.equal(schwa.symbol, "ə");
    assert.equal(schwa.start, vowel.end);
    for (const model of [spoken, sung]) {
      const filter = new Envelope(model, score.notes);
      filter.target(1, 1);
      assert.ok(filter.h.every(Number.isFinite));
    }
    for (const version of [1, 2]) {
      const x = Array.from(frames(line, 110, 0.2, score, version));
      // The centre one-hot block starts at 80. Zero denotes silence.
      for (const i of [40, 104]) {
        assert.equal(x[i][80], 0);
        assert.equal(x[i].slice(81, 120).indexOf(2) >= 0, true);
      }
      assert.notDeepEqual(x[40].slice(80, 120), x[104].slice(80, 120));
    }
  }
});

test("reject unmodelled phones and malformed ties without dropping diacritics", () => {
  for (const bad of [
    "",
    "tʃ",
    "ə͡",
    "͜i",
    "ʃ͡ti",
    "ti̯",
    "ə˞˞",
    "iɛ",
    "aɑ",
    "aɪə",
    "ɜː",
    "həloʊ",
    "ba.t",
    "ŋ̍",
    "ʔi",
    "fɔ̃",
    "iʰ",
    "ɯ",
    "çɑ",
    "xɑ",
    "ʊu",
    "👍",
    null,
  ]) {
    assert.throws(() => syllable(bad), /IPA/, String(bad));
  }
});
