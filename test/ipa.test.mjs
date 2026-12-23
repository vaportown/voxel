import assert from "node:assert/strict";
import { test } from "node:test";
import {
  consonant,
  diphthongs,
  plan,
  syllabics,
  syllable,
  vowel,
} from "../plan.mjs";
import { frames } from "../contour.mjs";
import { Envelope } from "../envelope.mjs";
import spoken from "../profile.mjs";
import sung from "../singing-profile.mjs";

test("the English inventory reaches the planned phones on either side of a vowel", () => {
  const singles = [..."aeiouɑæɒɔəɚɛɜɝɪʊʌ"];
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
  const consonants = [..."bdfhɡjklmnŋpɹstvwzðʃʒθɾʔ"];
  assert.deepEqual([...consonant].sort(), consonants.sort());
  for (const symbol of consonants) {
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
    ["bɜːd", "bɜd"],
    ["bɜɹd", "bɝd"],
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

test("nasalization applies to the whole nucleus and survives a pitch change", () => {
  for (const v of Object.keys(vowel)) {
    const nasal = v + "\u0303";
    const expected = { ...syllable(v), nasal: true };
    assert.deepEqual(syllable(nasal), expected);
    assert.deepEqual(syllable(nasal.normalize("NFC") + "ː"), expected);
    const { phones } = plan([[60, 0.3, nasal]]);
    assert.ok(phones[0].nasal);
  }
  for (const [first, last] of diphthongs) {
    const expected = { ...syllable(first + last), nasal: true };
    assert.deepEqual(syllable(first + "̃" + last), expected);
    assert.deepEqual(syllable(first + last + "̃"), expected);
  }
  const { phones } = plan([
    [52, 0.2, "sã͡ɪ̯̃z"],
    [55, 0.25, "-"],
  ]);
  assert.equal(phones[1].group.nucleus, "aɪ");
  assert.ok(phones[1].group.nasal);
  assert.deepEqual(phones.map((p) => p.nasal), [false, true, true, false]);
  assert.ok(phones[1].end > 0.4);
});

test("syllabic consonants take the entire sustain between clusters", () => {
  assert.deepEqual(syllabics, ["n̩", "m̩", "l̩", "ŋ̍"]);
  assert.deepEqual(syllable("ŋ̩"), syllable("ŋ̍"));
  for (const nucleus of syllabics) {
    const text = "stˈ" + nucleus + "dz";
    assert.deepEqual(syllable(text), {
      onset: ["s", "t"],
      nucleus,
      coda: ["d", "z"],
    });
    const { phones, notes } = plan([
      [60, 0.2, text],
      [64, 0.3, "-"],
    ]);
    assert.equal(phones.filter((p) => p.syllabic).length, 1);
    assert.ok(phones.every((p) => !(p.symbol in vowel)));
    const p = phones.find((p) => p.syllabic);
    assert.equal(p.symbol, nucleus[0]);
    assert.equal(p.nasal, p.symbol !== "l");
    assert.equal(p.start, notes[0].start);
    assert.ok(p.end > notes[1].start);
    assert.equal(p.group, notes[1].group);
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
    "ɜːː",
    "həloʊ",
    "ba.t",
    "n̍",
    "ŋ̩̍",
    "nˈ̩",
    "l̩̩",
    "n̩l̩",
    "n̩ɪ",
    "ən̩",
    "m̩̃",
    "ɾ̩",
    "ʔ",
    "̃ɔ",
    "f̃ɔ",
    "fɔ̃̃",
    "ɔs̃",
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
