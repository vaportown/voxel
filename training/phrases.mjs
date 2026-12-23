import { prepare } from "./phones.mjs";

const words = (line) => line.slice(0, -1).toLowerCase().split(" ");

export function phraseRows(groups, split) {
  return Object.entries(groups[split]).flatMap(([target, lines]) =>
    lines.map((text) => ({ text, target, split })),
  );
}

export function preparePhrases(groups, dictionary, plan, reserved) {
  const train = phraseRows(groups, "train");
  const probe = phraseRows(groups, "probe");
  if (train.length !== 168 || probe.length !== 24)
    throw Error("Expected 168 training phrases and 24 separate probes.");
  const earlier = new Set(plan.slice(0, 450).map((key) => key.replace(/\(\d+\)$/, "")));
  if (Object.keys(groups.probe).some((w) => earlier.has(w)))
    throw Error("Phrase targets must stay separate from the pronunciation drills.");
  const banned = new Set([
    ...earlier,
    ...Object.keys(groups.probe),
    ...reserved.map((r) => r.target).filter(Boolean),
  ]);
  const seen = new Set(reserved.map(({ text }) => words(text).join(" ")));
  const rows = [...train, ...probe].map(({ text, target, split }) => {
    const tokens = words(text);
    const key = tokens.join(" ");
    if (
      seen.has(key) || tokens.filter((w) => w === target).length !== 1 ||
      (split === "train" && tokens.some((w) => banned.has(w)))
    )
      throw Error("Repeated phrase, missing target, or reserved word in " + text);
    seen.add(key);
    const lexicon = [...new Set(tokens)].map((w) => {
      if (!dictionary.has(w)) throw Error("Missing dictionary entry for " + w);
      return [w, dictionary.get(w)];
    });
    return prepare({ text, split, lexicon });
  });

  // Check sound classes with the same CMUdict entries used by the teacher.
  for (const [target, lines] of Object.entries(groups.train)) {
    const following = lines.map((text) => {
      const tokens = words(text);
      const next = tokens[tokens.indexOf(target) + 1];
      return next ? dictionary.get(next)[0] : "pause";
    });
    if (
      !following.includes("pause") ||
      !following.some((p) => /[012]$/.test(p)) ||
      !following.some((p) => /^(P|B|T|D|K|G)$/.test(p)) ||
      !following.some((p) => /^(F|V|TH|DH|S|Z|SH|ZH|HH)$/.test(p))
    )
      throw Error("Missing consonant transition or vowel context for " + target);
  }
  return rows;
}
