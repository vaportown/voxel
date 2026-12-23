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
  const banned = new Set([
    ...plan.slice(0, 450).map((key) => key.replace(/\(\d+\)$/, "")),
    ...Object.keys(groups.probe),
    ...reserved.map((r) => r.target).filter(Boolean),
  ]);
  const seen = new Set(reserved.map(({ text }) => words(text).join(" ")));
  return [...train, ...probe].map(({ text, target, split }) => {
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
}
