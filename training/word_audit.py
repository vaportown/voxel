"""Measure exact word retention in three groups of unseen words."""
import re

if __package__:
    from . import clarity_audit as clarity
else:
    import clarity_audit as clarity

CONTROLS = ("sm2", "rp2", "teacher")
SETS = ("ordinary", "stops", "polysyllables")


def _panel(name="transfer-words.json", sets=SETS):
    groups = clarity._groups(name, sets)
    prompts, labels = [], []
    for group, rows in groups.items():
        for row in rows:
            if not isinstance(row, dict) or row.keys() != {"target", "text"}:
                raise ValueError("Expected a target and prompt")
            target, text = row["target"], row["text"]
            if not isinstance(target, str) or not re.fullmatch("[a-z]+", target) or target in labels:
                raise ValueError("Expected distinct lowercase target words")
            if not isinstance(text, str) or not re.fullmatch(r"[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]", text):
                raise ValueError("Expected a five to nine word prompt")
            prompts.append((group, text))
            labels.append(target)
    seen = set()
    for (_, text), target in zip(prompts, labels, strict=True):
        tokens = text[:-1].lower().split()
        if [word for word in tokens if word in labels] != [target]:
            raise ValueError("Expected one matching target per prompt")
        for triple in zip(tokens, tokens[1:], tokens[2:]):
            if triple in seen:
                raise ValueError("Repeated phrase in transfer panel")
            seen.add(triple)
    return prompts, labels


def manifest():
    return _panel()[0]


def summarize(report):
    prompts, labels = _panel()
    return clarity.summarize_panel(report, prompts, labels, SETS, CONTROLS)
