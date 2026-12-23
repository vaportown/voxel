"""Score open transcription and exact word retention on the fresh flow panel."""

if __package__:
    from . import clarity_audit as clarity, word_audit
else:
    import clarity_audit as clarity, word_audit

CONTROLS = ("sm2", "teacher")
SETS = ("ordinary", "voiced", "aspirated")


def _panel(family):
    return word_audit._panel(family + "-lines.json", SETS)


def manifest(family="flow"):
    return _panel(family)[0]


def summarize(report, family="flow"):
    prompts, targets = _panel(family)
    return clarity.summarize_panel(report, prompts, targets, SETS, CONTROLS)
