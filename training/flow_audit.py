"""Score open transcription and exact word retention on the fresh flow panel."""

if __package__:
    from . import clarity_audit as clarity, word_audit
else:
    import clarity_audit as clarity, word_audit

CONTROLS = ("sm2", "teacher")
SETS = ("ordinary", "voiced", "aspirated")


def _panel():
    return word_audit._panel("flow-lines.json", SETS)


def manifest():
    return _panel()[0]


def summarize(report):
    prompts, targets = _panel()
    return clarity.summarize_panel(report, prompts, targets, SETS, CONTROLS)
