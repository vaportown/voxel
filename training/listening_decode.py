"""Build full-sentence CTC labels for one shared forward pass per take."""


def labels(row):
    if "alternatives" in row:
        texts = row["alternatives"]
        if ("foil" in row or not isinstance(texts, list) or len(texts) != 4 or
                any(not isinstance(t, str) or not t.endswith((".", "?")) for t in texts) or
                row["text"] not in texts):
            raise ValueError("Expected four candidate sentences including the spoken one")
    else:
        texts = [row["text"], row["foil"]]
    # Quartets always use the same p/t/k/g order, pairs use target then foil.
    result = [text[:-1].upper().replace(" ", "|") for text in texts]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate CTC labels")
    return result
