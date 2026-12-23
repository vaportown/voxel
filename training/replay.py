"""Join cached acoustic data to a new batch without mixing held-out examples into training."""
import json
if __package__:
    from . import contacts
else:
    import contacts


def combine(work, cache, shape):
    import numpy as np
    contacts.assemble(cache)
    prior = json.loads((cache / "dimensions.json").read_text())
    if any(prior[k] != shape[k] for k in ("inputs", "outputs", "prefix")):
        raise ValueError("Incompatible acoustic feature layout")
    width = shape["inputs"] + 43
    old_count, new_count = prior["train"]["rows"], shape["train"]["rows"]

    def read(root, spec, split, start):
        path = root / (split + ".f32")
        count = spec[split]["frames"]
        if path.stat().st_size != count * width * 4:
            raise ValueError("Truncated acoustic cache")
        data = np.memmap(path, dtype="<f4", mode="c", shape=(count, width))
        ids = data[:, -2]
        head = np.r_[True, ids[1:] != ids[:-1]]
        if not np.array_equal(ids[head], np.arange(start, start + spec[split]["rows"])):
            raise ValueError("Unexpected sentence order in acoustic cache")
        return data

    old = read(cache, prior, "train", 0)
    new = read(work, shape, "train", 0)
    drills = read(work, shape, "probe", new_count)
    ordinary = read(cache, prior, "probe", old_count)
    # Training IDs are contiguous, followed by the new probes, then the
    # older probes. Each frame's local time and target remain unchanged.
    new[:, -2] += old_count
    drills[:, -2] += old_count
    ordinary[:, -2] += new_count + shape["probe"]["rows"]
    for split, pair in [("train", (old, new)), ("probe", (drills, ordinary))]:
        target = work / (split + ".f32")
        temp = target.with_suffix(".next")
        with temp.open("wb") as stream:
            for data in pair:
                data.tofile(stream)
        temp.replace(target)
        for field in ("rows", "syllables", "frames"):
            shape[split][field] += prior[split][field]
    return shape
