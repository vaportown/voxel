"""Join cached acoustic data to a new batch without mixing held-out examples into training."""
import json
from hashlib import sha256

if __package__:
    from . import contacts
else:
    import contacts


# Input vectors, frame labels, sentence indices, and local times from the
# 410+32 corpus in run 51225475309. Exclude the CPU-dependent target bands.
CONTACTS_INPUTS = "5608ed177b394b9b659dde3de0d4c8ee155a86bb704c8a029f969fc637d33f4a"


def fingerprint(cache, inputs):
    digest = sha256()
    for split in ("train", "probe"):
        for part in (0, 1):
            size = 4 * (inputs + 43)
            with (cache / f"{split}-{part}.f32").open("rb") as stream:
                while row := stream.read(size):
                    if len(row) != size:
                        raise ValueError("Truncated feature row")
                    digest.update(row[:inputs * 4])
                    digest.update(row[-12:])
    return digest.hexdigest()


# Run 51235963418, including targets, the frozen projection anchor, and
# the previous fitted model. Reject a stale plan before starting the teacher.
PILOT = {
    "initial.json": "09020ccde75181b22f3aad981e1c466e3d4bb511ee710917206514215a4c3419",
    "train.f32": "b2c8ce72f1be4b0e4c3598547b677442c0ceb38ae5b4b656e6147b95e6fad88c",
    "probe.f32": "05fd21cf032dc97c2728614493620013df1bb353b3da4dbe3f2a053d1d1833be",
    "dimensions.json": "55f335b72494cc79af98f6f1f1ffd2be346a92ed62265d02ca78236ce09267a1",
    "adapted.json": "9008f8d46236c8d967117f84a6c7540bd4c89f02e25bd36fe32989d165817a7b",
}
PLAN = "f022f4a460014771e896393bcd002de26b181188453ee46e1a00e7b7b5ad0b43"


def reference(shape, previous):
    if ("freshDrillProbes" in shape) != (previous is not None):
        raise ValueError("Supply --previous only for the continuation, using the saved pilot")
    if previous is not None:
        data = (previous / "adapted.json").read_bytes()
        if sha256(data).hexdigest() != PILOT["adapted.json"]:
            raise ValueError("Expected the 75-pronunciation pilot as reference")
        return json.loads(data)


def check_pilot(work, cache):
    from hashlib import file_digest
    for root, files in ((work, {"plan.json": PLAN, "initial.json": PILOT["initial.json"]}),
                        (cache, PILOT)):
        for name, expected in files.items():
            with (root / name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected pilot input {name}")


def combine(work, cache, shape):
    if fingerprint(cache, shape["inputs"]) != CONTACTS_INPUTS:
        raise ValueError("Expected the Contacts training and probe inputs in corpus order")
    shape["replayInputs"] = CONTACTS_INPUTS
    contacts.assemble(cache)
    return append(work, cache, shape)


def append(work, cache, shape):
    import numpy as np
    prior = json.loads((cache / "dimensions.json").read_text())
    if any(prior[k] != shape[k] for k in ("inputs", "outputs", "prefix")):
        raise ValueError("Incompatible acoustic feature layout")
    if prior.get("drillProbes"):
        shape["freshDrillProbes"] = shape["drillProbes"]
        shape["drillProbes"] += prior["drillProbes"]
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
