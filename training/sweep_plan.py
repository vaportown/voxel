"""Allocate independent speech evaluations within one dispatch's runner limit."""
import json
import sys

# Maximum shards per lane. Only split fits that can combine independent batches.
SWEEPS = {
    "phase": dict(blends=1, synths=1, wide=1, singing=1),
    "phase-probe": dict(regression=1, pulses=1, pace=1, filters=1, oracle=1),
    "phase-sequence": dict(gru=1, conv=1, aligned=1),
    "phase-refine": dict(impulses=1, details=1),
    "phase-check": dict(confirm=1, repeat=1, thirds=1),
    "phase-shape": dict(accents=1, clarity=1, sequence=1, strength=1, refine=1, split=1),
    "phase-diagnostics": dict(cross=1, scale=1, melody=1),
    "phase-combine": dict(duel=2, combine=2, localized=2),
    "phase-evaluate": dict(held=2, again=2, register=1, anchor=1),
    "phase-spectrum": dict(envelope=1, broad=1, winner=1),
    "phase-clarify": dict(edges=2, cues=2, weights=2),
    "phase-voice": dict(mask=1, ranges=4),
    "phase-transfer": dict(holdback=3, recheck=3),
    "phase-wordcheck": dict(words=3, wordcheck=3),
    "phase-landing": dict(landing=1),
    "phase-onsets": dict(entry=1, rare=1),
    "phase-vot-context": dict(votcontext=1),
    "phase-vot-later": dict(votlate=1, votback=2, safety=1),
    "phase-vot": dict(vottext=2, votchoices=1, votcheck=2, safety=1),
    "phase-nuclei": dict(fieldnuclei=2, fieldjoins=2, fieldrepeat=3, safety=1),
    "phase-protect": dict(fieldprotect=2, fieldretain=2, fieldregress=2, safety=1),
    "phase-field-repeat": dict(fieldback=2, fieldrebuild=2, fieldrestore=2),
    "phase-field": dict(fieldvocoder=2, fieldtext=1, fieldcheck=1, fieldconfirm=1, safety=1),
    "phase-field-fit": dict(fieldfit=3),
    "phase-feedback": dict(feedbacktext=2, feedbackcheck=2, safety=1),
    "phase-feedback-context": dict(feedbackrepeat=3, feedbackhalf=2),
    "phase-feedback-fit": dict(feedbackfit=2),
    "phase-vot-fit": dict(votfit=2),
    "phase-wave-fit": dict(wavefit=2),
    "phase-wave": dict(wavetext=2, wavepairs=1, wavecheck=2, safety=1),
    "phase-labial-fit": dict(labialfit=1),
    "phase-labial": dict(labialtext=2, labialpairs=1, labialcheck=2, safety=1),
    "phase-clock": dict(transferplace=2, clockpairs=1, clockcheck=2, safety=1),
    "phase-place": dict(placetext=2, placepairs=1, placecheck=2, safety=1),
    "phase-shared": dict(shared=5, safety=1),
    "phase-sibilants": dict(jetpairs=3, jetcheck=2, safety=1),
    "phase-fricatives": dict(barpairs=3, barcheck=2, safety=1),
    "phase-hearing": dict(cycletext=2, cyclepairs=2, cyclecheck=2),
    "phase-listen": dict(passage=2, listening=2, flowcheck=2),
    "phase-periodicity": dict(periodicity=1),
    "phase-dispersion": dict(dispersion=5, safety=1),
    "phase-cycle": dict(cycle=5, safety=1),
    "phase-flow": dict(flow=5, safety=1),
    "phase-diction": dict(diction=4),
    "phase-timbre": dict(vowels=1, sustain=1),
    "phase-tract": dict(tract=1),
    "phase-registers": dict(bass=1),
    "phase-verify": dict(newtext=3, backtest=2, reprise=1),
    "phase-articulate": dict(guide=4, lyric=1),
    "phase-phonetics": dict(phonetics=1),
    "phase-switch": dict(voicing=4, range=1),
}


def plan(model, runners=6):
    if model not in SWEEPS:
        raise ValueError("Choose a phase model from the workflow.")
    if str(runners) not in ("1", "2", "4", "6"):
        raise ValueError("Choose 1, 2, 4, or 6 runners.")
    limit = int(runners)
    caps = SWEEPS[model]
    # When lanes already outnumber runners, max-parallel queues the excess.
    # Otherwise balance spare workers across lanes without adding another wave.
    counts = dict.fromkeys(caps, 1)
    # The three independent objectives run once each, even if a smaller
    # runner limit queues one behind another.
    # Queue the fast singing comparison behind a split worker when
    # needed so the 194 regression cases can also run in parallel.
    if model in ("phase-field-fit", "phase-protect", "phase-nuclei"):
        counts.update(caps)
    for _ in range(limit - len(counts)):
        eligible = [name for name in caps if counts[name] < caps[name]]
        if not eligible:
            break
        counts[min(eligible, key=counts.get)] += 1

    workers, collect = [], []
    for name, parts in counts.items():
        lane = "phase-" + name
        workers.extend(dict(lane=lane, part=i, parts=parts) for i in range(parts))
        if parts > 1:
            collect.append(dict(lane=lane, parts=parts))
    return dict(workers=workers, collect=collect, limit=limit)


def main(args):
    if len(args) not in (1, 2):
        raise SystemExit("Run python3 training/sweep_plan.py MODEL [RUNNERS].")
    try:
        result = plan(*args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for key, value in result.items():
        print(f"{key}={json.dumps(value, separators=(',', ':'))}")


if __name__ == "__main__":
    main(sys.argv[1:])
