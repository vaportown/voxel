"""Learn a second profile from singing and compare on a different singer."""
from pathlib import Path
import json
import sys
import subprocess
import numpy as np
from fit import HERE, spectrum, fit
from vocalset import examples


def run(work):
    data = list(examples(work))
    train = {r['singer'] for r in data if r['split']=='train'}
    test = {r['singer'] for r in data if r['split']=='test'}
    if not train or not test or train & test:
        raise ValueError('Invalid singer split')
    rows = [{k:r[k] for k in ('pitch','ipa','split')} for r in data]
    (work/'tones.json').write_text(json.dumps(rows,allow_nan=False))

    def measure(mode):
        subprocess.run(['node',str(HERE/'tones.mjs'),str(work),mode],check=True)
        pairs = {}
        for m in json.loads((work/'measurements.json').read_text()):
            i = m['index']
            y = np.fromfile(work/m['file'],dtype='<f4')
            residual = np.asarray(data[i]['target']) - spectrum(y,.38,.85)
            pairs[i] = (data[i]['split'],m['features'],residual)
        return pairs

    dry = measure('dry')
    for label in ('fixed','singing'):
        model = fit(dry, shared=label=='fixed')
        (work/(label+'.json')).write_text(json.dumps(model,allow_nan=False))
    report = {'train_singers':sorted(train),'test_singers':sorted(test),
              'train_windows':sum(r['split']=='train' for r in data),
              'test_windows':sum(r['split']=='test' for r in data)}
    for label in ('dry','kokoro','fixed','singing'):
        pairs = dry if label=='dry' else measure(label)
        errors = [abs(v) for split,_,v in pairs.values() if split=='test']
        if len(errors)!=report['test_windows']:
            raise ValueError("Test set mismatch")
        report[label+'_mae_db'] = round(float(np.mean(errors)),4)
    for technique in ("straight","vibrato"):
        detected = [r for r in data if r['split']=='train' and r['technique']==technique
                    and r['vibrato_hz'] and r['vibrato_cents']]
        report[technique+"_detections"] = len(detected)
        if detected:
            for key in ('vibrato_hz','vibrato_cents'):
                report[technique+'_'+key] = round(float(np.median([r[key] for r in detected])),2)
    result = json.dumps(report,allow_nan=False,indent=2)
    print(result)
    (work/'singing-metrics.json').write_text(result)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
