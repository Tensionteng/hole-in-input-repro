import json,sys
from pathlib import Path
import numpy as np
r=Path(sys.argv[1]);z=np.load(r/'pool/random_pool.npz');row=z['source_row_id'];ds=z['src'];rng=np.random.default_rng(20261107)
labels=np.full(len(row),'excluded',dtype='<U10');report={}
for dataset in sorted(set(ds)):
 ids=np.unique(row[ds==dataset]);rng.shuffle(ids)
 if len(ids)<2:report[str(dataset)]={'rows':len(ids),'excluded_windows':int((ds==dataset).sum()),'reason':'single source row'};continue
 n=max(1,min(len(ids)-1,int(round(len(ids)/3))))
 labels[np.isin(row,ids[:n])]='validation';labels[np.isin(row,ids[n:])]='test'
 report[str(dataset)]={'rows':len(ids),'validation_rows':n,'test_rows':len(ids)-n,'validation_windows':int(((ds==dataset)&(labels=='validation')).sum()),'test_windows':int(((ds==dataset)&(labels=='test')).sum())}
assert not set(row[labels=='validation'])&set(row[labels=='test'])
np.save(r/'pool/fill_selection_split.npy',labels)
(r/'pool/fill_selection_split.json').write_text(json.dumps(dict(seed=20261107,defined_before_inference=True,group='dataset/file/source-row; all variates and overlapping windows together',counts={str(k):int((labels==k).sum()) for k in np.unique(labels)},datasets=report),indent=2)+'\n')
print((r/'pool/fill_selection_split.json').read_text())
