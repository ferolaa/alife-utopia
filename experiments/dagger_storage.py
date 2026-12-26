"""Synthetic storage sizing only. No dataset, simulator, optimizer or policy is used."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from dagger.storage import ENVELOPE, MIB, RESERVE, checkpoint, pack, restore, unpack


def benchmark():
    rng = np.random.default_rng(6107)
    start = perf_counter()
    sizes = {}

    def measure(key, arrays, copies, allowance):
        blob = pack(arrays)
        copy, _ = unpack(blob)
        for k, x in arrays.items():
            y = copy[k]
            if (x.shape, x.dtype, x.tobytes()) != (y.shape, y.dtype, y.tobytes()):
                raise ValueError('lossy round trip')
        sizes[key] = dict(raw=sum(x.nbytes for x in arrays.values()), compressed=len(blob),
                          copies=copies, metadata_allowance=allowance)

    for profile in ('structured', 'dense'):
        for kind, families in [('training',288), ('diagnostic',144)]:
            n = 141*families
            if profile == 'structured':
                x = rng.integers(-4, 5, size=(2048,12)).astype(np.float32)/4
                x = x[rng.integers(len(x),size=n)]
                x[:,3] = rng.random(n,dtype=np.float32)
            else:
                x = rng.standard_normal((n,12),dtype=np.float32)
            ticks = np.repeat(np.arange(100,dtype=np.uint8), [1]*59+[2]*41)
            actor = np.concatenate([np.zeros(59,dtype=np.uint8), np.tile(np.arange(2,dtype=np.uint8),41)])
            arrays = dict(x=x, tick=np.tile(ticks,families), agent=np.tile(actor,families),
                          action=rng.integers(6,size=n,dtype=np.uint8))
            if kind == 'diagnostic':
                arrays.update(offline_labels=rng.integers(6,size=n,dtype=np.uint8),
                              on_teacher=rng.integers(6,size=n,dtype=np.uint8),
                              logits=rng.standard_normal((n,6), dtype=np.float32),
                              on_teacher_logits=rng.standard_normal((n,6),dtype=np.float32))
            measure(profile+'_'+kind, arrays, 68 if kind=='training' else 290, 512*1024)
    measure('admissions', dict(index=np.arange(5760,dtype=np.uint32)*7,
                               label=rng.integers(6,size=5760,dtype=np.uint8)), 68, 64*1024)
    # Synthetic high-entropy payloads approximate parameters and two moment buffers.
    for name, count in [('original',234), ('deep',5382)]:
        for stage, copies in [('plain',328),('growing',512)]:
            fake = dict(values=torch.from_numpy(rng.standard_normal((3,count),dtype=np.float32)),
                        generator=torch.from_numpy(rng.integers(256,size=5056,dtype=np.uint8)),
                        permutation=torch.from_numpy(rng.permutation(59462 if stage=='growing' else 0)
                                                     .astype(np.int32)))
            blob = checkpoint(fake)
            decoded = restore(blob)
            if not all(torch.equal(fake[k], decoded[k]) for k in fake):
                raise ValueError('checkpoint round trip')
            sizes[name+'_'+stage] = dict(raw=sum(t.nbytes for t in fake.values()), compressed=len(blob),
                                         copies=copies, metadata_allowance=64*1024)
    projections = {}
    for profile in ('structured', 'dense'):
        items = [v for key,v in sizes.items() if key.startswith(profile) or
                 not key.startswith(('structured','dense'))]
        payload = sum(v['compressed']*v['copies'] for v in items)
        total = payload + sum(v['metadata_allowance']*v['copies'] for v in items)
        db = int(total*1.15) + MIB  # page overhead and campaign manifest
        projections[profile] = dict(numeric_bytes=payload, estimated_database_bytes=db,
                                    peak_including_journal_and_export=db+256*MIB)
    return dict(seed=6107, seconds=perf_counter()-start, measurements=sizes, projections=projections,
                planning_envelope=ENVELOPE, free_space_reserve=RESERVE)


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
