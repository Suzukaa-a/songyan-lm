"""Change the speaking rate of complete training recordings without shifting their pitch."""

import numpy as np

from .unified_batches import _unpack


def tempo(wave,rate):
    import av

    graph=av.filter.Graph()
    source=graph.add_abuffer(sample_rate=16000,format="flt",layout="mono",channels=1)
    adjust=graph.add("atempo",f"{rate:.6f}")
    result=graph.add("abuffersink")
    source.link_to(adjust)
    adjust.link_to(result)
    graph.configure()
    frame=av.AudioFrame.from_ndarray(np.ascontiguousarray(wave,dtype=np.float32)[None],format="flt",layout="mono")
    frame.sample_rate=16000
    frame.pts=0
    source.push(frame)
    source.push(None)
    chunks=[]
    while True:
        try:
            chunks.append(result.pull().to_ndarray().reshape(-1))
        except av.error.EOFError:
            return np.concatenate(chunks)


def rapid_batch(args):
    waves,labels,langs=_unpack(args)
    rng=np.random.default_rng([args[2],237])
    for i,(wave,text) in enumerate(zip(waves,labels,strict=True)):
        if not text or len(wave)<16000:
            continue
        # Keep the unmodified distribution alongside faster continuous speech.
        # Long, assembled utterances have to fit the same attention window after stretching.
        seconds=len(wave)/16000.
        if seconds<34 and rng.random()<.37:
            continue
        rate=max(seconds/33.8,rng.uniform(1.04,1.34))
        waves[i]=tempo(wave,rate)
    return waves,labels,langs
