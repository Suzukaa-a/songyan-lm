"""Track unique audio intervals and replay the deterministic short-turn sampler."""

from collections import Counter, defaultdict, deque
from pathlib import Path

from .unified_batches import bucket


class Exposure:
    """Count a passage only once, including when its parent is later played in full."""

    def __init__(self):
        self.intervals = defaultdict(lambda: defaultdict(set))
        self.seen = Counter()
        self.duration = Counter()

    def observe(self, items):
        for group in items:
            if not group:
                self.seen["silence"] += 1
            for row in group:
                k = bucket(row)
                name = (Path(row["tar"]).name, row["member"])
                a, b = row.get("turn", (0, round(16000*row["duration"])))
                self.seen[k] += 1
                self.duration[k] += b-a
                self.intervals[k][name].add((a, b))

    def summary(self):
        report = {}
        for group, recordings in sorted(self.intervals.items()):
            length = 0
            for regions in recordings.values():
                stop = 0
                for a, b in sorted(regions):
                    length += max(0, b-max(a, stop))
                    stop = max(stop, b)
            report[group] = dict(draws=self.seen[group], recordings=len(recordings),
                                 hours=round(self.duration[group]/57600000, 3),
                                 unique_hours=round(length/57600000, 3))
        return report


def replay_turns(stream, count, exposure):
    # Only the main process chooses records. Worker-side decoding never advances that RNG.
    # Replay the lookahead queue as well as the disabled hotword draws after each refill.
    if stream.hotwords or stream.edge_jitter or stream.concat or stream.future:
        raise ValueError("Replay requires a fresh clean single-recording stream")
    pending = deque()
    depth = 2*stream.workers
    for _ in range(count+depth):
        items = stream.next_items()
        seed = stream.rng.randrange(2**32)
        pending.append((items, seed))
        if len(pending) <= depth:
            continue
        records, _ = pending.popleft()
        exposure.observe(records)
        for _ in records:
            stream.rng.random()
    for items, seed in pending:
        call = (stream.root, items, seed, stream.noise)
        stream.future.append((items, stream.pool.apply_async(stream.unpack, (call,))))

