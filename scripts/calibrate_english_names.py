#!/usr/bin/env python3
"""Estimate the value of public spellings on unprompted English transcriptions.

Usage: python scripts/calibrate_english_names.py --public englishPublic --cmu cmudict.dict
       --train englishPublic/fit.jsonl.gz --control englishPublic/control.jsonl.gz
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from math import log1p
from pathlib import Path
import re
from time import monotonic

import numpy as np

from songyan_omni.data_utils import tokenize_for_mer


TERM = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
GROUPS = str.maketrans("bpckqgfvdtzsyx","bbkkkkffddssik")
VOWELS = re.compile("[aeiou]+")
DOUBLES = re.compile(r"(.)\1+")
INITIAL = re.compile(r"^(?:kn|gn|pn)")
SOFT_C = re.compile(r"c(?=[eiy])")
SILENT = re.compile(r"gh(?=[td]|$)")


def key(text):
    # Retrieve plausible spellings only. This consonant index cannot determine
    # the winning word without evidence from the name and context.
    text = INITIAL.sub("n", text)
    text = SOFT_C.sub("s", text)
    text = SILENT.sub("", text)
    for a, b in (("ph", "f"), ("tch", "ch"), ("sh", "j"), ("tion", "jn"),
                 ("sch", "j"), ("ch", "j"), ("wh", "w"), ("th", "d")):
        text = text.replace(a, b)
    text = text.translate(GROUPS)
    return ("a" if text[:1] in "aeiou" else "")+DOUBLES.sub(r"\1", VOWELS.sub("", text))


@lru_cache(maxsize=400000)
def sound(text):
    return key(text)


def observations(text, known):
    spans = list(TERM.finditer(text))
    words = [s.group().lower() for s in spans]
    for i, match in enumerate(spans):
        part = match.group()
        name = part.istitle() and len(part) > 1
        if not name and (words[i] in known or len(part)<4):
            continue
        for n in (1, 2):
            j = i+n
            if j > len(words):
                continue
            old = text[match.start():spans[j-1].end()]
            if n==2 and (not old.replace(" ", "").isalpha() or len(words[j-1])>10):
                continue
            term = "".join(words[i:j])
            if not 4<=len(term)<=20 or not term.isascii() or not term.isalpha():
                continue
            code = sound(term)
            if len(code)<2:
                continue
            left = words[i-1] if i else ""
            right = words[j] if j<len(words) else ""
            yield (match.start(), spans[j-1].end(), left, right, old, term, code, name, i==0, n)


def inventory(folder, wanted, minimum):
    import pyarrow.parquet as pq
    freq = {}
    possible = defaultdict(list)
    for batch in pq.ParquetFile(folder/"word.parquet").iter_batches(batch_size=131072):
        for word, hits in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
            if hits<minimum:
                continue
            freq[word] = hits
            if hits<2 or len(word)<4:
                continue
            code = key(word)
            if code in wanted:
                possible[code].append(word)
    return freq, possible


def adjacent(folder, needed):
    import pyarrow.parquet as pq
    import duckdb
    import pyarrow as pa
    conn = duckdb.connect(config={"threads": 4, "memory_limit": "15GB", "max_temp_directory_size": "0B"})
    conn.register("requested",pa.table({"edge":pa.array(list(needed), type=pa.string())}))
    conn.register("titles", pq.ParquetFile(folder/"pair.parquet").read())
    # This projection is identical to querying the full unfiltered table
    # one spelling at a time. No reference words are used for lookups.
    counts = conn.sql("""
        with names as (select string_split(label, ' ') as terms from titles),
        pairs as (select unnest(list_transform(range(1, length(terms)),
                 i -> terms[i] || ' ' || terms[i+1])) as edge from names)
        select edge, count(*) as hits from pairs semi join requested using(edge) group by edge
    """).fetchall()
    conn.close()
    return dict(counts)


def prepare(texts, root, known, *, minimum=1, unigram=False):
    from rapidfuzz.distance import Levenshtein as distance
    start = monotonic()
    trials = {text: list(observations(text, known)) for text in texts}
    wanted = {obs[6] for series in trials.values() for obs in series}
    freq, possible = inventory(root, wanted, minimum)
    print("Spelling retrieval", len(trials), len(wanted), len(freq), round(monotonic()-start,1), flush=True)

    @lru_cache(maxsize=400000)
    def shortlist(term, code):
        rivals = []
        for word in possible.get(code, ()):
            if word == term or abs(len(term)-len(word)) > 3:
                continue
            delta = distance.distance(term, word, score_cutoff=4)
            if delta > min(4, max(len(term),len(word))*.5):
                continue
            rivals.append((delta, -freq[word], word))
        rivals.sort()
        return [t[2] for t in rivals[:36]]

    needed = set()
    for series in (() if unigram else trials.values()):
        for _, _, left, right, old, term, code, _, _, n in series:
            for word in [term, *shortlist(term, code)]:
                if left:
                    needed.add(left+" "+word)
                if right:
                    needed.add(word+" "+right)
    print("Spelling pairs", len(needed), round(monotonic()-start,1), flush=True)
    pairs = adjacent(root, needed) if needed else {}
    print("Spelling observed", len(pairs), round(monotonic()-start,1), flush=True)

    def context(left, right, word):
        a, b = pairs.get(left+" "+word, 0), pairs.get(word+" "+right, 0)
        return max(a,b), min(a,b)

    def edits(series):
        out = []
        for i,j,left,right,old,term,code,name,initial,n in series:
            before = context(left,right,term)
            pool = shortlist(term,code)
            for w in pool+([term] if n==2 and freq.get(term,0)>1 else []):
                after = context(left,right,w)
                dist = distance.distance(term, w)
                prior = freq.get(term,0)
                if not after[0] and (freq[w] < 8 or dist>3 or (prior>20 and freq[w]<prior)):
                    continue
                replacement = w.capitalize() if name else w
                item = [n, name, initial, len(term), len(code), term in known, w in known,
                        term[0]==w[0], term[-1]==w[-1], term[:2]==w[:2], term[-2:]==w[-2:],
                        dist, dist/max(len(w),len(term)), len(term)-len(w), len(pool),
                        log1p(prior), log1p(freq[w]), log1p(freq[w])-log1p(prior),
                        log1p(before[0]), log1p(before[1]), log1p(after[0]), log1p(after[1]),
                        log1p(after[0])-log1p(before[0]), len(left), len(right),
                        log1p(freq.get(left,0)), log1p(freq.get(right,0))]
                out.append((i,j,replacement,item))
        return out

    return {text: edits(series) for text, series in trials.items()}


def apply(text, choices, scores, threshold):
    accepted = []
    for k in np.argsort(-np.asarray(scores)):
        if scores[k] < threshold:
            break
        i,j,word,_ = choices[k]
        if not any(a<j and b>i for a,b,_ in accepted):
            accepted.append((i,j,word))
    for i,j,word in sorted(accepted, reverse=True):
        text = text[:i]+word+text[j:]
    return text


def losses(text, ref, choices):
    from rapidfuzz.distance import Levenshtein
    truth = tokenize_for_mer(ref, lang="en")
    def error(s):
        return Levenshtein.distance(truth,tokenize_for_mer(s,lang="en"))
    base = error(text)
    return np.asarray([base-error(text[:i]+w+text[j:]) for i,j,w,_ in choices], dtype=float)


def read(path):
    with gzip.open(path, "rt") as src:
        return list(map(json.loads,src))


def evaluate(rows, options, model, threshold):
    from rapidfuzz.distance import Levenshtein
    groups = defaultdict(list)
    features = [f for _,_,s in rows for *_,f in options[s]]
    scores = model.predict_proba(np.asarray(features,dtype=np.float32))[:,1] if features else []
    index = 0
    for key, ref, text in rows:
        values = options[text]
        part = scores[index:index+len(values)]
        index += len(values)
        selected = apply(text,values,part,threshold)
        truth = tokenize_for_mer(ref,lang="en")
        def rate(s):
            return 100*Levenshtein.distance(truth,tokenize_for_mer(s,lang="en"))/max(1,len(truth))
        oracle = apply(text,values,losses(text,ref,values),.5)
        groups[key].append((rate(text),rate(selected),rate(oracle)))
    for tag, series in groups.items():
        a = np.asarray(series)
        delta = a[:,1]-a[:,0]
        rng = np.random.default_rng(49202)
        interval = np.quantile(rng.choice(delta,(2500,len(delta))).mean(1),[.025,.975])
        print("Spelling trial",tag,len(series),a.mean(0).round(4).tolist(),int((delta<0).sum()),
              int((delta>0).sum()),interval.round(4).tolist(),flush=True)


def export_fit(model, threshold, x, file):
    # Only plain numeric splits and leaf weights are needed for inference.
    # Validate the export on observed examples before saving it.
    trees = []
    result = np.full(len(x),float(model._baseline_prediction[0,0]))
    for block in model._predictors:
        tree = block[0]
        splits = [[int(r["feature_idx"]),float(r["num_threshold"]),int(r["left"]),
                   int(r["right"]),float(r["value"])] for r in tree.nodes]
        trees.append(splits)
        def add(idx, rows):
            feature, point, left, right, value = splits[idx]
            if left == right:
                result[rows] += value
                return
            mask = x[rows,feature]<=point
            add(left, rows[mask])
            add(right, rows[~mask])
        add(0,np.arange(len(x)))
    np.testing.assert_allclose(result,model.decision_function(x),atol=1e-6,rtol=1e-6)
    state = {"bias":float(model._baseline_prediction[0,0]), "threshold":threshold, "trees":trees}
    file.write_text(json.dumps(state,allow_nan=False,separators=(",",":")))
    print("Spelling saved",file.name,file.stat().st_size,len(trees),flush=True)


def fit(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    start = monotonic()
    known = set()
    with args.cmu.open() as src:
        for line in src:
            head = line.split("#",1)[0].split()
            if head:
                known.add(head[0].split("(")[0].lower())
    train = read(args.train)
    control = read(args.control)
    allowed = {"long_read","short_read","long_real","book","conversation","everyday"}
    if any(row[0] not in allowed for row in train):
        raise ValueError("Only speech training groups may be used to fit the spelling model")
    rng = np.random.default_rng(67329)
    rng.shuffle(train)
    valid, train = train[:len(train)//6],train[len(train)//6:]
    print("Spelling samples",len(train),len(valid),len(control),flush=True)
    settings = dict(minimum=args.minimum, unigram=args.unigram)
    options = prepare({row[2] for row in train+valid+control}, args.public, known, **settings)
    print("Spelling proposals",sum(map(len,options.values())),round(monotonic()-start,1),flush=True)
    x,y = [],[]
    for _, ref, text in train:
        alts = options[text]
        effect = losses(text,ref,alts)
        for item, gain in zip(alts, effect, strict=True):
            if gain:
                x.append(item[-1])
                y.append(gain)
    print("Spelling supervision",Counter(y),round(monotonic()-start,1),flush=True)
    clf = HistGradientBoostingClassifier(learning_rate=.09,max_iter=100,max_leaf_nodes=12,
                                          l2_regularization=3,early_stopping=False,random_state=847)
    y = np.asarray(y)
    clf.fit(np.asarray(x,dtype=np.float32),y>0,sample_weight=np.abs(y))
    # Decisions with equal edit cost are uninformative about the winner.
    # Select the threshold on withheld training records before touching benchmark references.
    feats = [f for _,_,s in valid for *_,f in options[s]]
    scores = clf.predict_proba(np.asarray(feats,dtype=np.float32))[:,1]
    thresholds = (.5,.6,.7,.8,.9,1.01)
    gains = np.zeros(len(thresholds))
    index = 0
    from rapidfuzz.distance import Levenshtein
    for _,ref,text in valid:
        vals = options[text]
        part = scores[index:index+len(vals)]
        index += len(vals)
        truth = tokenize_for_mer(ref,lang="en")
        old = Levenshtein.distance(truth,tokenize_for_mer(text,lang="en"))
        for i, threshold in enumerate(thresholds):
            changed = apply(text,vals,part,threshold)
            edit = Levenshtein.distance(truth,tokenize_for_mer(changed,lang="en"))
            gains[i] += (old-edit)*100./max(1,len(truth))
    threshold = thresholds[np.argmax(gains)]
    print("Spelling threshold",threshold,(gains/len(valid)).round(4).tolist(),flush=True)
    print("Spelling columns original learned best_available_edits better worse interval",flush=True)
    if args.save:
        export_fit(clf,threshold,np.asarray(feats,dtype=np.float32),args.save)
    evaluate(control, options, clf, threshold)
    if args.golden:
        from songyan_omni.golden import load_clips
        with (args.predictions/"predictions.jsonl").open() as src:
            frozen = {x["id"]:x["hyp"] for x in map(json.loads,src) if x["split"]=="contextasr_en"}
        cases = [(c.split,c.text,frozen[c.uid]) for c in load_clips(args.golden) if c.split=="contextasr_en"]
        # Independent table scan for the final comparison, never during training.
        dynamic = prepare(set(frozen.values()),args.public,known,**settings)
        evaluate(cases,dynamic,clf,threshold)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("public","cmu","train","control"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--minimum", type=int,default=1)
    p.add_argument("--unigram",action="store_true")
    p.add_argument("--save",type=Path)
    p.add_argument("--golden", type=Path)
    p.add_argument("--predictions", type=Path)
    args = p.parse_args()
    if bool(args.golden) != bool(args.predictions):
        p.error("Specify both --golden and --predictions for final scoring")
    fit(args)

