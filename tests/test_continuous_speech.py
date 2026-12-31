"""Uncut speech must retain every intervening word and its original time base."""
from prepare_continuous_speech import long_captions
from prepare_spoken_english import consecutive
from pack_continuous_speech import acceptable
from songyan_omni.eval_isolator import EvalIsolator


def line(start, text, duration=5500):
    return dict(start=start, duration=duration, text=text)


def test_single_video_cannot_bridge_a_missing_caption_or_skip_an_excluded_sentence():
    chunks = [
        "The first part of the recording is a repeated announcement.",
        "Flowers have started opening around the small town in northern England.",
        "Visitors arrive by train and walk to the market square.",
        "Others take bicycles to visit nearby villages and cross the river.",
        "That makes the city a popular day trip for students.",
    ]
    held = EvalIsolator()
    held.add_sample(chunks[0])
    rows = [line(i*5500, text) for i, text in enumerate(chunks)]
    assert list(consecutive(rows, held)) == [(5500, 27500, " ".join(chunks[1:]))]
    assert not list(consecutive(rows[1:3]+rows[4:], held))
    rows[2]["text"] = "[music]"
    assert not list(consecutive(rows, EvalIsolator()))


def test_chinese_passage_preserves_pauses_and_requires_an_unbroken_caption_sequence():
    parts = ["清晨的太阳照在河边的小路上，许多人出来散步。",
             "住在附近的居民刚刚起床，路边的小店也开门了。",
             "一辆自行车沿着弯弯曲曲的街道走远了。",
             "远处传来轮船的汽笛声，孩子们站在桥上挥手。"]
    rows = [line(i*6600, text, duration=6400) for i, text in enumerate(parts)]
    assert list(long_captions(rows)) == [(0, 26200, "".join(parts), "cmn")]
    rows[2]["start"] += 1000
    assert not list(long_captions(rows))


def test_speech_review_does_not_accept_a_missing_english_word_in_long_chinese_speech():
    text = "每天早晨我习惯先打开电脑，看看工作群里有没有新的邮件，然后再点开 Zoom 参加会议。"
    assert acceptable("zh", "csw", text, text) == "retain"
    assert acceptable("zh", "csw", text, text.replace("Zoom", "")) == "missing_switch"



def test_caption_review_excludes_english_that_diverges_from_the_waveform():
    from pack_spoken_english import agrees

    truth = "When the birds return to the same cliff in late spring they do not stay for very long."
    assert agrees(truth, truth.upper())
    assert not agrees(truth, truth.partition("spring")[0])


def test_real_long_batch_excludes_splices_and_does_not_count_both_reviews(tmp_path):
    import gzip
    import json
    from types import SimpleNamespace

    from songyan_omni.speech_curriculum import SustainedSpeech, continuous_training

    real = tmp_path/"speech"
    shards = real/"real_shards"
    shards.mkdir(parents=True)
    (shards/"audio.tar").touch()
    rows = [dict(id=k, source="espnet/yodas3.1", group=k, lang="en" if k=="en" else "cmn",
                 is_csw=k=="csw", is_regional=False, is_synth=False, label_source="published transcript",
                 duration=24., tar="audio.tar", member=k+".opus", text="上午我们在 Zoom 里开会") for k in ("cmn", "en", "csw")]
    (real/"train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert len(list(continuous_training([real, real]))) == 3
    approved = tmp_path/"agreed.jsonl.gz"
    with gzip.open(approved, "wt") as f:
        print(json.dumps([rows[-1]["source"], "csw", rows[-1]["text"], "上午嗯我们在 Zoom 里开会", []]), file=f)
    revised = dict(continuous_training([real, real], approved))
    assert revised["csw"]["text"] == "上午嗯我们在 Zoom 里开会"
    assert revised["cmn"]["text"] == rows[0]["text"]
    assert dict(continuous_training([real]))["csw"]["text"] == rows[-1]["text"]
    index = tmp_path/"chains.jsonl.gz"
    with gzip.open(index, "wt") as f:
        print(json.dumps(["real_cmn", [["bad.tar", "a"], ["bad.tar", "b"]]]), file=f)
        print(json.dumps(["narrated_en", [["merged.tar", "one"], ["merged.tar", "two"]]]), file=f)
    stream = SustainedSpeech(SimpleNamespace(seed=27, sustained_rate=.5, narration_share=.5, sustained_batch=8,
                                             sustained=index, speech=real, narration=real, continuous=[real]))
    batch = stream.draw()
    assert all(len(group) == 1 for group in batch)
    assert sorted(group[0]["id"] for group in batch) == 4*["cmn"]+["csw"]+3*["en"]
    mixed = next(r for r, in batch if r["is_csw"])
    assert mixed["mix"] == (9, 1, False)



def test_spoken_english_short_examples_never_overlap_a_selected_long_passage():
    from prepare_spoken_english import durations

    lines = [line(i*5500, text) for i, text in enumerate([
        "The morning sun fell over a small village in the foothills.",
        "The first visitors were arriving from a nearby town.",
        "Families and schoolchildren were eager to watch the spectacle.",
        "By evening the square was almost empty again.",
        "Some local residents remained to help with the work.",
        "Several of them would return the next morning.",
    ])]
    assert [(a,b) for a,b,_ in durations(lines, EvalIsolator(), True)] == [(0, 22000), (22000, 33000)]



def test_decoding_only_selected_english_windows_preserves_the_source_timebase(tmp_path):
    import io
    from shutil import which
    import subprocess
    import tarfile

    import numpy as np
    import pytest

    from pack_spoken_english import read_windows

    if not which("ffmpeg"):
        pytest.skip("requires ffmpeg with libopus")

    raw = (np.random.default_rng(47).normal(0, 400, 32*16000)).astype("<i2")
    payload = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
                              "-c:a", "libopus", "-f", "webm", "pipe:1"], input=raw.tobytes(), capture_output=True,
                             check=True).stdout
    source = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f",
                             "f32le", "pipe:1"], input=payload, capture_output=True, check=True).stdout
    waveform = np.frombuffer(source, dtype="<f4")
    path = tmp_path/"asset.tar"
    with tarfile.open(path, "w") as archive:
        entry = tarfile.TarInfo("spoken.webm")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    windows = [(8900, 31200, "long", "en"), (400, 8100, "short", "en"), (32500, 40200, "missing", "en")]
    with tarfile.open(path) as archive:
        clips, stats = read_windows(archive.fileobj.fileno(), archive.getmember("spoken.webm"), windows, tmp_path)
    assert [r[2] for r in clips] == ["long", "short"]
    assert stats["timestamp"] == 1
    for a, b, _, clip in clips:
        np.testing.assert_allclose(clip, waveform[a*16:b*16], atol=1e-6)



def test_varied_english_keeps_new_short_and_long_audio_in_separate_draws(tmp_path):
    import io
    import json
    import tarfile
    from types import SimpleNamespace

    from index_spoken_windows import build
    from songyan_omni.speech_curriculum import SpokenCurriculum, continuous_training

    base = tmp_path/"dialogue"
    base.mkdir()
    (base/"train.jsonl").write_text("")
    source = tmp_path/"english"
    (source/"real_shards").mkdir(parents=True)
    for i in range(2):
        archive = f"varied_{i:03d}.tar"
        with tarfile.open(source/"real_shards"/archive, "w") as f:
            records = [dict(tar=archive, id=f"{i}_{s}", source="espnet/yodas3.1:en", duration=s,
                            label_source="published transcript", lang="en", group="en",
                            is_csw=False, is_synth=False, is_regional=False) for s in (11., 24.)]
            payload = "".join(json.dumps(x)+"\n" for x in records).encode()
            member = tarfile.TarInfo("rows.jsonl")
            member.size = len(payload)
            f.addfile(member, io.BytesIO(payload))
    dest = tmp_path/"mixed"
    build(base, source, 1, dest)
    long_rows = list(continuous_training([dest/"long"]))
    assert [r["id"] for _, r in long_rows] == ["0_24.0"]
    stream = SpokenCurriculum(SimpleNamespace(dialogue=dest/"short", dialogue_after=0, seed=14,
                                              dialogue_en=1., dialogue_mix=0., book_share=None))
    batch = [[dict(lang="en", is_csw=False, is_regional=False)]]
    stream.advance(None)
    stream.include(batch)
    assert batch[0][0]["id"] == "0_11.0"



def test_meeting_comparisons_keep_both_sides_of_a_real_pause_and_drop_overlap():
    from validate_meeting_duration import windows

    rate = 16000
    rows = [(i*rate, j*rate, k, text) for i, j, k, text in [
        (0, 11, 0, "上午先去开会"), (12, 23, 0, "下午接着讨论"),
        (25, 37, 0, "有人进来"), (36, 49, 1, "有人出去"),
        (50, 61, 1, "再等一会儿"), (61, 62, 1, "<noise>"), (63, 75, 0, "请仔细听"),
    ]]
    assert list(windows(rows, 80*rate)) == [
        (0, 23*rate+2400, 11*rate+8000, "上午先去开会 下午接着讨论", 1)
    ]


def test_original_video_id_can_contain_a_dash_and_missing_number_breaks_a_run():
    from prepare_continuous_speech import original_captions
    example = dict(audio_id="video-test1", text={
        "video-test1-00004-00001100-00001600": "明天",
        "video-test1-00001-00000100-00000600": "今天",
        "video-test1-00002-00000600-00001100": "或者",
    })
    rows = list(original_captions(example))
    assert [(r["start"], r["duration"], r["text"]) for r in rows] == [
        (1000, 5000, "今天"), (6000, 5000, "或者"), (11000, 0, ""), (11000, 5000, "明天")]


def test_only_allowed_span_from_the_matching_zh000_shard_is_decoded(tmp_path):
    import gzip
    import io
    import json
    import tarfile
    from collections import Counter
    from types import SimpleNamespace
    import numpy as np
    import soundfile as sf
    from pack_continuous_speech import audio

    origin = tmp_path/"audio"
    origin.mkdir()
    with gzip.open(tmp_path/"proposals.jsonl.gz", "wt") as out:
        for end in (22000, 23000):
            print(json.dumps(["y2", 7, "video-test1", end-22000, end, "说话的声音", "cmn"]), file=out)
    with gzip.open(tmp_path/"allowed.json.gz", "wt") as out:
        json.dump([1], out)
    raw = io.BytesIO()
    sf.write(raw, np.arange(24, dtype=np.float32).repeat(16000)/32, 16000, format="WAV")
    with tarfile.open(origin/"00000007.tar.gz", "w:gz") as tar:
        member = tarfile.TarInfo("nest/video-test1.wav")
        member.size = len(raw.getbuffer())
        raw.seek(0)
        tar.addfile(member, raw)
    args = SimpleNamespace(raw=tmp_path, labels=tmp_path, screen=True, yodas2=[7])
    (source, key, text, lang, wave), = list(audio(args, Counter()))
    assert (source, key, text, lang) == ("y2", "y2_07_video-test1_1000_23000", "说话的声音", "cmn")
    assert len(wave) == 22*16000 and wave[0] == 1/32 and wave[-1] == 22/32


def test_two_acoustic_readings_must_agree_on_the_same_gap_in_the_caption():
    from review_continuous_words import reconciled
    text = "明天早上在门口集合然后我们一起去学校"
    first = "明天早上嗯在门口集合然后我们一起去学校"
    second = "明天早上嗯在门口集合然后我们一起去学校啊"
    assert reconciled(text, first, second)[0] == first
    assert reconciled(text, first, text) is None
    assert reconciled(text, first, first.replace("上嗯在", "上在嗯")) is None
    for fragment in ("不", "三", "东", "no"):
        changed = first.replace("嗯", fragment)
        assert reconciled(text, changed, changed) is None
    assert reconciled(text, "嗯"+text, "嗯"+text) is None
    assert reconciled(text, first, second.replace("门口", "校门")) is None



def test_caption_negative_removes_only_one_confirmed_subtitle_gap():
    from random import Random
    from songyan_omni.data_utils import tokenize_for_mer
    from train_shared_speech import caption_rival

    text = "大家嗯嗯现在开会啊然后继续"
    rows = [{"caption_additions": [[2, ["嗯", "嗯"], "repeat"], [6, ["啊"], "spoken"]]}]
    rng = Random(51)
    seen = {}
    for _ in range(10):
        alternative, name = caption_rival(text, rows, rng)
        seen[name] = "".join(tokenize_for_mer(alternative))
    assert seen == {"repeat": "大家现在开会啊然后继续", "spoken": "大家嗯嗯现在开会然后继续"}
    assert caption_rival(text, [{}], rng) == (text, "none")
    assert caption_rival(text, rows+rows, rng) == (text, "none")


def test_mixed_caption_follows_the_full_recording_and_never_a_crop(tmp_path):
    import gzip
    import json
    from types import SimpleNamespace
    from songyan_omni.speech_curriculum import SpokenCurriculum

    (tmp_path/"train.jsonl").write_text("")
    approved = tmp_path/"mixed.jsonl.gz"
    original = "今天开完 Zoom 再出发"
    proposed = "今天嗯开完 Zoom 再出发"
    with gzip.open(approved, "wt") as f:
        print(json.dumps(["zh", "audio", original, proposed, [[2, ["嗯"], "hesitation"]]]), file=f)
    stream = SpokenCurriculum(SimpleNamespace(dialogue=tmp_path, dialogue_after=0, seed=8, book_share=None,
                                              dialogue_mix=0., dialogue_en=0., reviewed_switches=approved))
    row = dict(source="zh", id="audio", text=original, is_csw=True)
    cropped = dict(row, turn=(0, 1000), text="开完 Zoom")
    groups = [[row], [cropped], [dict(row, source="other")], [], [row, row]]
    stream.advance(None)
    stream.include(groups)
    assert [r["text"] for group in groups for r in group] == [proposed, "开完 Zoom", original, original, original]
    assert groups[0][0]["mix"][:2] == (9, 1)
    assert row["text"] == original


def test_transfer_uses_the_reviewed_switch_and_preserves_the_audio_draw(tmp_path):
    import gzip
    import json
    from types import SimpleNamespace

    import numpy as np
    import soundfile as sf
    from train_bilingual_transfer import AudioBatches

    original, edited = "我们开 Zoom", "我们嗯开 Zoom"
    groups = ["switch", "cmn", "continuous", "yue", "read", "wild", "regional_cmn", "en"]
    (tmp_path/"real_shards").mkdir()
    wave = tmp_path/"real_shards"/"sample.wav"
    sf.write(wave, np.arange(16000, dtype=np.int16), 16000)
    with (tmp_path/"train.jsonl").open("w") as rows, gzip.open(tmp_path/"selected.jsonl.gz", "wt") as selected:
        for i, group in enumerate(groups):
            row = dict(source="dialogue", id=group, duration=1., tar=wave.name, offset=0, size=wave.stat().st_size,
                       lang="cmn", is_csw=group=="switch", is_regional=False, text=original if not i else "开会")
            print(json.dumps(row), file=rows)
            print(json.dumps(["speech", i, group]), file=selected)
    args = SimpleNamespace(batch=1, seed=75, selected=tmp_path, speech=tmp_path, switch_additions=None)
    baseline = AudioBatches(args)
    args.switch_additions = tmp_path/"edits.jsonl.gz"
    with gzip.open(args.switch_additions, "wt") as f:
        print(json.dumps(["dialogue", "switch", original, edited, [[2, ["嗯"], "hesitation"]]]), file=f)
    reviewed = AudioBatches(args)
    clean_waves, clean_texts, langs = baseline.read(1)
    waves, texts, new_langs = reviewed.read(1)
    assert clean_texts == [original] and texts == [edited]
    assert new_langs == langs == {"csw": 1}
    np.testing.assert_array_equal(waves[0], clean_waves[0])
    assert reviewed.read(2)[1] == baseline.read(2)[1] == ["开会"]

def test_mixed_course_audio_recovers_complete_samples_and_word_boundaries(tmp_path):
    import tarfile

    import numpy as np
    from pack_course_speech import course_text, store_clip
    from songyan_omni.unified_batches import read_record

    assert course_text("我 們 要 看 neural network 的 輸 出") == "我们要看 neural network 的输出"
    assert course_text("第 3 層 的 loss") is None
    assert course_text("我 們 要 看 θ 的 gradient") is None
    a = np.arange(16000, dtype=np.float32)/32768
    path = tmp_path/"real_shards"/"speech.tar"
    path.parent.mkdir()
    with tarfile.open(path, "w") as archive:
        rows = [dict(tar=path.name, **store_clip(archive, uid, w)) for uid, w in (("a", a), ("b", -a))]
    for row, wave in zip(rows, [a,-a]):
        np.testing.assert_array_equal(read_record(tmp_path, row), wave)


def test_reader_can_revisit_training_shards_without_exhausting_open_files(tmp_path):
    import resource
    import tarfile

    import numpy as np
    from pack_course_speech import store_clip
    from songyan_omni.unified_batches import read_record

    folder = tmp_path / "real_shards"
    folder.mkdir()
    wave = np.arange(160, dtype=np.float32) / 32768
    original = tmp_path / "sample.tar"
    with tarfile.open(original, "w") as archive:
        row = store_clip(archive, "short", wave)
    names = [f"part_{i}.tar" for i in range(529)]
    for name in names:
        (folder / name).hardlink_to(original)

    # Two passes through the restored corpus exceeded the WSL worker's limit.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 1024), hard))
        for name in names * 2:
            decoded = read_record(tmp_path, dict(row, tar=name))
            np.testing.assert_array_equal(decoded, wave)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_reading_windows_keep_whole_recordings_from_one_speaker():
    from collections import defaultdict
    from prepare_long_routes import groups_for_duration

    groups = defaultdict(list)
    for i in range(18):
        groups["aishell"].append((None, dict(id=f"read_{i:03d}", duration=4., speaker=i%2)))
    windows = [ids for _,_,ids in groups_for_duration(groups)]
    assert windows == [list(range(0,16,2)),list(range(1,17,2))]


def test_packed_training_audio_skips_unused_source_members_and_restores_offsets(tmp_path):
    import gzip
    import io
    import json
    import tarfile

    import numpy as np
    import soundfile as sf

    from pack_training_backup import pack, restore_corpus
    from songyan_omni.unified_batches import read_record

    root = tmp_path/"input"
    (root/"real_shards").mkdir(parents=True)
    archive = root/"real_shards"/"speaker.tar"
    labels = []
    with tarfile.open(archive,"w") as writer:
        for freq in (200,300):
            wave = (.3*np.sin(2*np.pi*freq*np.arange(16000)/16000)).astype(np.float32)
            data = io.BytesIO()
            sf.write(data,wave,16000,format="FLAC")
            header = tarfile.TarInfo(str(freq)+".flac")
            header.size = data.getbuffer().nbytes
            offset = writer.offset+512
            data.seek(0)
            writer.addfile(header,data)
            labels.append(dict(source="public_reading",id=str(freq),tar=archive.name,member=header.name,offset=offset,
                               size=header.size,duration=1.,text=str(freq),lang="cmn",
                               is_regional=False,is_csw=False))
    (root/"train.jsonl").write_text("".join(json.dumps(row)+"\n" for row in labels))
    out = tmp_path/"restored"
    pack(root,out,selection={1})
    with gzip.open(out/"train.jsonl.gz") as records:
        restored, = map(json.loads,records)
    with tarfile.open(out/"real_shards"/restored["tar"]) as payload:
        assert payload.getnames() == [restored["member"]]
    assert restored["text"] == labels[1]["text"]
    resumed = tmp_path/"resumed"
    restore_corpus(out, resumed)
    record = json.loads((resumed/"train.jsonl").read_text())
    np.testing.assert_array_equal(read_record(resumed,record),read_record(root,labels[1]))

    from train_mandarin_reader import packed_recordings, read
    shards = {out.name: [restored["tar"]]}
    assert not packed_recordings(tmp_path, shards, {("other_source", "300")})
    selected = packed_recordings(tmp_path, shards, {("public_reading", "300")})
    waves, texts = read(selected)
    assert texts == ("300",)
    np.testing.assert_array_equal(waves[0], read_record(root, labels[1]))


def test_shared_batches_filter_the_packed_supplements_before_using_caption_edits(tmp_path):
    import gzip
    import io
    import json
    import tarfile
    import numpy as np
    import soundfile as sf
    from train_bilingual_transfer import packed_speech_pools

    folder = tmp_path/"courseSpeech"
    (folder/"real_shards").mkdir(parents=True)
    name = "train_0000.tar"
    entries = []
    with tarfile.open(folder/"real_shards"/name, "w") as archive:
        for uid in ("lesson", "held"):
            data = io.BytesIO()
            sf.write(data, np.zeros(16000), 16000, format="FLAC")
            data.seek(0)
            member = tarfile.TarInfo(uid+".flac")
            member.size = data.getbuffer().nbytes
            entries.append(dict(source="public_course", id=uid, tar=name, member=member.name, duration=1.,
                                size=member.size, offset=archive.offset+512, text="再按 key", is_csw=True))
            archive.addfile(member, data)
    with gzip.open(folder/"train.jsonl.gz", "wt") as f:
        for row in entries:
            print(json.dumps(row), file=f)
    accepted = ("public_course", "lesson")
    pools = packed_speech_pools(tmp_path, {"courseSpeech": [name]}, {accepted},
                                {accepted: ("再按 key", "再按 Enter key", [])})
    assert [row["text"] for _, row in pools["course"]] == ["再按 Enter key"]


def test_english_turns_use_spoken_words_and_keep_unsupported_acronyms_out():
    from prepare_dialogue_routes import longest_run, stratum

    assert longest_run("这个 A P I 已经换了。") == 1
    assert longest_run("先看 API，再看 how it works 这一段。") == 3
    row = dict(text="我也看过 how it works 这一段", is_csw=True, lang="cmn", duration=3.5)
    assert stratum("turns", row, [10,3,0,1,3,3,2,0,.5,.91]) == "phrase"
    assert stratum("turns", row, [10,8,2,1,3,3,2,0,2.2,.43]) is None
    short = dict(row, text="这个 A P I 已经换了。")
    assert stratum("switch", short, [7,0,0,0,1,0,2,2,.1,1.]) == "word"

