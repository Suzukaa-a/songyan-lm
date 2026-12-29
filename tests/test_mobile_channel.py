import numpy as np
import pytest

from songyan_omni.acoustic_channel import MobileChannel, partitions


def channel():
    # An ideal impulse leaves the clean waveform unchanged.
    return MobileChannel([np.ones(1, dtype=np.float32)],
                         [np.linspace(-1., 1., 2048, dtype=np.float16)],
                         [np.sin(np.arange(32000)).astype(np.float16)])


@pytest.mark.parametrize("voice", [False, True])
def test_competing_signal_level_and_replay(voice):
    wave = (.05*np.cos(np.arange(8000)*.2)).astype(np.float32)
    def simulate():
        return channel().mix(wave, np.random.default_rng(30), competing=voice, snr_db=10.)
    observed = simulate()
    assert observed.dtype == np.float32
    assert np.array_equal(observed, simulate())
    assert 10*np.log10(np.mean(wave**2)/np.mean((observed-wave)**2)) == pytest.approx(10., abs=.001)


def test_channel_split_separates_condition_types():
    regions = [partitions(split) for split in ("train", "dev", "test")]
    for slices, bank in zip(zip(*regions), (range(770), range(400), range(400, 550)), strict=True):
        groups = [range(s.start, s.stop) for s in slices]
        assert all(groups)
        assert sorted(i for g in groups for i in g) == list(bank)


def test_replay_after_resume_keeps_training_pairs_aligned():
    waves = [np.full(6400+i, .06, dtype=np.float32) for i in range(16)]
    simulator = channel()
    original = simulator.augment(waves, 17, 101)
    simulator.augment(waves, 17, 205)
    restored = channel().augment(waves, 17, 101)
    assert all(np.array_equal(a, b) for a, b in zip(original, restored, strict=True))
    assert list(map(len, waves)) == list(map(len, restored))
    changed = sum(not np.array_equal(a, b) for a, b in zip(waves, restored, strict=True))
    assert 0 < changed < len(waves)


def test_paired_speech_always_has_a_distinct_length_matched_second_view():
    from shutil import which
    from train_microphone_encoder import corrupt

    if not which("ffmpeg"):
        pytest.skip("The microphone channel uses FFmpeg with libopus")
    clean = [np.linspace(-.12, .1, 6503+i*71, dtype=np.float32) for i in range(6)]
    paired = corrupt(clean, channel(), 17, 101, include_clean=False)
    for original, changed in zip(clean, paired, strict=True):
        assert len(changed) == len(original)
        assert not np.array_equal(changed, original)


def test_training_backup_replays_without_test_sounds(tmp_path):
    import json
    import torch
    from pack_training_backup import restore_channels

    rooms = [np.array([1, .2], dtype=np.float16) for _ in range(770)]
    bank = [np.array([i+1, 1, -2], dtype=np.float16) for i in range(550)]
    torch.save(rooms, tmp_path/"rirs_16k_fp16.pt")
    torch.save(bank, tmp_path/"musan_noises_16k_fp16.pt")
    archive = tmp_path/"channel"
    MobileChannel.pack_training(tmp_path, archive)
    trained = MobileChannel.load(tmp_path, "train")
    runs = tmp_path/"experiments"
    run = runs/"contextRun"/"peerRoom"
    run.mkdir(parents=True)
    (run/"config.json").write_text(json.dumps({"acoustic_bank": "channelSaved17"}))
    work = tmp_path/"recovered"
    work.mkdir()
    restore_channels(tmp_path, runs, work)
    restored = MobileChannel.load(work/"channelSaved17", "train")
    wave = np.linspace(-.05, .05, 7600, dtype=np.float32)
    for voice in (False, True):
        def mixed(sounds):
            return sounds.mix(wave, np.random.default_rng(465), competing=voice, snr_db=10.)
        np.testing.assert_array_equal(mixed(trained), mixed(restored))
    with pytest.raises(ValueError):
        MobileChannel.load(archive, "test")


def test_room_mix_preserves_transcripts_and_boundaries(tmp_path):
    import soundfile as sf
    from train_mandarin_reader import read

    root = tmp_path/"real_shards"
    root.mkdir()
    path = root/"clips.wav"
    sf.write(path, np.cos(np.arange(16000)*.025)*.05, 16000)
    row = dict(tar=path.name, offset=0, size=path.stat().st_size, duration=1., source="recording")
    group = [(.5, [(tmp_path, dict(row, span=(i, i+8000), text=f"录音{i}"))]) for i in range(8)]
    dry, texts = read(group)
    mixed, labels = read(group, channel=channel(), seed=17, step=101)
    assert texts == labels == tuple(f"录音{i}" for i in range(8))
    assert all(len(x) == 8000 for x in mixed)
    assert 0 < sum(not np.array_equal(w, m) for w,m in zip(dry,mixed,strict=True)) < len(group)


def test_adjacent_turns_keep_both_transcripts_and_the_entire_next_recording():
    from songyan_omni.acoustic_channel import join_turns

    waves = [np.zeros(seconds*16000, dtype=np.float32) for seconds in (12, 12, 16, 21)]
    for wave in waves:
        wave[0], wave[-1] = .7, -.8
    texts = ["在几楼？", "Room 203。", "已经到了", "好"]
    joined, labels = join_turns(waves, texts, 301, 2)
    assert labels == ["在几楼？Room 203。", "已经到了", "好"]
    assert 23.88 <= len(joined[0])/16000 <= 24.4
    assert sum(np.count_nonzero(wave) for wave in joined) == 8
    assert np.array_equal(joined[0], join_turns(waves, texts, 301, 2)[0][0])


def test_distance_changes_with_each_speaker_without_dropping_quiet_words():
    from songyan_omni.acoustic_channel import join_turns
    from songyan_omni.data_utils import tokenize_for_mer

    speech = [.1*np.sin(np.arange(4*16000, dtype=np.float32)/14.)]*4
    texts = ["周五下午", "Let's meet", "at five", "可以吗"]
    waves, labels = join_turns(speech, texts, 393, 53, rooms=channel().rooms)
    assert len(waves) == 1
    assert tokenize_for_mer(labels[0]) == [word for t in texts for word in tokenize_for_mer(t)]
    # Sample well inside each turn so pauses and overlaps cannot change the level.
    rms = [np.sqrt(np.mean(waves[0][i*64000+24000:i*64000+40000]**2)) for i in range(4)]
    gaps = 20*np.log10(np.array(rms[:-1])/np.array(rms[1:]))
    assert np.all(gaps[1:]*gaps[:-1] < 0)
    assert np.all(np.abs(gaps) > 1.)
    assert np.array_equal(waves[0], join_turns(speech, texts, 393, 53, rooms=channel().rooms)[0][0])



def test_clean_acoustic_guidance_keeps_foreground_speech_in_order():
    from collections import Counter
    from train_bilingual_transfer import microphone_batch

    clips = [np.cos(np.arange(4200+i, dtype=np.float32)*.024)*.05 for i in range(12)]
    originals = [w.copy() for w in clips]

    class Turns:
        seed = 350
        peer_speech = True

        def read(self, step):
            return clips, [str(i) for i in range(12)], Counter(cmn=12)

    student, labels, _, teacher = microphone_batch(Turns(), 2, channel())
    assert labels == [str(i) for i in range(12)]
    assert all(np.array_equal(a,b) for a,b in zip(teacher, originals, strict=True))
    assert list(map(len, student)) == list(map(len, teacher))
    altered = sum(not np.array_equal(a,b) for a,b in zip(student, teacher, strict=True))
    assert 0 < altered < len(clips)


def test_other_turns_compete_without_repeating_the_foreground():
    t = np.arange(4096, dtype=np.float32)
    waves = [.04*np.sin((i+3)*2*np.pi*t/len(t)) for i in range(8)]
    simulator = MobileChannel([np.ones(1, np.float32)], [waves[0]], [waves[0]])
    # Signals in separate FFT bins let us identify the interference after mixing.
    heard = simulator.augment(waves, 11, 302, foreground=True, peers=True)
    peers = 0
    for i, (signal, original) in enumerate(zip(heard, waves, strict=True)):
        if np.array_equal(signal, original):
            continue
        delta = np.abs(np.fft.rfft(signal-original))
        if delta.argmax() != 3:
            assert delta.argmax() != i+3
            peers += 1
    assert peers


def test_mandarin_background_uses_separate_development_recordings():
    from validate_mobile_noise import competing_mandarin

    rows = [(np.full(size, n, np.float32), "", "cmn", key)
            for n, (key, size) in enumerate([("asc_zh", 15), ("asc_mixed", 20),
                                               ("read_zh", 9), ("asc_en", 8)])]
    panel = [(0, *rows[0]), (1, *rows[1])]
    speech = list(competing_mandarin(rows, panel))
    assert all(len(b) >= len(f) and np.all(b == 2)
               for (_, f, *_), b in zip(panel, speech, strict=True))



def test_background_sweep_covers_remaining_recordings_at_reported_levels(tmp_path):
    import json
    import torch
    from argparse import Namespace
    from validate_mobile_noise import prepare, range_snr

    voices = ["asc_zh", "read_zh", "variedRouteSpeech_cmn", "wildPassage_cmn", "spokenPassage_cmn",
              "asc_mixed", "variedRouteSpeech_csw", "asc_en", "variedRouteSpeech_yue"]
    stem = tmp_path/"panel"
    rows = [[128+i%5, "speech", "cmn", name] for i, name in enumerate(voices*160)]
    samples = [(.05*np.cos(np.arange(n)*.25)).astype("<f4") for n, *_ in rows]
    np.concatenate(samples).tofile(stem.with_suffix(".f32"))
    stem.with_suffix(".json").write_text(json.dumps(rows))
    for count, file in ((770, "rirs_16k_fp16.pt"), (550, "musan_noises_16k_fp16.pt")):
        torch.save([np.ones(1, dtype=np.float16)]*count, tmp_path/file)
    args = Namespace(noise="mandarin", bank=tmp_path, dev_cache=stem, golden=None, snr=10.)
    original, _ = prepare(args)
    args.noise = "mandarin-range"
    indices, cases = prepare(args)
    assert sorted(original+indices) == list(range(len(rows)))
    levels = set()
    for i, (wave, *_) in zip(indices, cases, strict=True):
        noise = wave-samples[i]
        db = 10*np.log10(np.mean(samples[i]**2)/np.mean(noise**2))
        assert db == pytest.approx(range_snr(i), abs=.001)
        levels.add(round(db))
    assert levels == {5, 10, 15, 20}


def test_development_turns_share_reference_timing_and_alternate_levels(tmp_path):
    import json
    from validate_mobile_noise import paired_turns, recordings

    stem = tmp_path/"conversation"
    wave = (.05*np.cos(np.arange(5*16000)*.02)).astype("<f4")
    np.tile(wave, 4).tofile(stem.with_suffix(".f32"))
    labels = ["你好", "能听见吗", "声音有点小", "现在呢"]
    stem.with_suffix(".json").write_text(json.dumps([
        [len(wave), text, "cmn", "asc_zh"] for text in labels]))
    level, alternating, room = paired_turns(recordings(stem), channel())
    assert level[1] == alternating[1] == room[1]
    assert sorted(level[1].split("。")) == sorted(labels)
    assert len(level[0]) == len(alternating[0]) == len(room[0]) == 4*len(wave)+3*3200
    ratios = []
    for i in range(4):
        start = i*(len(wave)+3200)
        take = slice(start, start+len(wave))
        ratios.append(np.linalg.norm(alternating[0][take])/np.linalg.norm(level[0][take]))
    np.testing.assert_allclose(sorted(ratios), [.25, .25, 1., 1.], rtol=1e-4)
    assert all(a != b for a, b in zip(ratios, ratios[1:]))



def test_interference_labels_follow_the_added_sound_not_the_utterance():
    simulator = channel()
    waves = [np.sin(np.arange(7200, dtype=np.float32)*(.01+i*.001))*.06 for i in range(40)]
    mixed, labels = simulator.interference_batch(waves, 2106, 217)
    again, repeated = simulator.interference_batch(waves, 2106, 217)
    assert repeated == labels and set(labels) == {0, 1, 2, 3}
    for wave, output, replay, label in zip(waves, mixed, again, labels, strict=True):
        np.testing.assert_array_equal(output, replay)
        if label < 2:
            np.testing.assert_allclose(output, wave, atol=1.e-6)
        else:
            snr = 10*np.log10(np.mean(wave**2)/np.mean((output-wave)**2))
            assert 5. <= snr <= 17.


def test_commute_snr_uses_only_active_intervals():
    from prepare_commute_audio import at_snr

    wave = np.zeros(4799, np.float32)
    wave[640:3200] = .1*np.sin(np.arange(2560)*.08)
    noise = np.random.default_rng(48).normal(0, .05, len(wave)).astype(np.float32)
    noise[:640] *= 1.8
    observed = at_snr(wave, noise, 5)
    active = slice(640, 3200)
    db = 20*np.log10(np.linalg.norm(wave[active])/np.linalg.norm((observed-wave)[active]))
    assert db == pytest.approx(5, abs=.001)
    assert np.max(np.abs(at_snr(wave*9, noise, 0))) <= .980001


def test_real_opus_keeps_unaligned_recordings_in_sync():
    from shutil import which
    from prepare_commute_audio import opus

    if not which("ffmpeg"):
        pytest.skip("Install FFmpeg with libopus to run the codec test")
    t = np.arange(10893)/16000
    wave = (.2*np.sin(2*np.pi*(260*t+460*t*t))*np.sin(np.pi*t/t[-1])**2).astype(np.float32)
    decoded = opus(wave, 12)
    assert len(decoded) == len(wave)
    # The voice encoder changes phase slightly but must remove its frame delay.
    x = np.pad(decoded, 160)
    lag = np.argmax([wave @ x[i:i+len(wave)] for i in range(321)])-160
    assert abs(lag) <= 8

