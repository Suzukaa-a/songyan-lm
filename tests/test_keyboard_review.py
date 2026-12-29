"""Speech masks must leave the detachable keyboard's causal predictions intact."""
import torch
from torch.nn import functional as F

from songyan_omni.keyboard_review import KeyboardReview, Pronunciations
from songyan_omni.unified_moe import SongyanUnifiedMoE, UnifiedMoEConfig


def test_spoken_character_uses_sounds_and_future_context_without_changing_typing():
    torch.manual_seed(503)
    cfg = UnifiedMoEConfig(d_model=32,n_layers=2,n_heads=2,n_kv_heads=1,shared_ffn_dim=32,
                           expert_ffn_dim=32,n_routed_experts=3,top_k=2)
    net = SongyanUnifiedMoE(cfg,with_audio=False).eval().requires_grad_(False)
    table = Pronunciations.build([(310,22091),(331,22091),(507,22092),(515,22092)])
    review = KeyboardReview(net,rank=4)
    ids = torch.tensor([[411,310,512],[411,331,512],[411,310,520]])
    slots = torch.tensor([1,4,7])
    typing = net(ids)["logits"]
    torch.testing.assert_close(typing[0,:2],typing[2,:2])
    result = review(net,table,ids,slots)
    torch.testing.assert_close(result[0],result[1])
    assert not torch.allclose(result[0],result[2])
    padded = review(net,table,F.pad(ids,(0,3)),torch.tensor([1,7,13]))
    torch.testing.assert_close(result,padded,rtol=1.e-5,atol=1.e-6)
    opt = torch.optim.AdamW(review.parameters(),lr=.001)
    F.cross_entropy(result,torch.tensor([0,0,1])).backward()
    opt.step()
    assert not torch.allclose(result,review(net,table,ids,slots))
    torch.testing.assert_close(typing,net(ids)["logits"],rtol=0.,atol=0.)


def test_spoken_training_pack_keeps_character_boundaries():
    from prepare_keyboard_readings import segments

    text = "河堤旁边有一家咖啡店，人在那里等候。"
    assert list(segments(text,8)) == ["河堤旁边有一家咖","人在那里等候"]


def test_padding_does_not_increase_the_fraction_of_masked_syllables():
    from songyan_omni.keyboard_review import masked_batch

    phones = Pronunciations.build([(310,22091),(331,22091)])
    words = torch.zeros((3,64),dtype=torch.long)
    words[0,:11] = 310
    words[1,:60] = 331
    words[2,:8] = 519
    corrupted,slots,labels = masked_batch(words,phones,.15,0.)
    assert (slots//64).bincount(minlength=3).tolist() == [2,9,0]
    assert labels.tolist() == [0]*2+[1]*9
    torch.testing.assert_close(corrupted,words)


def test_real_utterance_cannot_insert_an_answer_that_is_not_in_the_sound_choices():
    from types import SimpleNamespace

    from prepare_review_choices import choices
    from train_review_choices import assemble, choice_loss

    tok = SimpleNamespace(unicode_char_to_id={"我":301,"在":302,"河":303,"边":304,
                                             "和":305,"合":306,"等":307,"你":308})
    phones = Pronunciations.build([(303,22091),(305,22091),(306,22091)])
    draft = "我在和边等你"
    peaks = [{},{},{"河":.4,"等":.1},{},{},{}]
    rows = list(choices(draft,peaks,"我在河边等你",tok,phones))
    words,at,candidates,gaps,answers = assemble(rows,"cpu")
    assert words.flatten()[at].tolist() == [305]
    assert answers.tolist() == [1]
    logits = torch.tensor([[3.,0.,8.]],requires_grad=True)
    loss,stats = choice_loss(logits,candidates,gaps,answers,1.)
    loss.backward()
    assert logits.grad[0,0]<0 and logits.grad[0,2]==0
    assert stats[3]==1
    assert not list(choices(draft,peaks,"我在合边等你",tok,phones))


def test_neighboring_ambiguous_characters_keep_each_others_spelling_in_view():
    from train_keyboard_review import separate_neighbors

    groups = separate_neighbors([(2,),(3,),(4,),(5,),(7,)],3)
    assert sorted(x for g in groups for x in g)==[(2,),(3,),(4,),(5,),(7,)]
    assert all(b[0]-a[0]>=3 for g in groups for a,b in zip(g,g[1:]))



def test_audio_choices_can_change_syllables_using_only_a_recorded_option():
    from types import SimpleNamespace
    from prepare_review_choices import sound_choices
    from songyan_omni.keyboard_review import AcousticReview
    from train_sound_choices import Observations,objective

    torch.manual_seed(206)
    cfg = UnifiedMoEConfig(d_model=32,n_layers=2,n_heads=2,n_kv_heads=1,shared_ffn_dim=32,
                           expert_ffn_dim=32,n_routed_experts=3,top_k=2)
    net = SongyanUnifiedMoE(cfg,with_audio=False).eval().requires_grad_(False)
    table = Pronunciations.build([(310,22091),(331,22091),(507,22092),(515,22092)])
    tok = SimpleNamespace(unicode_char_to_id={"去":400,"河":310,"和":331,"湖":507,"胡":515,"边":402})
    evidence = [{},{"河":.4,"和":1.2},{}]
    rows = list(sound_choices("去湖边",evidence,"去河边",tok,table))
    assert not list(sound_choices("去湖边",evidence,"去胡边",tok,table))
    bank = Observations([(w,v,"sample") for w,v in rows],"cpu")
    clean = torch.tensor([[400,310,402]])
    old = net(clean)["logits"].detach()
    sample = bank.replay(clean,1)
    words,slots,ids,gaps,labels = sample
    assert words.tolist()==[[400,507,402]]
    assert ids.gather(1,labels[:,None]).tolist()==[[310]]
    assert ids[0,:3].tolist()==[507,310,331]
    review = AcousticReview(net,4)
    result = review(net,table,words,slots,ids,gaps)
    assert result.argmax().item()<3
    alt = gaps.clone()
    alt[0,1]+=8.
    assert not torch.allclose(result,review(net,table,words,slots,ids,alt))
    opt = torch.optim.AdamW(review.parameters(),lr=.003)
    loss,_ = objective(result,labels)
    loss.backward()
    opt.step()
    assert torch.isfinite(review(net,table,words,slots,ids,gaps)).all()
    torch.testing.assert_close(net(clean)["logits"],old,rtol=0.,atol=0.)


def test_acoustic_edit_bound_includes_gaps_after_realigning():
    from audit_review_capacity import minimum_edits
    assert minimum_edits(["河","边","小","路"],[{"去"},{"湖","河"},{"边"},{"路"}])==2
    assert minimum_edits(["河","边"],[{"湖","河"},{"边"}])==0
    assert minimum_edits(["合","边"],[{"湖","河"},{"边"}])==1


def test_audio_chooser_learns_a_correction_without_access_to_the_current_spelling():
    from songyan_omni.audio_preferences import AudioPreference, loss_and_counts

    torch.manual_seed(13)
    cfg = UnifiedMoEConfig(d_model=32,n_layers=2,n_heads=2,n_kv_heads=1,shared_ffn_dim=32,
                           expert_ffn_dim=32,n_routed_experts=3,top_k=2)
    net = SongyanUnifiedMoE(cfg,with_audio=False).eval().requires_grad_(False)
    model = AudioPreference(net,rank=4,bottleneck=8)
    ids = torch.tensor([[414,331,522],[414,310,512]])
    features = torch.randint(-56,57,(1,1024)).expand(2,-1)
    choices = torch.tensor([[331,310,0],[331,310,0]])
    costs = torch.tensor([[0.,1.,0.],[0.,1.,0.]])
    typing = net(ids)["logits"]

    def score(audio):
        return model(net,ids,torch.tensor([1,4]),audio,choices,costs)

    assert score(features).argmax(1).tolist()==[0,0]
    teacher = torch.tensor([[-3.,0.,-64.],[-64.,-64.,-64.]])
    labels = torch.tensor([1,1])
    opt = torch.optim.AdamW(model.parameters(),lr=.03)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        objective,_ = loss_and_counts(score(features),teacher,labels,1.8,.7)
        objective.backward()
        opt.step()
    scores = score(features)
    torch.testing.assert_close(scores[0],scores[1])
    assert scores.argmax(1).tolist()==[1,1]
    assert not torch.allclose(scores,score(-features))
    torch.testing.assert_close(net(ids)["logits"],typing,rtol=0,atol=0)


def test_missing_teacher_scores_use_original_transcription():
    from songyan_omni.audio_preferences import loss_and_counts

    scores = torch.tensor([[0.,-1.,-4.],[0.,-3.,-1.]],requires_grad=True)
    labels = torch.tensor([1,-100])
    loss,_ = loss_and_counts(scores,torch.full_like(scores,-64.),labels,1.8,.7)
    torch.testing.assert_close(loss,F.cross_entropy(scores,labels))
    loss.backward()
    assert torch.count_nonzero(scores.grad[1])==0


def test_speech_epoch_uses_every_recording_once_even_for_rare_dialects():
    import numpy as np
    from train_audio_preferences import natural_batches

    lengths = np.array([2, 9, 3, 19, 3, 11, 4, 2, 1, 2, 3, 6, 26])
    groups = natural_batches(lengths, 5, 24, 55)
    assert sorted(np.concatenate(groups)) == list(range(len(lengths)))
    assert all(len(g) <= 5 and (len(g)==1 or len(g)*max(lengths[g])<=24) for g in groups)

def test_correction_windows_end_at_each_recording_and_keep_choice_positions():
    from songyan_omni.contextual_preference import prepare_context, transfer_rows
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer, VOCAB_SIZE

    pieces = [b""] * VOCAB_SIZE
    pieces[288:292] = [c.encode() for c in "河合村旁"]
    pieces[14088] = b" Apple"
    tok = SongyanUnifiedTokenizer(pieces)
    alphabet = ["[PAD]", "[MASK]", "[CLS]", "[SEP]", "[UNK]", "旁", "合", "河", "apple"]
    rows, mask = transfer_rows(tok, alphabet)
    ids = torch.tensor([[288,291,0,0],[290,289,14088,291]])
    padded, positions = prepare_context(ids, torch.tensor([0,5,7]))
    assert [alphabet[i] for i in rows[padded[0]]] == ["[CLS]", "河", "旁", "[SEP]", "[PAD]", "[PAD]"]
    assert [alphabet[i] for i in rows[padded[1]]] == ["[CLS]", "[UNK]", "合", "apple", "旁", "[SEP]"]
    assert padded.flatten()[positions].tolist()==[288,289,291]
    assert alphabet[mask]=="[MASK]"



def test_digit_and_fuzzy_contrasts_keep_their_own_competitors():
    from train_key_contrast import alternatives, objective
    from songyan_omni.tokenizer import PAD_ID, UNK_ID

    # 机 and 离 share the keys 54. 机 and 级 are homophones on either layout.
    sounds = [(301, "ji"), (302, "ji"), (303, "li"), (304, "zhang"), (305, "zan")]
    tokens = torch.tensor([[301, 304, UNK_ID, PAD_ID]])
    logits = torch.zeros(1, 4, 308, requires_grad=True)
    for mode, competitors in [("pinyin", {302}), ("digits", {302, 303}), ("fuzzy", {302})]:
        table = alternatives(sounds, mode)
        full, narrow = objective(logits, tokens, table)
        full_grad = torch.autograd.grad(full, logits)[0]
        grad = torch.autograd.grad(narrow, logits)[0]
        assert grad[0, 0, 301] < 0
        assert set(torch.where(grad[0, 0] > 0)[0].tolist()) == competitors
        assert (grad[0, 1, 305] > 0).item() == (mode == "fuzzy")
        assert full_grad[0, 1, 304] < 0
        assert not grad[0, 2:].any() and not full_grad[0, 2:].any()


def test_speech_replay_keeps_latin_targets_without_han_alternatives():
    from train_key_contrast import alternatives, objective

    table = alternatives([(318, "shi"), (319, "shi")], "pinyin")
    scores = torch.zeros(1, 2, 320, requires_grad=True)
    ce, aux = objective(scores, torch.tensor([[80, 81]]), table)
    assert aux.item() == 0.
    (ce + aux).backward()
    assert scores.grad[0, 0, 80] < 0 and scores.grad[0, 1, 81] < 0


def test_restored_key_windows_and_human_speech_share_the_keyboard_alphabet(tmp_path):
    import gzip
    import io
    import json
    import tarfile

    import numpy as np

    from pack_training_backup import restore_keys
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer, VOCAB_SIZE
    from train_key_contrast import TextWindows, speech_replay

    for source in ("article", "keyboard"):
        part = source+"_00"
        header = dict(width=6, parts={part: {"segments": 1}})
        sample = np.array([288, 289, 288, 0, 0, 0], dtype="<u2")
        with tarfile.open(tmp_path/(source+".tar.gz"), "w:gz") as archive:
            for name, data in [(source+".json", json.dumps(header).encode()), (part+".u16", sample.tobytes())]:
                entry = tarfile.TarInfo("reviewText/"+name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    with gzip.open(tmp_path/"screened_training_labels.jsonl.gz", "wt") as out:
        print(json.dumps(["cmn", "早点", []]), file=out)
    work = tmp_path/"run"
    restore_keys(tmp_path, work)
    windows = TextWindows(work/"reviewText", [288, 289], "cpu")
    assert windows.corpora["keyboard"].tolist() == [[3, 1, 2, 1, 0, 0, 0]]
    assert torch.equal(windows.corpora["article"], windows.corpora["keyboard"])
    pieces = [b""] * VOCAB_SIZE
    pieces[288:290] = [c.encode() for c in "早点"]
    tok = SongyanUnifiedTokenizer(pieces)
    speech = speech_replay(work/"keyboardChoices9", tok, 6, "cpu")
    assert speech[0, :2].tolist() == [288, 289]
