import itertools
import numpy as np
import torch

from pack_key_sequences import aligned
from songyan_omni.key_context import CharacterContext, context_loss
from songyan_omni.key_decoder import KeystrokeDecoder, tap_loss
from songyan_omni.keystrokes import KeyEncoder, PhraseScorer, encode_keys, sequence_scores
from songyan_omni.tokenizer import IME_PY_ID, IME_HZ_ID
from train_keystrokes import Channel
from train_key_context import sentences
from train_phrase_scorer import Substitutions, objective


def test_context_examples_keep_punctuation_and_document_boundaries():
    # The leading token of each document is outside supervised text.
    tokens = np.array([9,1,2,3,0,4,5,6, 9,7,8,1,2,3,4,5])
    table = np.array([[0,8,1,0],[8,8,1,0]])
    glyphs, sizes = sentences(tokens, table, np.arange(10), width=4)
    assert sizes.tolist() == [3, 3, 3, 4]
    assert glyphs.tolist() == [1,2,3,4,5,6,7,8,1,2,3,4,5]


def test_character_context_cannot_read_the_character_it_predicts():
    model = CharacterContext(12, width=8, depth=2).eval()
    words = torch.tensor([[1, 2, 3, 4], [1, 5, 3, 4], [1, 2, 3, 0]])
    predictions = model(words)
    torch.testing.assert_close(predictions[0, 1], predictions[1, 1])
    for normalize in (True, False):
        scores = model.score(words, normalize=normalize)
        torch.testing.assert_close(scores[2:], model.score(words[2:, :3], normalize=normalize))
    loss, _ = context_loss(model, words, 0.02)
    loss.backward()
    assert torch.isfinite(loss)


def test_keyboard_decoder_accepts_suffix_keys_but_not_future_text():
    model = KeystrokeDecoder(8, width=16, heads=2, hidden=24, depth=2, distances=(1,)).eval()
    keys = torch.tensor([encode_keys("nine", "548464")])
    prefix = torch.tensor([[0, 3]])
    before, _ = model(keys, prefix)
    after, _ = model(torch.nn.functional.pad(keys, (0, 4)), torch.tensor([[0, 3, 4]]))
    torch.testing.assert_close(before, after[:, :2], atol=1e-5, rtol=1e-5)
    changed, _ = model(torch.tensor([encode_keys("nine", "546842")]), prefix)
    assert not torch.allclose(before[:, 0], changed[:, 0])


def test_typing_loss_uses_the_end_of_a_syllable_and_ignores_padding():
    model = KeystrokeDecoder(8, width=16, heads=2, hidden=24, depth=1, distances=(1,))
    keys = torch.tensor([encode_keys("nine", "5454"), encode_keys("flypy", "nchk")])
    aligned = torch.tensor([[0, 3, 0, 3], [0, 1, 0, 4]])
    text = torch.tensor([[3, 3], [1, 4]])
    loss, _, where = tap_loss(model, keys, aligned, text, .15)
    _, cursor = model(keys, torch.nn.functional.pad(text, (1, 0)), align=True)
    target = torch.tensor([1, 3, 1, 3])
    torch.testing.assert_close(where, torch.nn.functional.cross_entropy(cursor[:, :2].reshape(4, 4), target))
    longer, _, _ = tap_loss(model, *(torch.nn.functional.pad(t, (0, 2)) for t in (keys, aligned, text)), .15)
    torch.testing.assert_close(loss, longer)
    loss.backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())


def test_finished_keyboard_beams_score_the_same_as_dictionary_candidates():
    from eval_key_decoder import predict

    model = KeystrokeDecoder(5, width=16, heads=2, hidden=24, depth=2, distances=(1,)).eval()
    rows = [dict(id=0, layout="nine", keys="548464"), dict(id=1, layout="flypy", keys="hdiu")]
    with torch.no_grad():
        for row, result in zip(rows, predict(model,"你我机厅好",rows,3,limit=4),strict=True):
            row["candidates"] = [text for text,_ in result["top"]]
        for result in predict(model,"你我机厅好",rows,3,limit=4):
            for text, score in result["top"]:
                assert text and abs(result["scores"][text]-score) < 1e-4


def test_pairing_excludes_previous_context_and_missing_readings():
    valid = [1,16,80,81,IME_PY_ID,90,91,IME_HZ_ID,82,83,2]
    invalid = [1,16,IME_PY_ID,90,IME_HZ_ID,82,83,2]
    data = np.asarray(valid+invalid)
    table = np.array([[0,len(valid),8,1],[len(valid),len(invalid),5,1]])
    sounds = np.zeros(100,np.uint16)
    sounds[90:92] = [1,2]
    glyphs = np.zeros(100,np.uint16)
    glyphs[80:84] = [10,11,12,13]
    pairs,lengths = aligned(table,data,sounds,glyphs)
    assert lengths.tolist() == [2]
    assert pairs.tolist() == [[1,12],[2,13]]


def test_nine_key_taps_have_the_same_ambiguity_as_the_keyboard():
    generator = torch.Generator().manual_seed(15)
    channel = Channel(["ji","ting"],"cpu")
    x,y = channel.draw(2,torch.tensor([[1,2]]),torch.tensor([[10,11]]),generator,tool=0)
    assert x[0,x[0]!=0].tolist() == encode_keys("nine","548464")
    assert y[0,:6].tolist() == [0,10,0,0,0,11]


def test_corrupted_keys_preserve_the_original_characters_and_order():
    channel = Channel(["ji","ting","an","a","zhen","zen","shang","san"],"cpu")
    rng = torch.Generator().manual_seed(93)
    phones = torch.tensor([[1,2,0,0],[2,3,1,4],[4,4,4,0],[7,5,6,8]]).repeat(64,1)
    chars = 10*phones
    for mode,edit in itertools.product(range(3),range(7)):
        x,y = channel.draw(mode,phones,chars,rng,tool=edit)
        assert torch.equal(y[y!=0],chars[chars!=0])
        assert (y[x==0]==0).all()
        assert not (x.eq(0).cummax(1).values & x.ne(0)).any()


def test_alignment_preserves_consecutive_repetitions_and_cancels_other_glyphs():
    scores = torch.tensor([[.2,3.,.1,7.],[.6,1.,.3,.5],[2.,.2,.6,4.]])
    ids = torch.tensor([[1,1],[2,0]])
    lengths = torch.tensor([2,1])
    all_paths = list(itertools.product(range(4),repeat=3))
    def prob(path):
        return sum(scores[t,i] for t,i in enumerate(path))
    def reference(word):
        matching = [prob(p) for p in all_paths if [v for v in p if v] == word]
        return torch.stack(matching).logsumexp(0)-prob((0,0,0))
    expected = torch.stack([reference([1,1]),reference([2])])
    torch.testing.assert_close(sequence_scores(scores,ids,lengths),expected)
    torch.testing.assert_close(sequence_scores(scores[:,:3],ids,lengths),expected)


def test_batched_suggestions_ignore_right_padding():
    model = KeyEncoder(12,32).eval()
    x = torch.tensor([encode_keys("full_pinyin","jiting")])
    padded = torch.nn.functional.pad(x,(0,19))
    torch.testing.assert_close(model(x),model(padded)[:,:6])


def test_phrase_alternatives_keep_the_keyboard_reading_and_other_characters():
    counts = np.zeros((4, 6), dtype=int)
    counts[1, 1:3] = 1
    counts[2, 3:5] = 1
    counts[3, 5] = 1
    # Both ji and li are 54 on a nine-key layout.
    noise = Substitutions(counts, ["ji","li","ting"], "cpu")
    text = torch.tensor([[1,5,0]]).repeat(64,1)
    phones = torch.tensor([[1,3,0]]).repeat(64,1)
    for mode,expected in enumerate(({2},{2,3,4})):
        words, allowed = noise.draw(mode,phones,text,torch.Generator().manual_seed(12),6)
        assert torch.equal(words[:,0],text)
        assert torch.equal(words[:,:,1:],text[:,None,1:].expand(-1,7,-1))
        assert set(words[:,1:,0][allowed].tolist()) == expected


def test_phrase_scores_are_independent_of_the_batch_and_duplicate_options():
    model = PhraseScorer(5,32)
    choices = torch.tensor([[[1,2],[3,2]],[[4,1],[2,1]]])
    padded = torch.nn.functional.pad(choices,(0,5))
    torch.testing.assert_close(model(choices),model(padded))
    target = torch.tensor([[True],[True]])
    extra = torch.cat([choices,choices[:,:1]],dim=1)
    loss, hits, n = objective(model,(choices,target))
    other, hits2, n2 = objective(model,(extra,torch.cat([target,~target],dim=1)))
    torch.testing.assert_close(loss,other)
    assert hits == hits2 and n == n2 == 2
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())

