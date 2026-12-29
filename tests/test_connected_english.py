"""A shared phrase excludes only the windows that contain it."""
from prepare_connected_english import windows
from songyan_omni.eval_isolator import EvalIsolator


def test_keep_a_complete_passage_after_a_rejected_sentence():
    held = EvalIsolator()
    copied = "The opening sentence occurs elsewhere."
    held.add_sample(copied)
    left = "Alice saw Daniel near Leeds."
    right = "Maria visited Oxford alongside Thomas."
    assert list(windows(f"{copied} {left} {right}", held, low=9)) == [f"{left} {right}"]
    assert not list(windows(f"{left} {copied} {right}", held, low=9))


def test_recheck_the_boundary_after_joining():
    held = EvalIsolator()
    held.add_sample("r Leeds. Maria vi")
    left = "Alice saw Daniel near Leeds."
    right = "Maria visited Oxford alongside Thomas."
    assert not held.is_leaked(left)[0] and not held.is_leaked(right)[0]
    assert not list(windows(f"{left} {right}", held, low=9))

