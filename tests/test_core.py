"""Fast checks for the cutting logic. Run: uv run pytest

The tests on example1.mov need that file in the repo root (it is not committed)
and the speech model; they are skipped when either is missing.
"""
import os
import time

import pytest

from instacut import core

ROOT = os.path.dirname(os.path.dirname(__file__))
EXAMPLE = os.path.join(ROOT, "example1.mov")


def test_restart_found_when_opening_repeats():
    a = "and before it finalizes edit".split()
    b = "and before it finalizes anything it shows me".split()
    assert core._find_restart(a, b) == 0


def test_restart_survives_one_dropped_word():
    a = "and before finalizes edit".split()            # recogniser missed "it"
    b = "and before it finalizes anything".split()
    assert core._find_restart(a, b) == 0


def test_restart_found_mid_segment():
    a = "watch this now here's the crazy".split()
    b = "now here's the crazy part claude".split()
    assert core._find_restart(a, b) == 2


def test_similar_but_different_sentences_are_not_retakes():
    assert core._find_restart("add some sirens".split(), "add some charts".split()) is None


def test_keep_ranges_cut_silence_and_retake():
    speech = [(1.0, 3.0), (5.0, 6.0), (8.0, 10.0)]
    retakes = [core.Retake(5.0, 7.9, "x")]
    keep = core.keep_ranges(12.0, speech, retakes, (0.0, 0.1))
    assert keep == [(1.0, 3.1), (8.0, 10.1)]


def test_keep_ranges_no_lead_in_by_default():
    before, _ = core.PACE_PAD[core.DEFAULT_PACE]
    assert before == 0.0


needs_example = pytest.mark.skipif(not os.path.exists(EXAMPLE), reason="example1.mov not present")


@pytest.fixture(scope="module")
def recognizer():
    try:
        return core.Recognizer()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"speech model unavailable: {e}")


@needs_example
def test_example_cuts_both_retakes_fast(recognizer):
    core.analyze(EXAMPLE, recognizer)                 # warm caches
    t = time.perf_counter()
    r = core.analyze(EXAMPLE, recognizer)
    elapsed = time.perf_counter() - t
    texts = [rt.text.lower() for rt in r.retakes]
    assert len(r.retakes) == 2, texts
    assert any("finalizes" in x for x in texts)
    assert any("crazy part" in x for x in texts)
    assert elapsed < 1.0, f"analysis took {elapsed:.2f}s, budget is 1s"
