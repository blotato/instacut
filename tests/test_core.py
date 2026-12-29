"""Fast checks for the cutting logic. Run: uv run pytest

The tests on example1.mov need that file in the repo root (it is not committed)
and the speech model; they are skipped when either is missing.
"""
import os
import time
from fractions import Fraction

import av
import numpy as np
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


def _clip(path, sound_at):
    """A small video with a 0.2 s beep at each time in `sound_at`, and no sound packets in between."""
    with av.open(str(path), "w") as c:
        v, a = c.add_stream("mpeg4", rate=10), c.add_stream("pcm_s16le", rate=core.SR, layout="mono")
        v.width = v.height = 64
        for i in range(30):
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")))
        c.mux(v.encode(None))
        for t in sound_at:
            beep = np.full((1, core.SR // 5), 8000, np.int16)
            f = av.AudioFrame.from_ndarray(beep, format="s16", layout="mono")
            f.sample_rate, f.pts, f.time_base = core.SR, round(t * core.SR), Fraction(1, core.SR)
            c.mux(a.encode(f))
        c.mux(a.encode(None))


@pytest.mark.parametrize("sound_at", [[0.0], [0.13], [0.5, 2.0]])
def test_sound_keeps_its_place_when_it_starts_late_or_has_a_hole(tmp_path, sound_at):
    _clip(tmp_path / "late.mkv", sound_at)
    audio, _ = core.load_audio(str(tmp_path / "late.mkv"))
    loud = np.flatnonzero(np.abs(audio) > 0.1) / core.SR
    starts = [loud[0]] + [b for a, b in zip(loud, loud[1:]) if b - a > 0.05]
    assert starts == pytest.approx(sound_at, abs=0.005)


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
