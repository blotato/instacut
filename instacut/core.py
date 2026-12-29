"""Find the parts of a video worth keeping: speech, minus silences and retakes.

Nothing here touches the video. We only listen to the audio and return time
ranges in seconds. The player skips the rest; export.py renders it at the end.

Steps (about 0.6 s for the 98 s example on an M3 Max):
  1. Decode the audio track to 16 kHz mono with PyAV.
  2. Silero VAD finds where someone is talking. Everything else is silence.
  3. Retakes: if the opening of a sentence was already said in the segment
     before it, that earlier take was abandoned. A cheap sound-alike check
     (MFCC + DTW) picks candidates; the speech recogniser confirms that the
     words really repeat. The last take always wins.
Then, separately, `transcribe` turns all speech into words for the editor.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import av
import numpy as np
import onnxruntime as ort

SR = 16000
CHUNK = 512          # Silero v5 window at 16 kHz (32 ms)
CONTEXT = 64         # Silero v5 prepends the last 64 samples of the previous chunk
MIN_HOLE = 0.01      # fill missing sound longer than this (s); shorter is rounding in the timestamps
FPS = 100            # feature frames per second for retake matching (10 ms hop)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "silero_vad.onnx")
ASR_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"

# How much pause to leave (before, after) each bit of speech, in seconds.
# Before is always 0: every clip starts right on the first sound. (The VAD start
# is already pulled back to where the voice really begins, see speech_segments.)
# After differs per pace, so soft word endings are not clipped.
PACE_PAD = {
    "natural": (0.0, 0.30),
    "fast": (0.0, 0.12),       # default
    "faster": (0.0, 0.05),
}
TARGET_DB = -14.0              # speech loudness after normalising (RMS dBFS, about -14 LUFS like social apps)
MAX_GAIN_DB = 20.0
DEFAULT_PACE = "fast"

Range = tuple[float, float]


@dataclass
class Retake:
    start: float
    end: float
    text: str


@dataclass
class Word:
    text: str      # as spoken, with punctuation, for display
    norm: str      # lowercase, no punctuation, for matching
    start: float
    end: float


@dataclass
class Analysis:
    path: str
    duration: float
    speech: list[Range]                  # where someone talks (no padding)
    retakes: list[Retake]                # abandoned takes to cut
    peaks: list[float]                   # waveform overview, 0..1
    gain_db: float = 0.0                 # volume change that normalises the speech
    timings: dict[str, float] = field(default_factory=dict)
    audio: np.ndarray | None = field(default=None, repr=False)

    def keep(self, pace: str = DEFAULT_PACE, remove_silences: bool = True,
             remove_retakes: bool = True) -> list[Range]:
        return keep_ranges(self.duration, self.speech, self.retakes if remove_retakes else [],
                           PACE_PAD[pace] if remove_silences else None)

    def to_json(self) -> dict:
        return {
            "path": self.path,
            "name": os.path.basename(self.path),
            "duration": self.duration,
            "speech": self.speech,
            "retakes": [r.__dict__ for r in self.retakes],
            "peaks": self.peaks,
            "gain_db": self.gain_db,
            "timings": self.timings,
        }


# ---------------------------------------------------------------- audio
def load_audio(path: str) -> tuple[np.ndarray, float]:
    """Decode the audio track to 16 kHz mono float32. Also returns the clip duration."""
    with av.open(path) as c:
        if not c.streams.audio:
            raise ValueError("This video has no audio track, so there is nothing to listen to.")
        duration = (c.duration or 0) / av.time_base
        begin = (c.start_time or 0) / av.time_base
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        out, end = [], begin
        for f in c.decode(c.streams.audio[0]):
            # Phones often start the sound a little after the picture, and a recorder can
            # drop some. Put silence there, or every cut after it lands too early.
            if f.time is not None:
                if f.time - end > MIN_HOLE:
                    out += [r.to_ndarray()[0] for r in rs.resample(None)]
                    rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
                    have = sum(map(len, out))
                    out.append(np.zeros(max(0, round((f.time - begin) * SR) - have), np.float32))
                end = f.time + f.samples / f.sample_rate
            out += [r.to_ndarray()[0] for r in rs.resample(f)]
        out += [r.to_ndarray()[0] for r in rs.resample(None)]
    audio = np.concatenate(out).astype(np.float32)
    return audio, max(duration, len(audio) / SR)


def waveform_peaks(audio: np.ndarray, bins: int = 2000) -> list[float]:
    n = len(audio) // bins
    if n == 0:
        return []
    p = np.abs(audio[: n * bins]).reshape(bins, n).max(1)
    p = np.sqrt(p / (p.max() + 1e-9))          # sqrt: quiet parts stay visible
    return [round(float(x), 3) for x in p]


# ---------------------------------------------------------------- VAD
_vad: ort.InferenceSession | None = None


def vad_session() -> ort.InferenceSession:
    global _vad
    if _vad is None:
        so = ort.SessionOptions()
        so.inter_op_num_threads = so.intra_op_num_threads = 1
        _vad = ort.InferenceSession(MODEL_PATH, so, providers=["CPUExecutionProvider"])
    return _vad


def vad_probs(audio: np.ndarray, streams: int = 32) -> np.ndarray:
    """Silero VAD speech probability per 32 ms chunk.

    Silero remembers what it heard, so it must run chunk by chunk. To go faster
    we cut the audio into `streams` pieces and run them side by side as one batch.
    """
    sess = vad_session()
    n_chunks = int(np.ceil(len(audio) / CHUNK))
    per = int(np.ceil(n_chunks / streams))
    padded = np.zeros(per * streams * CHUNK, np.float32)
    padded[: len(audio)] = audio
    x = padded.reshape(streams, per, CHUNK)
    state = np.zeros((2, streams, 128), np.float32)
    ctx = np.zeros((streams, CONTEXT), np.float32)
    sr = np.array(SR, dtype=np.int64)
    probs = np.empty((streams, per), np.float32)
    for i in range(per):
        out, state = sess.run(None, {"input": np.concatenate([ctx, x[:, i]], 1), "state": state, "sr": sr})
        probs[:, i] = out[:, 0]
        ctx = x[:, i, -CONTEXT:]
    return probs.reshape(-1)[:n_chunks]


def speech_segments(probs: np.ndarray, thr: float = 0.5, min_speech: float = 0.25,
                    min_silence: float = 0.3) -> list[Range]:
    """Turn per-chunk probabilities into speech ranges (seconds).

    Speech starts when the probability crosses `thr`, but the voice really began
    a little earlier, so each start is walked back while the probability is
    still above the lower threshold. That keeps first syllables without padding.
    """
    dt = CHUNK / SR
    low = thr - 0.15
    segs, start, speaking = [], 0, False
    for i, p in enumerate(probs):
        if not speaking and p >= thr:
            speaking, start = True, i
            while start > 0 and probs[start - 1] >= low and (not segs or start - 1 > segs[-1][1] / dt):
                start -= 1
        elif speaking and p < low:
            speaking = False
            segs.append([start * dt, i * dt])
    if speaking:
        segs.append([start * dt, len(probs) * dt])
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_silence:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged if e - s >= min_speech]


def loudness_gain(audio: np.ndarray, speech: list[Range]) -> float:
    """dB to add so the speech sits at TARGET_DB. Peaks are handled by a limiter."""
    parts = [audio[int(s * SR):int(e * SR)] for s, e in speech]
    if not parts:
        return 0.0
    x = np.concatenate(parts)
    rms_db = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)
    return round(float(np.clip(TARGET_DB - rms_db, -MAX_GAIN_DB, MAX_GAIN_DB)), 2)


def keep_ranges(duration: float, speech: list[Range], retakes: list[Retake],
                pad: tuple[float, float] | None) -> list[Range]:
    """What to play. pad=None keeps silences; else (before, after) seconds of pause around speech."""
    if pad is None:
        base = [(0.0, duration)]
    else:
        base = []
        for s, e in speech:
            s, e = max(0.0, s - pad[0]), min(duration, e + pad[1])
            if base and s <= base[-1][1]:
                base[-1] = (base[-1][0], e)
            else:
                base.append((s, e))
    out: list[Range] = []
    for s, e in base:
        pieces = [(s, e)]
        for r in retakes:
            pieces = [p for a, b in pieces for p in ((a, min(b, r.start)), (max(a, r.end), b)) if p[1] - p[0] > 0.1]
        out += pieces
    return out


# ---------------------------------------------------------------- sound-alike matching
def _mel_fb(n_fft: int = 512, n_mels: int = 40) -> np.ndarray:
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    bins = np.floor((n_fft + 1) * mel2hz(np.linspace(hz2mel(80), hz2mel(7600), n_mels + 2)) / SR).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb


def features(audio: np.ndarray) -> np.ndarray:
    """MFCC-like features at 10 ms hop, mean-normalised, unit-length rows."""
    n_fft, win, hop = 512, 400, SR // FPS
    n = 1 + (len(audio) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(audio[idx] * np.hanning(win).astype(np.float32), n_fft)) ** 2
    logmel = np.log(spec @ _mel_fb(n_fft).T + 1e-6)
    dct = np.cos(np.pi / 40 * (np.arange(40)[:, None] + 0.5) * np.arange(1, 14)[None, :])  # c1..c13
    cep = logmel @ dct
    cep -= cep.mean(0)
    cep /= np.linalg.norm(cep, axis=1, keepdims=True) + 1e-8
    return cep.astype(np.float32)


def subseq_dtw(query: np.ndarray, ref: np.ndarray) -> float:
    """How well `query` matches anywhere inside `ref` (mean cosine cost, lower = closer).

    Each query frame advances 0, 1 or 2 ref frames, so every row is one vector op.
    """
    cost = 1.0 - query @ ref.T
    inf = np.float32(np.inf)
    d = cost[0].copy()
    for row in cost[1:]:
        d = np.minimum(d, np.minimum(np.concatenate([[inf], d[:-1]]), np.concatenate([[inf, inf], d[:-2]]))) + row
    return float(d.min() / len(cost))


# ---------------------------------------------------------------- speech recognition
class Recognizer:
    """Parakeet TDT 0.6B on MLX (Apple GPU). Load once; a short clip then takes ~40 ms."""

    def __init__(self) -> None:
        import mlx.core as mx
        from parakeet_mlx import from_pretrained
        from parakeet_mlx.audio import get_logmel
        self._mx, self._mel = mx, get_logmel
        self.model = from_pretrained(ASR_MODEL)
        self.words(np.zeros(SR, np.float32))  # warm up

    def words(self, clip: np.ndarray, offset: float = 0.0) -> list[Word]:
        mel = self._mel(self._mx.array(clip), self.model.preprocessor_config)
        out: list[Word] = []
        for t in self.model.generate(mel)[0].tokens:
            if t.text.startswith(" ") or not out:
                out.append(Word(t.text.strip(), "", offset + t.start, offset + t.end))
            else:
                out[-1].text += t.text
                if re.search(r"\w", t.text):   # a trailing "." token can last ~1 s; don't stretch the word
                    out[-1].end = offset + t.end
        for w in out:
            w.norm = re.sub(r"[^a-z0-9']", "", w.text.lower())
        return [w for w in out if w.norm]


def _find_restart(a: list[str], b: list[str], min_words: int = 3) -> int | None:
    """Word index in A where B starts over, if A is an abandoned take of B.

    Fuzzy (difflib) so one dropped or misheard word doesn't break the match:
    B must open with words found in A, and most of A from there on must recur in B.
    """
    sm = SequenceMatcher(None, a, b[: len(a) + 2], autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size]
    if not blocks or blocks[0].b > 1:
        return None
    p = blocks[0].a
    matched = sum(m.size for m in blocks)
    return p if matched >= min_words and matched >= 0.6 * (len(a) - p) else None


def find_retakes(audio: np.ndarray, speech: list[Range], recognizer: Recognizer,
                 max_cost: float = 0.25, lookahead: int = 2) -> tuple[list[Retake], int]:
    """Returns (retakes, how many candidates needed the recogniser)."""
    feats = features(audio)
    f = lambda s, e: feats[int(s * FPS):int(e * FPS)]
    cache: dict[tuple[int, float], list[Word]] = {}

    def words(k: int, max_len: float = 1e9) -> list[Word]:
        s, e = speech[k]
        e = min(e, s + max_len)
        if (k, e) not in cache:
            cache[(k, e)] = recognizer.words(audio[int(s * SR):int(e * SR)], s)
        return cache[(k, e)]

    retakes, checked = [], 0
    for i, (sa, ea) in enumerate(speech):
        for j in range(i + 1, min(i + 1 + lookahead, len(speech))):
            sb, eb = speech[j]
            a, b = f(sa, ea), f(sb, eb)
            if len(a) < 20 or len(b) < 20 or subseq_dtw(b[:100], a) > max_cost:
                continue                      # B's first second doesn't sound like anything in A
            checked += 1
            wa, wb = words(i), words(j, ea - sa + 1.0)
            p = _find_restart([w.norm for w in wa], [w.norm for w in wb])
            if p is not None:
                # Whole segment abandoned: also cut the pause before it, so no stray
                # breath or half-word survives. Partial: cut from the restarted word.
                prev_end = speech[i - 1][1] if i else 0.0
                start = max(sa, wa[p].start - 0.05) if p else max(prev_end, sa - 0.3)
                end = max(ea, sb - 0.15)          # and the pause up to the good take
                retakes.append(Retake(round(start, 3), round(end, 3), " ".join(w.text for w in wa[p:])))
                break
    return retakes, checked


def transcribe(audio: np.ndarray, speech: list[Range], recognizer: Recognizer,
               window: float = 20.0) -> list[Word]:
    """All words, with times. Only speech is sent to the model, in windows of ~20 s."""
    groups: list[list[float]] = []
    for s, e in speech:
        if groups and e - groups[-1][0] <= window:
            groups[-1][1] = e
        else:
            groups.append([s, e])
    words: list[Word] = []
    for s, e in groups:
        s, e = max(0.0, s - 0.1), min(len(audio) / SR, e + 0.1)
        words += recognizer.words(audio[int(s * SR):int(e * SR)], s)
    return words


# ---------------------------------------------------------------- main entry point
def analyze(path: str, recognizer: Recognizer | None = None) -> Analysis:
    tm: dict[str, float] = {}
    t = time.perf_counter()
    audio, duration = load_audio(path)
    tm["decode"] = time.perf_counter() - t

    t = time.perf_counter()
    speech = speech_segments(vad_probs(audio))
    tm["vad"] = time.perf_counter() - t

    t = time.perf_counter()
    retakes, checked = find_retakes(audio, speech, recognizer) if recognizer else ([], 0)
    tm["retakes"] = time.perf_counter() - t

    tm["total"] = sum(tm.values())
    tm["asr_checks"] = checked
    return Analysis(path, duration, speech, retakes, waveform_peaks(audio),
                    loudness_gain(audio, speech), tm, audio)


if __name__ == "__main__":
    import sys
    t = time.perf_counter()
    rec = Recognizer()
    print(f"recognizer ready in {time.perf_counter() - t:.2f}s")
    r = analyze(sys.argv[1], rec)
    keep = r.keep()
    print({k: round(v, 3) for k, v in r.timings.items()})
    print(f"{r.duration:.1f}s -> {sum(e - s for s, e in keep):.1f}s, normalise {r.gain_db:+.1f} dB")
    for rt in r.retakes:
        print(f"retake {rt.start:6.2f}-{rt.end:6.2f}  '{rt.text}'")
    t = time.perf_counter()
    words = transcribe(r.audio, r.speech, rec)
    print(f"transcript: {len(words)} words in {time.perf_counter() - t:.2f}s")
    print(" ".join(w.text for w in words))
