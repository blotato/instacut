# AGENTS.md

Notes for AI coding agents working on instacut. Read README.md first for what
the app does. This file covers how the code fits together and what is easy to
break.

## Rules

- Use **uv** for everything: `uv sync`, `uv run …`, `uv add …`. Never pip.
- **Speed budget: open a video → edited version playing in under 1 s** for
  `example1.mov` (98 s). `uv run pytest` checks this. Don't add work to
  `core.analyze` unless it fits the budget. Slower things (like the full
  transcript) run after the editor is already showing.
- **Never re-encode before export.** Preview works by skipping ranges in the
  player. Only `export.py` runs ffmpeg.
- **No lead-in before a cut.** `PACE_PAD[*][0]` stays `0.0`. The user asked
  for every cut to start right on the first sound.
- Write docs and comments in plain words that a 10-year-old could follow.
  No marketing language.

## Map

```
instacut/
  core.py      Analysis. Audio → speech ranges, retakes, loudness, transcript.
  export.py    Kept ranges → new .mp4 (ffmpeg, VideoToolbox, loudness).
  app.py       Desktop window (pywebview), local HTTP server, Api for the page.
  ui/          The editor page: index.html, style.css, app.js (no build step).
  silero_vad.onnx   VAD model, loaded with onnxruntime (no torch).
tests/test_core.py
```

Data flow:

1. The page calls `Api.analyze(path)` → `core.analyze` → JSON with `speech`,
   `retakes`, `peaks`, `gain_db`, `pace_pad`.
2. The page shows the editor right away, then calls `Api.transcribe()`.
3. **All edit logic lives in `ui/app.js` → `app.recompute()`.** It builds a
   10 ms keep/cut mask from three layers, in order:
   - speech (VAD ranges + the second half of each word) padded by the pace
   - retakes (cut)
   - user edits `{start, end, keep}`

   Then it fills tiny gaps, drops tiny slivers, and produces `app.keep`.
4. `player.skip()` jumps the `<video>` over anything not in `app.keep`.
5. Export sends `app.keep` to `Api.export`. The page polls `export_status()`.

`core.keep_ranges` is a Python copy of layers 1–2, used by the CLI and tests.
If you change the padding rules, change both.

## Commands

```sh
uv run instacut [video]                  # the app
uv run instacut --dev [video]            # no window; prints a URL for a browser
uv run python -m instacut.core video.mov # CLI: timings, retakes, transcript
uv run pytest                            # tests (slow ones need example1.mov)
```

### Testing the UI

macOS screen capture may not show the app window, so test with `--dev`: open
the printed URL (it has `?dev&open=…`) in Chrome and drive it with browser
tools. In dev mode the page calls Python over `POST /api/<method>` instead of
pywebview. Everything works the same except file dialogs: open files with
`?open=` and export to `<name> (instacut).mp4` next to the source. Restart the
dev server after changing Python. Page files are served fresh, so a reload is
enough for them.

To check the real window (WebKit, not Chrome), script it with pywebview:
create the window with `Api`, call `window.evaluate_js("app.open(...)")`, then
read state such as `app.keep` or `video.currentTime` back with `evaluate_js`.

## Gotchas (each one has bitten already)

- **WebKit reports a stale `currentTime` right after a seek.** Acting on it
  causes a second skip that jumps backwards. `player.skip()` ignores times
  before `jumpTo` for 600 ms.
- **`requestAnimationFrame` stops when the window is hidden.** Skips also run
  on a 25 ms timer and on `timeupdate`.
- **Cut gaps under 0.1 s sound like glitches** and are filled in. Kept pieces
  under 0.12 s are dropped.
- **Parakeet gives the final "." token a long duration.** Punctuation must not
  stretch a word's end time (`Recognizer.words`).
- **Recogniser start times can run early.** Starts come from the VAD. Words
  only protect their second half.
- **The sound can start after the picture** (about 0.13 s on a phone) or have a
  hole in it. `core.load_audio` puts silence there. Without it, every later cut
  lands too early.
- **The recogniser sometimes drops a word.** Retake matching is fuzzy
  (`_find_restart`, difflib). Don't make it exact.
- **"Add some sirens" vs "Add some charts" sound alike.** That's why sound
  matching alone is not enough and the words are checked too.
- **All ML runs on one worker thread** (`Api._ml`). MLX and the loaded model
  should stay on the thread that created them.
- **pywebview exposes every public attribute of `Api` to the page.** Keep
  internals `_private`.
- **Web Audio needs a click** before it plays. Normalisation in preview is set
  up on the first `player.play()`.
- The video server only serves the open file, under a random token, on
  127.0.0.1. Keep it that way.

## Tuning knobs

| Where | What |
|---|---|
| `core.PACE_PAD` | pause kept (before, after) speech per pace |
| `core.speech_segments` | VAD thresholds, minimum speech and silence |
| `core.find_retakes` `max_cost` | sound-alike threshold (real retakes ≈ 0.15–0.17, other pairs ≥ 0.29; similar sentences like "add some sirens / add some charts" also score ≈ 0.18, the word check sorts those out) |
| `core._find_restart` | how many words must repeat |
| `core.TARGET_DB` | loudness target for normalising |
| `app.js` `MIN_GAP`, `MIN_PIECE` | smallest cut and smallest kept piece |
