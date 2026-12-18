# Contributing

Thanks for helping. instacut should stay small, fast, and easy to understand.

## Get set up

```sh
brew install ffmpeg
uv sync
uv run instacut                 # open the app
uv run pytest                   # run the tests
```

You need a Mac with Apple Silicon. Put a short talking video with at least one
retake at `example1.mov` in the repo root to run the full tests. It isn't
committed (it's somebody's face), so the tests that need it are skipped
without it.

## Before you open a pull request

1. `uv run pytest` passes.
2. Opening `example1.mov` still takes under 1 second. The test checks this.
3. You tried your change in the app, not only in tests. For UI work,
   `uv run instacut --dev example1.mov` lets you use a normal browser and its
   dev tools.
4. If you changed how something works, update the README (for users) or
   AGENTS.md (for the next person reading the code).

Keep each pull request to one change. Say what was wrong or missing and how
you checked that your fix works.

## How we write code

- **Fast first.** Measure before and after. Paste the numbers in your PR.
- **Simple beats clever.** If a 10-year-old can't follow a comment, rewrite it.
- **Few dependencies.** Add one with `uv add` only when it saves a lot of code.
  Explain why in the PR.
- **Python:** type hints, small functions, no classes unless they hold state.
- **UI:** plain HTML, CSS, and JavaScript in `instacut/ui/`. No framework, no
  build step.

## Good first things to work on

- Remove filler words ("um", "uh") using the transcript.
- Catch retakes that restart without a pause.
- Zoom the timeline.
- Keyboard shortcut to play only the selection.
- Windows and Linux support. The speech model would need a non-MLX runner.

## Models and licences

- Silero VAD (`instacut/silero_vad.onnx`): MIT, see `instacut/silero_vad.LICENSE`.
- Parakeet TDT 0.6B v2 (downloaded on first run): CC-BY-4.0, by NVIDIA.
