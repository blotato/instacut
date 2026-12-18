# instacut

[![Opening a video in instacut and playing the cut version](demo.gif)](demo.mp4)

A 1:38 video cut down to 47 seconds. It took less than a second, running
locally on an M3 Max.

**Free alternative to cut.ai.** Drop in a talking video. In about one second
instacut removes the silences and the retakes and starts playing the result.
Fix anything you want by editing the transcript, then export a new video.

Everything runs on your Mac. Nothing is uploaded.

## Setup

You need a Mac with Apple Silicon (M1 or newer), [uv](https://docs.astral.sh/uv/),
and ffmpeg (used only for exporting).

```sh
brew install ffmpeg
uv sync
uv run instacut
```

The first launch downloads the speech model once (2.5 GB).

## How to use it

1. **Open a video.** Drop it on the window or click *Choose a video*
   (.mov, .mp4, .m4v).
2. **Watch the cut.** About a second later the edited version is ready.
   The player skips over everything that was cut.
3. **Fix what you don't like.**
   - Cut words have a line through them. Retakes are marked in red.
   - Select words and press <kbd>⌫</kbd> to cut them. Click *Restore* to bring them back.
   - Click a pause marker (like `1.2s`) to cut it or keep it.
   - Drag across the waveform at the bottom to select any stretch of time.
   - *Pauses: Natural / Fast / Faster* sets how much breathing room is left
     after each sentence. *Fast* is the default.
   - *Original* plays the untouched video, so you can compare.
4. **Export.** You get a new .mp4 next to the original.

| Key | Does |
|---|---|
| <kbd>Space</kbd> | Play or pause |
| <kbd>⌫</kbd> | Cut the selection |
| <kbd>⌘Z</kbd> / <kbd>⇧⌘Z</kbd> | Undo / redo |
| <kbd>←</kbd> <kbd>→</kbd> | Jump 5 seconds |
| <kbd>Esc</kbd> | Clear the selection |

## How it works

Think of it as three helpers that only listen to the sound.

1. **The listener** ([Silero VAD](https://github.com/snakers4/silero-vad)) hears
   the audio in tiny 32 ms pieces and answers one question for each piece:
   *is someone talking?* Every piece where nobody talks is a silence, and
   silences get cut. Each cut starts right on the first sound, with no extra
   space before it.
2. **The retake finder.** When you mess up a sentence, you stop, pause, and
   say it again. So if the start of a sentence sounds just like something you
   said a moment ago, the earlier try was a mistake. instacut compares the
   sound first, which is very cheap. For the few pairs that sound alike, a
   speech recogniser
   ([Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)) checks
   that the words really repeat. The last take always wins.
3. **The transcriber** (the same Parakeet model) writes down every word with
   its time, so you can edit the video like a text document.

While you edit, nothing is rendered. The app only keeps a list of
"play from here to here" ranges, and the player jumps between them. Only
*Export* makes a real file. ffmpeg cuts the ranges, the Mac's video
hardware encodes them, and the audio is evened out to about −14 LUFS
(roughly the loudness Instagram, TikTok and YouTube aim for).

For the 98-second example on an M3 Max:

| Step | Time |
|---|---|
| Read the audio | 0.11 s |
| Find speech and silences | 0.18 s |
| Find retakes | 0.31 s |
| **Ready to play** | **0.6 s** |
| Full transcript (loads while you watch) | 0.8 s |
| Export, 47 s result | 2.3 s |

## Limits

- **Apple Silicon only.** The speech model runs on Apple's MLX.
- **English only,** because the speech model is English.
- **A retake needs a pause before it.** If you restart a sentence without
  stopping, it isn't caught. Cut it by hand in the transcript.
- **Filler words** ("um", "uh") are not removed automatically yet.

## More

- [CONTRIBUTING.md](CONTRIBUTING.md): how to work on instacut.
- [AGENTS.md](AGENTS.md): notes for AI coding agents.

## License

[MIT](LICENSE). The two speech models have their own licenses, listed in
[CONTRIBUTING.md](CONTRIBUTING.md#models-and-licences).
