# Read what a media file actually is

Generated images and audio files carry their own truth — format, size, encoder, and often the whole recipe that produced them. This plugin reads that, instead of guessing from a filename.

## Tools

- `media_inspect(path)` — for images: format, pixel dimensions, colour type, producing software, and whether the file carries an embedded ComfyUI graph. For audio: codec, sample rate, channels, bit depth, bit rate, duration, and a Whisper-readiness verdict (16 kHz mono, or not).
- `comfy_graph(path, raw?)` — reads the ComfyUI API-format workflow out of a generated PNG: node count and types, checkpoints, VAEs, LoRAs, sampler, scheduler, steps, CFG, seed and output size. Pass `raw: true` to also get the prompt JSON.

## Why it earns its place

A ComfyUI render is reproducible only if you still know its graph, and that graph is inside the PNG. Asking "which checkpoint, which seed, which sampler" of a file is a question an agent should be able to answer from evidence.

## Requirements

- `exiftool` on `PATH` (or an absolute path in settings)
- `ffprobe` on `PATH` (or an absolute path in settings)

Both are checked at call time; a missing binary produces a clear error rather than a wrong reading.
