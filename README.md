# Autochart  ← ↓ ↑ →

Give it one audio file. Get a StepMania song folder with five four-panel charts, from Beginner to Challenge.

The awkward part of writing Beginner is deciding which sounds to leave out.

```text
Beat          1      2      3      4
Beginner    1000   0000   0010   0000
Challenge   1000   0100   0010   1001
```

Read each group of four digits as **← ↓ ↑ →**. On beat four, the Challenge player jumps on both outside arrows. The Beginner player gets a breather.

## Make a chart

Start with an MP3, OGG, WAV or FLAC recording with a steady beat. Run this from the project folder with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. The trained model is included. Everything runs locally on the CPU.

```sh
uv run --locked autochart song.ogg Songs/Local
```

```text
Songs/Local/song/
├── song.ogg
└── song.sm
```

`Songs/Local` is relative to your current directory. Point it at a pack inside StepMania’s `Songs` folder or copy the new `song` folder into a pack afterwards. Reload songs in StepMania and pick a difficulty.

The command prints each chart’s meter, steps per second and any warnings. It checks all five charts by reading them back before saving the folder. It copies compatible audio directly and converts FLAC to 16-bit WAV for StepMania 5.1. Your input stays untouched.

Use `--title` to name a new folder, `--artist` for the credit and `--seed` to try different arrows on the same step times. Autochart refuses to overwrite an existing folder.

</details>
