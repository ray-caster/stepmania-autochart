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

## Right tempo, wrong beat

At 150 BPM a beat lasts 400 milliseconds. Lock onto the halfway point and you can get the tempo exactly right while putting every arrow between the beats.

If the chart feels early or late by the same amount throughout, adjust `--offset`. If it drifts further out as you play, check `--bpm`. You can set either or both.

```sh
uv run --locked autochart song.ogg Songs/Local --title "Timing check" --bpm 150 --offset -0.310
```

That’s StepMania’s [offset convention](https://github.com/stepmania/stepmania/wiki/sm#offset). Beat zero falls **310 ms after** the audio starts. Autochart writes one BPM for the whole song, so tempo changes and stops will throw it off.

## From sound to feet

1. [Find the beat](autochart/tempo.py). Fold the peaks in the audio over candidate beat lengths. When the length is right, the peaks pile up in the same place.
2. [Choose when to step](autochart/place.py). A gradient-boosted model scores every sixteenth note using the sound around it, its position in the bar and the difficulty.
3. [Choose the arrows](autochart/steps.py). Track both feet, place jumps on accents and leave room for holds. [Check](autochart/rules.py) the footwork, density and repeated arrows.

The split between step placement and arrow selection comes from [Dance Dance Convolution](https://proceedings.mlr.press/v70/donahue17a.html). The beat-position features draw on [GenéLive!](https://arxiv.org/abs/2202.12823).

## What worked

I set aside 50 of the 243 songs in Otaku’s Dream packs 1–4 for the original prototype evaluation on 28 November 2026. The collection had 921 charts. The songs and charts stay out of this repository.

**Automatic timing.** On all 33 constant-tempo songs, the estimated BPM was within 0.5% of the author’s. Only **17 of 33** offsets agreed within 25 ms, measured modulo one beat. That missed my 80% target. Eight misses were 29–39 ms out. The other eight were 0.3–0.5 beats out.

**Step placement.** I gave both methods the chart authors’ timing grids and matched step times one to one within 25 ms. F1 balances finding the author’s steps against adding extra ones. Challenge scored highest. Beginner gained the most over simply picking the strongest onsets.

| Difficulty | Onset baseline F1 | Autochart F1 |
| --- | ---: | ---: |
| Beginner | 0.151 | **0.525** |
| Easy | 0.392 | 0.624 |
| Medium | 0.511 | 0.712 |
| Hard | 0.587 | 0.712 |
| Challenge | 0.656 | 0.746 |
| **Mean across difficulties** | **0.459** | **0.664** |

All 183 generated charts on those grids passed the prototype’s automated checks. They still need testing on a dance mat.

## Check the code

```sh
uv run --locked python -m unittest discover -s tests
uv run --locked ruff check
uv run --locked ruff format --check
```

The tests use synthetic pulses and temporary files. They don’t need StepMania or a song pack.

<details>
<summary>Train on your own charts</summary>

Put song folders containing an `.sm` and its audio under `data/packs/`. Include examples of all five difficulties. Folder names determine the training, development and holdout splits. Keep the names stable and use separate songs for each split.

```sh
uv run --locked --group train python -I scripts/train_placer.py --output models/local.npz
uv run --locked python -I scripts/gauge.py --split dev --model models/local.npz
uv run --locked autochart song.ogg Songs/Local --model models/local.npz --title "Local model"
```

Training checks the exported trees against scikit-learn before saving. The evaluator reports automatic timing separately from placement on reference grids. The holdout is guarded against accidental use.

</details>
