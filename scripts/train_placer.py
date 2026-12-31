import argparse
from pathlib import Path

import soundfile as sf

from autochart.dataset import PACKS
from autochart.training import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a new placement model from local training packs."
    )
    parser.add_argument("--packs", type=Path, default=PACKS)
    parser.add_argument("--output", type=Path, default=Path("models/placer.npz"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose another --output path")
    try:
        train(args.packs, args.output)
    except (ValueError, OSError, sf.SoundFileError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
