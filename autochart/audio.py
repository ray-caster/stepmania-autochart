import hashlib
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 22050
HOP = 128
FR = SR / HOP
BANDS = 8
MIN_SECONDS = 2
CACHE = Path("data/cache")
EXTENSIONS = (".ogg", ".oga", ".mp3", ".wav", ".wave", ".flac")
Features = dict[str, np.ndarray]


def load(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"No such audio file: {path}")
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Expected a WAV, OGG, MP3 or FLAC file")
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.SoundFileError as error:
        raise ValueError(f"Could not decode {path.name}: {error}") from error
    if len(samples) < MIN_SECONDS * rate:
        raise ValueError(f"Audio is too short. Provide at least {MIN_SECONDS} seconds")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples")
    mono = samples.mean(axis=1)
    if np.ptp(mono) < 1e-7:
        raise ValueError("Audio is silent or has no variation after mixing to mono")
    if rate == SR:
        return mono
    import librosa

    return librosa.resample(mono, orig_sr=rate, target_sr=SR)


def write_music(source: Path, folder: Path, stem: str) -> str:
    info = sf.info(source)
    if info.channels <= 2:
        supported = {
            ("WAV", "PCM_16"): ".wav",
            ("OGG", "VORBIS"): ".ogg",
            ("MP3", "MPEG_LAYER_III"): ".mp3",
        }
        extension = supported.get((info.format, info.subtype))
        if extension:
            name = stem + extension
            shutil.copyfile(source, folder / name)
            return name
    name = stem + ".wav"
    channels = info.channels if info.channels <= 2 else 1
    with sf.SoundFile(folder / name, "w", info.samplerate, channels, subtype="PCM_16") as output:
        for block in sf.blocks(source, blocksize=65536, dtype="float32", always_2d=True):
            output.write(block.mean(axis=1) if info.channels > 2 else block)
    return name


def _flux(spectrum: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.diff(spectrum, axis=1, prepend=spectrum[:, :1]))


def _separate(samples: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    spectrum = np.abs(librosa.stft(samples, n_fft=2048, hop_length=HOP * 4))
    harmonic, percussive = librosa.decompose.hpss(spectrum)
    filters = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=64)

    def upsample(component):
        energy = np.log1p(10 * (filters @ component))
        x = np.arange(frames) / 4
        xp = np.arange(energy.shape[1])
        return np.stack([np.interp(x, xp, row) for row in energy])

    return upsample(harmonic), upsample(percussive)


def _extract(samples: np.ndarray) -> Features:
    import librosa

    spectrum = np.abs(librosa.stft(samples, n_fft=1024, hop_length=HOP))
    filters = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=64)
    mel = np.log1p(10 * (filters @ spectrum))
    harmonic, percussive = _separate(samples, mel.shape[1])
    flux = _flux(mel)
    bands = np.stack([part.mean(axis=0) for part in np.split(flux, BANDS)])
    return {
        "env": flux.mean(axis=0).astype(np.float32),
        "bands": bands.astype(np.float32),
        "perc": _flux(percussive).mean(axis=0).astype(np.float32),
        "rms": mel.mean(axis=0).astype(np.float32),
        "harm": harmonic.mean(axis=0).astype(np.float32),
        "dur": np.array(len(samples) / SR),
    }


def features(path: Path, cache: bool = False) -> Features:
    path = Path(path)
    if not cache:
        return _extract(load(path))
    stat = path.stat()
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|v4"
    cached = CACHE / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".npz")
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as data:
            return dict(data)
    result = _extract(load(path))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cached, **result)
    return result


def centred_mean(values: np.ndarray, width: int) -> np.ndarray:
    start = (width - 1) // 2
    full = np.convolve(values, np.ones(width) / width, mode="full")
    return full[start : start + len(values)]


def at_times(data: np.ndarray, times: np.ndarray, win: int = 1) -> np.ndarray:
    last = data.shape[-1] - 1
    frames = np.clip(np.round(times * FR).astype(int), 0, last)
    if win == 0:
        return data[..., frames]
    return np.maximum.reduce(
        [data[..., np.clip(frames + shift, 0, last)] for shift in range(-win, win + 1)]
    )
