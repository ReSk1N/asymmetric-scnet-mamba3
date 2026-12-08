"""MoisesDB six-stem adapter with training-only remix and pitch augmentation.

Each example contains stereo float32 arrays:
    mixture: [2, samples]
    targets[stem]: [2, samples]

The six target names are vocals, bass, drums, guitar, piano, and other.
All source categories not explicitly mapped to one of the first five names
are summed into ``other``.

Important split rule:
    If ``augment_missing_gp=True``, ``donor_ids`` is required and must contain
    ONLY track IDs belonging to the training split. Do not enable donor
    augmentation on validation/test datasets.

The adapter assumes the installed MoisesDB package exposes ``db[i].id`` and
``db[i].stems`` where ``stems`` is a mapping from stem-name strings to audio
arrays sampled at the requested ``sample_rate``. Verify those details against
the version of moises-db installed in your environment.

Dependencies: moises-db, librosa, numpy.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import librosa
import numpy as np
from moisesdb.dataset import MoisesDB


STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")
AUGMENTABLE_STEMS = ("guitar", "piano")
DIRECT_MAP = {
    "vocals": "vocals",
    "bass": "bass",
    "drums": "drums",
    "guitar": "guitar",
    "piano": "piano",
}


def _stereo(audio: np.ndarray) -> np.ndarray:
    """Convert mono/stereo audio to contiguous float32 [2, samples]."""
    x = np.asarray(audio, dtype=np.float32)

    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2:
        # Common [samples, channels] layout.
        if x.shape[1] in (1, 2) and x.shape[0] > 2:
            x = x.T
    else:
        raise ValueError(f"Expected 1D or 2D audio, got shape {x.shape}")

    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] != 2:
        raise ValueError(
            f"Expected mono or stereo audio, got channel dimension {x.shape[0]}"
        )

    if x.shape[1] == 0:
        raise ValueError("Audio stem is empty")

    if not np.all(np.isfinite(x)):
        raise ValueError("Audio contains NaN or infinite values")

    return np.ascontiguousarray(x, dtype=np.float32)


def _fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Right-pad with silence or truncate to exactly ``length`` samples."""
    if audio.shape[-1] < length:
        return np.pad(audio, ((0, 0), (0, length - audio.shape[-1])))
    return np.ascontiguousarray(audio[:, :length])


def _sum_audio(
    items: Iterable[np.ndarray], shape: Tuple[int, int]
) -> np.ndarray:
    out = np.zeros(shape, dtype=np.float32)
    for item in items:
        out += item
    return out


def _has_energy(audio: np.ndarray, threshold: float = 1e-7) -> bool:
    return bool(audio.size and np.max(np.abs(audio)) > threshold)


def _fade_edges(audio: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply short edge fades to a donor segment to reduce clicks."""
    if fade_samples <= 0 or audio.shape[-1] < 2:
        return audio

    fade = min(fade_samples, audio.shape[-1] // 2)
    if fade <= 0:
        return audio

    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade, endpoint=True, dtype=np.float32)
    out[:, :fade] *= ramp[None, :]
    out[:, -fade:] *= ramp[::-1][None, :]
    return out


@dataclass
class SixStemExample:
    mixture: np.ndarray  # [2, samples]
    targets: Dict[str, np.ndarray]  # each [2, samples]
    track_id: str
    augmented: bool = False
    pitch_shift_semitones: int = 0


class MoisesDBSixStem:
    """Load MoisesDB as V/B/D/G/P/Other with optional training-only remixing.

    ``augment_missing_gp`` fills a silent guitar and/or piano target using a
    randomly selected donor stem from another track in ``donor_ids``.

    Donor audio is randomly cropped when longer than the recipient, or
    silence-padded and randomly positioned when shorter. It is never looped.

    Pitch shifting is applied independently but identically (same semitone
    count) to every target stem. The mixture is then reconstructed from the
    transformed targets, ensuring exact target/mixture additivity.
    """

    def __init__(
        self,
        data_path: str,
        sample_rate: int = 44100,
        augment_missing_gp: bool = False,
        donor_ids: Optional[Iterable[str]] = None,
        seed: int = 1234,
        pitch_shift_semitones: Optional[Sequence[int]] = None,
        donor_gain_db: Tuple[float, float] = (-9.0, -3.0),
        donor_fade_ms: float = 20.0,
        donor_cache_size: int = 8,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if donor_cache_size < 0:
            raise ValueError("donor_cache_size must be non-negative")
        if donor_fade_ms < 0:
            raise ValueError("donor_fade_ms must be non-negative")
        if (
            len(donor_gain_db) != 2
            or not np.isfinite(donor_gain_db).all()
            or donor_gain_db[0] > donor_gain_db[1]
        ):
            raise ValueError("donor_gain_db must be an ordered (min_db, max_db) pair")

        if pitch_shift_semitones is not None:
            pitch_shift_semitones = tuple(int(x) for x in pitch_shift_semitones)
            if not pitch_shift_semitones:
                raise ValueError(
                    "pitch_shift_semitones cannot be empty; use None to disable"
                )

        if augment_missing_gp and donor_ids is None:
            raise ValueError(
                "donor_ids is required when augment_missing_gp=True. "
                "Pass training-split track IDs only to prevent split leakage."
            )

        self.db = MoisesDB(data_path=data_path, sample_rate=sample_rate)
        self.sample_rate = int(sample_rate)
        self.augment_missing_gp = bool(augment_missing_gp)
        self.rng = np.random.default_rng(seed)
        self.pitch_shift_semitones = pitch_shift_semitones
        self.donor_gain_db = (float(donor_gain_db[0]), float(donor_gain_db[1]))
        self.donor_fade_samples = int(round(donor_fade_ms * self.sample_rate / 1000))
        self.donor_cache_size = int(donor_cache_size)

        self._ids = [str(self.db[i].id) for i in range(len(self.db))]
        self._id_to_index = {track_id: i for i, track_id in enumerate(self._ids)}

        if len(self._id_to_index) != len(self._ids):
            raise ValueError("MoisesDB contains duplicate track IDs")

        requested_donors = set(str(x) for x in donor_ids) if donor_ids is not None else set()
        unknown = requested_donors.difference(self._id_to_index)
        if unknown:
            sample = sorted(unknown)[:5]
            raise ValueError(
                f"donor_ids contains IDs not found in this dataset (examples: {sample})"
            )

        self._donor_indices = [
            self._id_to_index[track_id]
            for track_id in requested_donors
        ]
        self._donor_cache: OrderedDict[int, Dict[str, np.ndarray]] = OrderedDict()
        self._donor_candidates: Dict[str, list[int]] = {
            stem: [] for stem in AUGMENTABLE_STEMS
        }
        self._donor_index_built = False

    def __len__(self) -> int:
        return len(self.db)

    def _load_raw(self, index: int) -> Dict[str, np.ndarray]:
        track = self.db[index]
        raw = track.stems

        if not isinstance(raw, Mapping):
            raise TypeError(
                f"Expected track.stems to be a mapping, got {type(raw).__name__}"
            )

        mapped: Dict[str, list[np.ndarray]] = {name: [] for name in STEMS}
        for name, audio in raw.items():
            key = str(name).lower().strip()
            target = DIRECT_MAP.get(key, "other")
            mapped[target].append(_stereo(audio))

        arrays = [audio for group in mapped.values() for audio in group]
        if not arrays:
            raise ValueError(f"Track {track.id} contains no readable stems")

        length = max(audio.shape[-1] for audio in arrays)
        return {
            stem: _sum_audio(
                (_fit_length(audio, length) for audio in group),
                (2, length),
            )
            for stem, group in mapped.items()
        }

    def _build_donor_index(self) -> None:
        """Inspect donor tracks once and record which tracks contain G/P.

        This avoids repeatedly scanning the donor pool for every training
        example. Audio arrays are not retained during this metadata pass.
        """
        if self._donor_index_built:
            return

        candidates = {stem: [] for stem in AUGMENTABLE_STEMS}
        for index in self._donor_indices:
            raw = self.db[index].stems
            names = {str(name).lower().strip() for name in raw.keys()}
            for stem in AUGMENTABLE_STEMS:
                if stem in names:
                    candidates[stem].append(index)

        self._donor_candidates = candidates
        self._donor_index_built = True

    def _donor_targets(self, index: int) -> Dict[str, np.ndarray]:
        """Load a donor on demand with a small LRU cache."""
        if index in self._donor_cache:
            self._donor_cache.move_to_end(index)
            return self._donor_cache[index]

        targets = self._load_raw(index)
        if self.donor_cache_size > 0:
            self._donor_cache[index] = targets
            self._donor_cache.move_to_end(index)
            while len(self._donor_cache) > self.donor_cache_size:
                self._donor_cache.popitem(last=False)
        return targets

    def _choose_donor(self, stem: str, recipient_index: int) -> Optional[int]:
        self._build_donor_index()
        candidates = [
            i for i in self._donor_candidates[stem]
            if i != recipient_index
        ]
        if not candidates:
            return None
        return int(self.rng.choice(candidates))

    def _prepare_donor(self, donor: np.ndarray, length: int) -> np.ndarray:
        """Crop/pad and randomly position donor audio without repetition."""
        donor_length = donor.shape[-1]

        if donor_length >= length:
            max_start = donor_length - length
            start = int(self.rng.integers(0, max_start + 1)) if max_start else 0
            segment = donor[:, start:start + length].copy()
        else:
            segment = np.zeros((2, length), dtype=np.float32)
            max_start = length - donor_length
            start = int(self.rng.integers(0, max_start + 1)) if max_start else 0
            segment[:, start:start + donor_length] = donor

        gain_db = float(self.rng.uniform(*self.donor_gain_db))
        segment *= np.float32(10.0 ** (gain_db / 20.0))
        return _fade_edges(segment, self.donor_fade_samples)

    def _pitch_shift(
        self, targets: Dict[str, np.ndarray], steps: int
    ) -> Dict[str, np.ndarray]:
        if steps == 0:
            return targets

        shifted: Dict[str, np.ndarray] = {}
        for stem, audio in targets.items():
            channels = [
                librosa.effects.pitch_shift(
                    y=channel,
                    sr=self.sample_rate,
                    n_steps=steps,
                )
                for channel in audio
            ]
            shifted[stem] = np.stack(channels).astype(np.float32)

        # librosa may return a slightly different length depending on version.
        length = min(audio.shape[-1] for audio in shifted.values())
        return {stem: audio[:, :length] for stem, audio in shifted.items()}

    def __getitem__(self, index: int) -> SixStemExample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        track = self.db[index]
        targets = self._load_raw(index)
        length = max(audio.shape[-1] for audio in targets.values())
        targets = {
            stem: _fit_length(audio, length)
            for stem, audio in targets.items()
        }

        augmented = False
        if self.augment_missing_gp:
            for stem in AUGMENTABLE_STEMS:
                if _has_energy(targets[stem]):
                    continue

                donor_index = self._choose_donor(stem, index)
                if donor_index is None:
                    continue

                donor_targets = self._donor_targets(donor_index)
                donor_audio = donor_targets[stem]
                if not _has_energy(donor_audio):
                    # The stem key may exist but contain silence.
                    continue

                donor_segment = self._prepare_donor(donor_audio, length)
                targets[stem] = targets[stem] + donor_segment
                augmented = True

        steps = 0
        if self.pitch_shift_semitones is not None:
            steps = int(self.rng.choice(self.pitch_shift_semitones))
            targets = self._pitch_shift(targets, steps)

        # Always construct the mixture from the final targets. This guarantees
        # mixture == sum(targets) up to floating-point summation precision.
        final_length = next(iter(targets.values())).shape[-1]
        mixture = _sum_audio(targets.values(), (2, final_length))

        return SixStemExample(
            mixture=mixture,
            targets=targets,
            track_id=str(track.id),
            augmented=augmented,
            pitch_shift_semitones=steps,
        )
