# From the Hugging Face Space Zyphra/ZONOS3-Small (Apache-2.0), revision 95a0e327: loudness.py; changes: none.
# SPDX-License-Identifier: Apache-2.0
"""Loudness normalization of generated speech: ITU-R BS.1770 gated loudness brought to a target, behind a look-ahead true-peak limiter.

A whole clip gets one gain from its integrated loudness. A stream gets a gain that follows a running gated loudness, which starts from a prior and settles as speech arrives; each chunk is measured before it is sent, so the stream gains no delay beyond the limiter's look-ahead (about 3 ms).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import firwin, lfilter, sosfilt

# BS.1770-4 K-weighting as two analog prototypes (shelf, then high-pass), mapped to any sample rate as libebur128 does.
SHELF_FREQUENCY_HZ = 1681.974450955533
SHELF_GAIN_DB = 3.999843853973347
SHELF_QUALITY = 0.7071752369554196
SHELF_BAND_EXPONENT = 0.4996667741545416
HIGH_PASS_FREQUENCY_HZ = 38.13547087602444
HIGH_PASS_QUALITY = 0.5003270373238773
LOUDNESS_OFFSET_DB = -0.691
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
BLOCK_SECONDS = 0.4
HOP_SECONDS = 0.1
HOPS_PER_BLOCK = 4

DEFAULT_TARGET_LUFS = -16.0
DEFAULT_TRUE_PEAK_DB = -1.0
# note (gabrielclark3330): Median integrated loudness of ZONOS3-Small speech as the vocoder emits it, the stream's starting guess: 700 step 307900 and 280500 clips of the ZTTS3 sets had a median of -20.3 LUFS (5% to 95%: -33 to -16), measured 2026-12-22.
DEFAULT_PRIOR_LUFS = -20.5
# note (gabrielclark3330): Weight of the prior, in gated 100 ms blocks. On 240 step 307900 clips streamed in the engine's chunks, 2 blocks with the rise and fall limits below left the gain 0.90 dB from the clip's own gain on average (2.76 dB with the prior alone); 1, 4 and 8 blocks gave 1.13, 0.95 and 1.15 dB.
PRIOR_WEIGHT_BLOCKS = 2.0
# note (gabrielclark3330): Speech a stream's loudness estimate remembers; older blocks fade so a long stream follows a drift in level. With 30 s a 39 s step 307900 clip whose level rose 8 dB after 12 s played 3 dB over the target for its last 25 s; on the 240 calibration clips 10 s and 30 s were equal (0.88 and 0.90 dB from the clip's own gain).
MEMORY_SECONDS = 10.0
MAX_GAIN_DB = 24.0
MAX_GAIN_RISE_DB_PER_SECOND = 4.0
MAX_GAIN_FALL_DB_PER_SECOND = 8.0
# Hops of a chunk measured ahead of the gain applied to it.
PEEK_HOPS = 10
LOOKAHEAD_SECONDS = 0.003
LIMITER_RELEASE_DB_PER_SECOND = 40.0
OVERSAMPLING = 4
OVERSAMPLING_TAPS_PER_PHASE = 12
TARGET_LUFS_RANGE = (-40.0, -8.0)
TRUE_PEAK_DB_RANGE = (-12.0, 0.0)


@dataclass(frozen=True, kw_only=True)
class LoudnessOptions:
    """A request's loudness normalization: the loudness to reach and the true-peak ceiling."""

    target_lufs: float = DEFAULT_TARGET_LUFS
    true_peak_db: float = DEFAULT_TRUE_PEAK_DB

    def to_metadata(self) -> dict[str, float]:
        return {"target_lufs": self.target_lufs, "true_peak_db": self.true_peak_db}


def loudness_options(value: object, *, param: str) -> LoudnessOptions | None:
    """The option as a request gives it: absent or false is off, true is the defaults, an object may set target_lufs and true_peak_db."""
    if value is None or value is False:
        return None
    elif value is True:
        return LoudnessOptions()
    elif not isinstance(value, Mapping):
        raise ValueError(f"{param} must be true, false or an object")
    else:
        pass
    unknown_names = sorted(set(value) - {"target_lufs", "true_peak_db"})
    if unknown_names:
        raise ValueError(f"{param} has unknown fields: {', '.join(unknown_names)}")
    else:
        pass
    fields: dict[str, float] = {}
    for name, (low, high) in (
        ("target_lufs", TARGET_LUFS_RANGE),
        ("true_peak_db", TRUE_PEAK_DB_RANGE),
    ):
        number = value.get(name)
        if number is None:
            continue
        elif isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"{param}.{name} must be a number")
        elif not low <= number <= high:
            raise ValueError(f"{param}.{name} must be between {low} and {high}")
        else:
            fields[name] = float(number)
    return LoudnessOptions(**fields)


def k_weighting_sections(sample_rate_hz: int) -> np.ndarray:
    """The two K-weighting biquads as second-order sections [2, 6]."""
    shelf_tangent = np.tan(np.pi * SHELF_FREQUENCY_HZ / sample_rate_hz)
    shelf_gain = 10.0 ** (SHELF_GAIN_DB / 20.0)
    band_gain = shelf_gain**SHELF_BAND_EXPONENT
    shelf_norm = 1.0 + shelf_tangent / SHELF_QUALITY + shelf_tangent**2
    shelf = [
        (shelf_gain + band_gain * shelf_tangent / SHELF_QUALITY + shelf_tangent**2)
        / shelf_norm,
        2.0 * (shelf_tangent**2 - shelf_gain) / shelf_norm,
        (shelf_gain - band_gain * shelf_tangent / SHELF_QUALITY + shelf_tangent**2)
        / shelf_norm,
        1.0,
        2.0 * (shelf_tangent**2 - 1.0) / shelf_norm,
        (1.0 - shelf_tangent / SHELF_QUALITY + shelf_tangent**2) / shelf_norm,
    ]
    pass_tangent = np.tan(np.pi * HIGH_PASS_FREQUENCY_HZ / sample_rate_hz)
    pass_norm = 1.0 + pass_tangent / HIGH_PASS_QUALITY + pass_tangent**2
    high_pass = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (pass_tangent**2 - 1.0) / pass_norm,
        (1.0 - pass_tangent / HIGH_PASS_QUALITY + pass_tangent**2) / pass_norm,
    ]
    return np.array([shelf, high_pass], dtype=np.float64)


def lufs_of_power(mean_square: float) -> float:
    if mean_square <= 0.0:
        return -np.inf
    else:
        return LOUDNESS_OFFSET_DB + 10.0 * float(np.log10(mean_square))


def integrated_loudness_lufs(samples: np.ndarray, sample_rate_hz: int) -> float:
    """BS.1770 integrated loudness of a mono clip: 400 ms blocks every 100 ms, the absolute gate, then the relative gate. A clip shorter than one block is one block; -inf when nothing passes the absolute gate."""
    weighted = sosfilt(k_weighting_sections(sample_rate_hz), samples.astype(np.float64))
    hop_samples = round(HOP_SECONDS * sample_rate_hz)
    block_samples = hop_samples * HOPS_PER_BLOCK
    if weighted.size < block_samples:
        block_powers = np.array([np.mean(weighted**2)]) if weighted.size else np.array([])
    else:
        cumulative = np.concatenate([[0.0], np.cumsum(weighted**2)])
        starts = np.arange(0, weighted.size - block_samples + 1, hop_samples)
        block_powers = (cumulative[starts + block_samples] - cumulative[starts]) / block_samples
    absolute_threshold = 10.0 ** ((ABSOLUTE_GATE_LUFS - LOUDNESS_OFFSET_DB) / 10.0)
    block_powers = block_powers[block_powers > absolute_threshold]
    if block_powers.size == 0:
        return -np.inf
    else:
        pass
    relative_threshold = float(np.mean(block_powers)) * 10.0 ** (RELATIVE_GATE_LU / 10.0)
    return lufs_of_power(float(np.mean(block_powers[block_powers > relative_threshold])))


class StreamingLoudnessTracker:
    """A stream's running gated loudness and the gain, in dB per sample, that brings each chunk to the target.

    Blocks are the last 400 ms at each 100 ms hop. A block above the absolute gate joins the ungated mean; one also within 10 LU of that mean joins the gated mean, so pauses and whispered passages leave the gain alone. The estimate is the prior and the gated mean averaged in dB by their block counts.
    """

    def __init__(
        self,
        sample_rate_hz: int,
        *,
        target_lufs: float,
        prior_lufs: float = DEFAULT_PRIOR_LUFS,
        prior_weight_blocks: float = PRIOR_WEIGHT_BLOCKS,
        memory_seconds: float = MEMORY_SECONDS,
        max_gain_rise_db_per_second: float = MAX_GAIN_RISE_DB_PER_SECOND,
        max_gain_fall_db_per_second: float = MAX_GAIN_FALL_DB_PER_SECOND,
        peek_hops: int = PEEK_HOPS,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.target_lufs = target_lufs
        self.prior_lufs = prior_lufs
        self.prior_weight_blocks = prior_weight_blocks
        self.block_retention = float(np.exp(-HOP_SECONDS / memory_seconds))
        self.max_gain_rise_db_per_second = max_gain_rise_db_per_second
        self.max_gain_fall_db_per_second = max_gain_fall_db_per_second
        self.peek_hops = peek_hops
        self.sections = k_weighting_sections(sample_rate_hz)
        self.filter_state = np.zeros((2, 2), dtype=np.float64)
        self.hop_samples = round(HOP_SECONDS * sample_rate_hz)
        self.hop_energy = 0.0
        self.hop_fill_samples = 0
        self.recent_hop_powers: list[float] = []
        self.ungated_power_sum = 0.0
        self.ungated_block_count = 0.0
        self.gated_power_sum = 0.0
        self.gated_block_count = 0.0
        self.gain_db: float | None = None

    def blend_with_prior_lufs(self, power_sum: float, block_count: float) -> float:
        if block_count <= 0.0:
            return self.prior_lufs
        else:
            return (
                self.prior_weight_blocks * self.prior_lufs
                + block_count * lufs_of_power(power_sum / block_count)
            ) / (self.prior_weight_blocks + block_count)

    def estimate_lufs(self) -> float:
        return self.blend_with_prior_lufs(self.gated_power_sum, self.gated_block_count)

    def target_gain_db(self) -> float:
        return float(
            np.clip(self.target_lufs - self.estimate_lufs(), -MAX_GAIN_DB, MAX_GAIN_DB)
        )

    def add_hop(self, hop_power: float) -> None:
        self.recent_hop_powers = [*self.recent_hop_powers, hop_power][-HOPS_PER_BLOCK:]
        block_power = float(np.mean(self.recent_hop_powers))
        block_lufs = lufs_of_power(block_power)
        if block_lufs <= ABSOLUTE_GATE_LUFS:
            return
        else:
            pass
        self.ungated_power_sum = self.block_retention * self.ungated_power_sum + block_power
        self.ungated_block_count = self.block_retention * self.ungated_block_count + 1.0
        ungated_lufs = self.blend_with_prior_lufs(
            self.ungated_power_sum, self.ungated_block_count
        )
        if block_lufs > ungated_lufs + RELATIVE_GATE_LU:
            self.gated_power_sum = self.block_retention * self.gated_power_sum + block_power
            self.gated_block_count = self.block_retention * self.gated_block_count + 1.0
        else:
            pass

    def gain_curve_db(self, samples: np.ndarray) -> np.ndarray:
        """Measure the chunk, then lay its gain: each hop heads for the estimate up to peek_hops ahead within the chunk, no faster than the rise and fall limits; a stream's first chunk starts at its own estimate."""
        weighted, self.filter_state = sosfilt(self.sections, samples, zi=self.filter_state)
        cumulative = np.concatenate([[0.0], np.cumsum(weighted**2)])
        # Chunk positions where a hop ends, and the target gain once that hop is measured.
        hop_ends = np.arange(
            self.hop_samples - self.hop_fill_samples, samples.size + 1, self.hop_samples
        )
        targets_db: list[float] = []
        previous_end = 0
        for hop_end in hop_ends:
            self.hop_energy += cumulative[hop_end] - cumulative[previous_end]
            self.add_hop(self.hop_energy / self.hop_samples)
            self.hop_energy = 0.0
            targets_db.append(self.target_gain_db())
            previous_end = int(hop_end)
        self.hop_energy += cumulative[samples.size] - cumulative[previous_end]
        self.hop_fill_samples = samples.size - previous_end
        final_target_db = targets_db[-1] if targets_db else self.target_gain_db()
        if self.gain_db is None:
            self.gain_db = (
                targets_db[min(self.peek_hops, len(targets_db) - 1)]
                if targets_db
                else final_target_db
            )
        else:
            pass
        curve = np.empty(samples.size, dtype=np.float64)
        segment_start = 0
        segment_ends = [*hop_ends.tolist(), samples.size]
        for index, segment_end in enumerate(segment_ends):
            if segment_end == segment_start:
                continue
            elif index < len(targets_db):
                goal_db = targets_db[min(index + self.peek_hops, len(targets_db) - 1)]
            else:
                goal_db = final_target_db
            seconds = (segment_end - segment_start) / self.sample_rate_hz
            end_db = self.gain_db + float(
                np.clip(
                    goal_db - self.gain_db,
                    -self.max_gain_fall_db_per_second * seconds,
                    self.max_gain_rise_db_per_second * seconds,
                )
            )
            curve[segment_start:segment_end] = np.linspace(
                self.gain_db, end_db, segment_end - segment_start, endpoint=False
            )
            self.gain_db = end_db
            segment_start = segment_end
        return curve


class TruePeakLimiter:
    """A look-ahead limiter on the 4x oversampled peak: the reduction a peak needs is held from one look-ahead before it, reached on a linear ramp in dB, and released at a constant dB rate.

    Its output trails its input by delay_samples; flush returns that tail.
    """

    def __init__(
        self,
        sample_rate_hz: int,
        *,
        true_peak_db: float,
        lookahead_seconds: float = LOOKAHEAD_SECONDS,
        release_db_per_second: float = LIMITER_RELEASE_DB_PER_SECOND,
    ) -> None:
        self.ceiling = 10.0 ** (true_peak_db / 20.0)
        self.lookahead_samples = max(1, round(lookahead_seconds * sample_rate_hz))
        self.release_db_per_sample = release_db_per_second / sample_rate_hz
        prototype = OVERSAMPLING * firwin(
            OVERSAMPLING * OVERSAMPLING_TAPS_PER_PHASE,
            1.0 / OVERSAMPLING,
            window=("kaiser", 8.0),
        )
        self.phases = [prototype[phase::OVERSAMPLING] for phase in range(OVERSAMPLING)]
        self.phase_states = [
            np.zeros(OVERSAMPLING_TAPS_PER_PHASE - 1, dtype=np.float64)
            for _ in range(OVERSAMPLING)
        ]
        # The interpolated values at detector index m lie between input samples m - detector_delay_samples and the next one.
        self.detector_delay_samples = OVERSAMPLING_TAPS_PER_PHASE // 2
        self.delay_samples = self.detector_delay_samples + self.lookahead_samples
        self.input_tail = np.zeros(self.delay_samples, dtype=np.float64)
        self.release_db = 0.0
        self.reduction_tail_db = np.zeros(self.lookahead_samples + 1, dtype=np.float64)
        self.held_tail_db = np.zeros(self.lookahead_samples, dtype=np.float64)
        self.skipped_samples = 0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """The limited samples the input has pushed out so far: as many as the input, less the delay still being filled at the start of the stream."""
        if samples.size == 0:
            return samples
        else:
            pass
        delayed = np.concatenate([self.input_tail, samples])
        interpolated_peak = np.zeros(samples.size, dtype=np.float64)
        for phase_index, phase in enumerate(self.phases):
            interpolated, self.phase_states[phase_index] = lfilter(
                phase, 1.0, samples, zi=self.phase_states[phase_index]
            )
            np.maximum(interpolated_peak, np.abs(interpolated), out=interpolated_peak)
        # In the detector's timebase: the sample peak of input m - detector_delay_samples beside the interpolated peaks after it.
        peak = np.maximum(
            interpolated_peak,
            np.abs(delayed[self.lookahead_samples : self.lookahead_samples + samples.size]),
        )
        is_idle = (
            self.release_db == 0.0
            and not self.reduction_tail_db.any()
            and not self.held_tail_db.any()
        )
        if is_idle and float(peak.max()) <= self.ceiling:
            output = delayed[: samples.size]
        else:
            needed_db = 20.0 * np.log10(np.maximum(peak / self.ceiling, 1.0))
            # Constant-rate release: reduction[m] = max(needed[m], reduction[m - 1] - rate), as a running maximum of a tilted series.
            tilt = self.release_db_per_sample * np.arange(samples.size)
            tilted = needed_db + tilt
            tilted[0] = max(tilted[0], self.release_db - self.release_db_per_sample)
            reduction_db = np.maximum.accumulate(tilted) - tilt
            self.release_db = float(reduction_db[-1])
            # Hold each reduction over the look-ahead and one more sample, then average over the look-ahead: the ramp reaches the full reduction when the peak leaves the delay.
            history = np.concatenate([self.reduction_tail_db, reduction_db])
            window = self.lookahead_samples + 2
            held_db = maximum_filter1d(
                history, size=window, origin=(window - 1) // 2, mode="constant"
            )[self.reduction_tail_db.size :]
            self.reduction_tail_db = history[-self.reduction_tail_db.size :]
            held_history = np.concatenate([self.held_tail_db, held_db])
            cumulative = np.concatenate([[0.0], np.cumsum(held_history)])
            average_samples = self.lookahead_samples + 1
            smoothed_db = (
                cumulative[average_samples:] - cumulative[: -average_samples]
            ) / average_samples
            self.held_tail_db = held_history[-self.held_tail_db.size :]
            output = delayed[: samples.size] * 10.0 ** (-smoothed_db / 20.0)
        self.input_tail = delayed[samples.size :]
        # The delay line starts empty: its first delay_samples outputs are not audio.
        skip = min(self.delay_samples - self.skipped_samples, output.size)
        self.skipped_samples += skip
        return output[skip:]

    def flush(self) -> np.ndarray:
        """The audio still in the delay line, limited as if silence followed."""
        pending_samples = self.skipped_samples
        return self.process(np.zeros(self.delay_samples, dtype=np.float64))[
            -pending_samples:
        ] if pending_samples else np.zeros(0, dtype=np.float64)


class StreamingLoudnessNormalizer:
    """One stream's normalizer: chunks in, chunks out, the last call with is_final so the limiter's tail goes out."""

    def __init__(self, sample_rate_hz: int, options: LoudnessOptions) -> None:
        self.tracker = StreamingLoudnessTracker(
            sample_rate_hz, target_lufs=options.target_lufs
        )
        self.limiter = TruePeakLimiter(sample_rate_hz, true_peak_db=options.true_peak_db)

    def process(self, samples: np.ndarray, *, is_final: bool) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.float64).reshape(-1)
        gained = samples * 10.0 ** (self.tracker.gain_curve_db(samples) / 20.0)
        limited = self.limiter.process(gained)
        if is_final:
            limited = np.concatenate([limited, self.limiter.flush()])
        else:
            pass
        return limited.astype(np.float32)


def normalize_clip(
    samples: np.ndarray, sample_rate_hz: int, options: LoudnessOptions
) -> np.ndarray:
    """A whole clip at one gain, from its integrated loudness, then limited; a clip with nothing above the absolute gate is returned as it is."""
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    loudness_lufs = integrated_loudness_lufs(samples, sample_rate_hz)
    if not np.isfinite(loudness_lufs):
        return samples.astype(np.float32)
    else:
        pass
    gain_db = float(np.clip(options.target_lufs - loudness_lufs, -MAX_GAIN_DB, MAX_GAIN_DB))
    limiter = TruePeakLimiter(sample_rate_hz, true_peak_db=options.true_peak_db)
    limited = limiter.process(samples * 10.0 ** (gain_db / 20.0))
    return np.concatenate([limited, limiter.flush()]).astype(np.float32)
