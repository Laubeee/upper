import numpy as np
import scipy
from scipy.special import softmax
from resampy import resample

# pylint: disable=import-not-at-top
try:
    import soxr
except:
    soxr = None

midi2hz = lambda midi, ref_freq=440.0: 2**((midi - 69.0) / 12.0) * ref_freq
hz2midi = lambda hz, ref_freq=440.0: np.log2(hz / ref_freq) * 12.0 + 69.0


def convert_hz2midi(hz, ref_freq=440.0):
    """ converts frequencies to midi numbers
     converts 0 to nan and back to 0 avoid division by 0 """
    # if input is a nested list, call this function recursively
    if isinstance(hz, list) and isinstance(hz[0], list):
        return [
            []
            if len(hzlist) == 0
            else list(convert_hz2midi(np.array(hzlist), ref_freq))
            for hzlist in hz
        ]
    if hz.ndim == 0:
        return 0 if hz == 0 else hz2midi(hz, ref_freq)
    freq = hz.astype(np.float64)  # note: this creates a copy and hence prevents altering the original array
    freq[freq == 0] = np.nan
    midi = hz2midi(freq, ref_freq)
    midi[np.isnan(midi)] = 0
    return midi


# TODO: check whether to replace with mir_eval.multipitch.resample_multipitch(times, frequencies, target_times)
def resample_freqs(frequencies, times, times_new):  # taken from https://mirdata.readthedocs.io/en/stable/_modules/mirdata/annotations.html#F0Data.resample
    # fix zero transitions -> Fill in zero values with the last reported frequency to avoid erroneous values when resampling
    frequencies_held = np.array(frequencies)
    for n, frequency in enumerate(frequencies[1:]):
        if frequency == 0:
            frequencies_held[n + 1] = frequencies_held[n]
    # Linearly interpolate frequencies
    frequencies_resampled = scipy.interpolate.interp1d(times, frequencies_held, "linear", bounds_error=False, fill_value=0.0)(times_new)
    # Retain zeros
    frequency_mask = scipy.interpolate.interp1d(times, frequencies, "zero", bounds_error=False, fill_value=0)(times_new)
    frequencies_resampled *= frequency_mask != 0
    return frequencies_resampled


def weighted_max_counts(values, weights) -> tuple[float, float]:
    """ find value with the highest cumulated weights """
    weights[np.isnan(weights)] = 0
    value_weights = {k:0 for k in np.unique(values)}  # [value, cum_weight]
    for m,w in zip(values, weights):
        value_weights[m] += w
    weighted_max_count = max(value_weights, key=value_weights.get)
    confidence = max(softmax(list(value_weights.values())))
    return weighted_max_count, confidence


def resample_audio(audio, src_sr, target_sr, resampler):
    if src_sr == target_sr:
        return audio
    if resampler == "SOXR" and soxr is not None:
        q = resampler.split("_")[1] if "_" in resampler else "HQ"  # QQ, LQ, MQ, HQ, VHQ
        return soxr.resample(audio, src_sr, target_sr, q)
    else:
        return resample(audio, src_sr, target_sr)  # default axis = -1
