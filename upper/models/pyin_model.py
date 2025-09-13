import numpy as np
import librosa

from .base_model import UpperModel
from upper.utils import convert_hz2midi, weighted_max_counts

class UpperPyinModel(UpperModel):
    def __init__(s, midi_range=(21, 108), frame_size=1024, sampling_rate=16000, resolution=1/3, center=True, voiced_frame_threshold=0.2,
                 win_length=None, hop_length=None, n_thresholds=100, beta_param=(2,18), boltzmann_param=2, 
                 max_transition_rate=35.92, switch_prob=0.01, nonpeak_prob=0.01):
        s.fmin = librosa.midi_to_hz(midi_range[0])
        s.fmax = librosa.midi_to_hz(midi_range[1])
        s.frame_size = frame_size
        s.sampling_rate = sampling_rate
        s.resolution = resolution
        s.center = center
        s.voiced_frame_threshold = voiced_frame_threshold
        
        s.win_length = win_length
        s.hop_length = hop_length
        s.n_thresholds = n_thresholds
        s.beta_param = beta_param
        s.boltzmann_param = boltzmann_param
        s.max_transition_rate = max_transition_rate
        s.switch_prob = switch_prob
        s.nonpeak_prob = nonpeak_prob
    
    def preproc_audio(self, audio):
        if audio.dtype.name.startswith("int"):
            audio = audio / np.iinfo(audio.dtype).max  # normalize
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)  # cast to float32
        return audio
    
    def predict_frames(s, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ prediction task for frame-level pitch prediction
        samples: input audio samples
        sample_rate: sample rate of provided audio samples
        
        returns: times, estimated pitches (in midi unit) and confidences per frame
        """
        samples = s.preproc_audio(samples)
        fmax = min(sample_rate/2, s.fmax)  # consider nyq freq
        frequencies, voiced, voiced_prob = librosa.pyin(
            samples, fmin=s.fmin, fmax=fmax, sr=sample_rate, frame_length=s.frame_size,  resolution=s.resolution, 
            center=s.center, win_length=s.win_length, hop_length=s.hop_length, n_thresholds=s.n_thresholds,
            beta_parameters=s.beta_param, boltzmann_parameter=s.boltzmann_param,
            max_transition_rate=s.max_transition_rate, switch_prob=s.switch_prob, no_trough_prob=s.nonpeak_prob)  # fill_na=0
        # TODO: try fill_na=None which makes having always a best guess present..
        # TODO: consider voiced (binary flags) -> override voiced_proba?

        hop_s = ((s.frame_size // 4) if s.hop_length is None else s.hop_length) / sample_rate  # default hop is frame_size // 4
        times = (np.arange(frequencies.shape[-1]) * hop_s)  # not sure if this is correct..   + hop_s/2 only needed if cente=False?

        return times, convert_hz2midi(frequencies), voiced_prob
    
    def predict_scene(s, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for scene pitch prediction
        samples: input audio samples
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        # NOTE: simple weighted average
        # TODO: use low switch_prob / transition_rate for scene detections?
        times, pitches, confidences = s.predict_frames(samples, sample_rate)
        midi_rounded = np.round(pitches).astype(np.int32) #np.uint8
        pitch_max, conf_max = weighted_max_counts(midi_rounded, confidences)
        pitch_val = pitches[midi_rounded == pitch_max].mean()
        return pitch_val, conf_max
    
    def predict_low_latency(s, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        if not s.center:
            remainder = len(samples) % s.frame_size
            return s.predict_scene(np.pad(samples, (s.frame_size - remainder)), sample_rate)
        return s.predict_scene(samples, sample_rate)
