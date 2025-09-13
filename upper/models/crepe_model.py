import numpy as np
import crepe

from .base_model import UpperModel
from upper.utils import convert_hz2midi

def get_peaks(outputs, thresh):
    """ get peak of output array """
    # TODO: check if we can analytically decide threshold (look at percentile-drop curve or similar)
    indices = np.nonzero(outputs > thresh)[0]  # np.where(outputs > 0.1)[0]
    m, prev = -1, -1
    peak_indices = []
    for i in indices:
        if prev >= 0 and i - prev > 1:
            peak_indices.append(m)
            m = i
        elif outputs[i] > outputs[m]:
            m = i
        prev = i
    if m >= 0:
        peak_indices.append(m)
    return peak_indices  # , [outputs[i] for i in peak_indices]

def to_local_average_midi_multipitch(activation, output_midi_values, peak_threshold=0.1) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        find peaks and calculate the weighted average cents within `prediction_local_avg_neighborhood` outputs

        activations: raw activations ([Batch,Time], OutputClasses)
        returns: list of list of pitches and list of list of corresponding confidences
        """

        pitches_list = []
        confidences_list = []
        for act in activation.reshape((-1, activation.shape[-1])):
            pitches = []
            confidences = []
            for peak_idx in get_peaks(act, thresh=peak_threshold):  # TODO: tune threshold
                # NOTE: we only handle 1 dimensional case here, as we ensure 1D with the loop
                start = np.maximum(0, peak_idx - 4)  # fmax
                end = np.minimum(act.shape[-1], peak_idx + 5)  # fmin
                activation_range = act[start:end]
                _sum = np.sum(activation_range)
                lavg = 0 if _sum == 0 else np.sum(activation_range * output_midi_values[start:end]) / _sum
                # lavg[np.isnan(lavg)] = 0  # are there other cases handeled here?
                
                pitches.append(lavg)
                confidences.append(act[peak_idx])
            pitches_list.append(np.array(pitches))
            confidences_list.append(np.array(confidences))
        return pitches_list, confidences_list

class UpperCrepeModel(UpperModel):
    INPUT_SIZE = 1024
    MODEL_SAMPLE_RATE = 16000

    def __init__(self, model_capacity="full", viterbi=False, center=True, step_size_ms=10, voiced_frame_threshold=0.66, multipitch_peak_threshold=0.1):
        self.model_capacity = model_capacity
        self.viterbi = viterbi
        self.center = center
        self.step_size_ms = step_size_ms
        self.sampling_rate = self.MODEL_SAMPLE_RATE

        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold

        # self.label_range = (24, 95)
        # self.output_midi_values = ((np.arange(360) - 2) / 5) + self.label_range[0]  # 23.6 - 95.4
        self.output_midi_values = convert_hz2midi(10 * 2 ** ((np.linspace(0, 7180, 360) + 1997.3794084376191) / 1200))  # 23.46 - 95.26

        crepe.core.build_and_load_model(model_capacity)
    
    def predict_frames(s, samples, sr):
        t, freq, conf, act = crepe.predict(samples, sr, s.model_capacity, s.viterbi, s.center, s.step_size_ms, verbose=0)  # will do resampling if needed
        return t, convert_hz2midi(freq), conf
    
    def predict_frames_multipitch(s, samples: np.ndarray, sr: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activation = crepe.get_activation(samples, sr, s.model_capacity, s.center, s.step_size_ms, verbose=0)
        pitches, confidences = to_local_average_midi_multipitch(activation, s.output_midi_values, s.multipitch_peak_threshold)
        times = np.arange(len(pitches)) * s.step_size_ms / 1000.0  # properly handle times when center=False? see d2vft_model._get_times
        return times, pitches, confidences
    
    def predict_scene(s, samples, sr) -> tuple[float, float]:
        # NOTE: we take a different form of weighted average by averaging the raw activations over time
        activations = crepe.get_activation(samples, sr, s.model_capacity, s.center, s.step_size_ms, verbose=0)  # (T,360)
        if s.viterbi:
            cents = crepe.core.to_viterbi_cents(activations).mean()
        else:
            cents = crepe.core.to_local_average_cents(activations.mean(axis=0))  # (360,) -> ()
        frequency = 10 * 2 ** (cents / 1200)
        return convert_hz2midi(frequency), activations.max()
    
    def predict_low_latency(s, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        if not s.center:
            input_size = int(round(s.INPUT_SIZE / s.MODEL_SAMPLE_RATE * sample_rate))
            remainder = len(samples) % input_size
            return s.predict_scene(np.pad(samples, (input_size - remainder)), sample_rate)
        return s.predict_scene(samples, sample_rate)
