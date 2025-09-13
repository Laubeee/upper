import numpy as np
from resampy import resample

from basic_pitch.inference import Model, window_audio_file, unwrap_output
from basic_pitch.note_creation import model_frames_to_time
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.constants import AUDIO_SAMPLE_RATE, AUDIO_N_SAMPLES, FFT_HOP

# AUDIO_WINDOW_LENGTH = 2  # duration in seconds of training examples - original 1
# AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_WINDOW_LENGTH - FFT_HOP

from .base_model import UpperModel
from upper.utils import convert_hz2midi

from typing import Any, Dict, Iterable, Tuple
import numpy.typing as npt


class UpperBasicPitchModel(UpperModel):
    # INPUT_SIZE = 1024
    HOP_SIZE = FFT_HOP  # for CQT
    MODEL_SAMPLE_RATE = AUDIO_SAMPLE_RATE
    # fmin(ANNOTATIONS_BASE_FREQUENCY) = 27.5   bins_per_octave=36  bins = 303

    # TODO: consider both the frames probability and the contour (for finer grained pitch..)
    # TODO: use constrain_frequency (set all activations to 0 outside expected freq range)


    def __init__(self, center=True, voiced_frame_threshold=0.3, multipitch_peak_threshold=0.3):
        self.center = center
        self.sampling_rate = self.MODEL_SAMPLE_RATE
        self.prediction_local_avg_neighborhood = 1

        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold

        # taken from https://github.com/spotify/basic-pitch/blob/main/basic_pitch/constants.py#L56  seems to be shifted by 1 bin...
        # bins_per_semitone = 3
        # base_frequency = 27.5
        # n_semitones = 88
        # d = 2.0 ** (1.0 / (12 * bins_per_semitone))
        # freq_bins = base_frequency * d ** np.arange(bins_per_semitone * n_semitones)
        # self.output_midi_values = convert_hz2midi(freq_bins)   # 21, 21.333, 21.667, 22, 22.333,... = np.arange(21, 21+88, 1/3)
        self.output_midi_values = np.arange(21 - 1/3, 21+88 - 1/3, 1/3)

        self.nmp_model = Model(ICASSP_2022_MODEL_PATH)
            
    def _run_inference(self, samples: npt.NDArray[np.float32], sample_rate: int, model: Model) -> Dict[str, np.array]:
        """Run the model on the input audio path. Replacement for original file-reading code.

        Args:
            audio_path: The audio to run inference on.
            model: The loaded Model
        Returns:
        A dictionary with the notes, onsets and contours from model inference.
        """

        # overlap 30 frames
        n_overlapping_frames = 30
        overlap_len = n_overlapping_frames * FFT_HOP
        window_hop_size = AUDIO_N_SAMPLES - overlap_len

        output: Dict[str, Any] = {"note": [], "onset": [], "contour": []}
        for audio_windowed, _, audio_original_length in self._get_audio_input(samples, sample_rate, overlap_len, window_hop_size):
            for k, v in model.predict(audio_windowed).items():
                output[k].append(v)

        unwrapped_output = {
            k: unwrap_output(np.concatenate(output[k]), audio_original_length, n_overlapping_frames) for k in output
        }
        return unwrapped_output
    
    def _get_audio_input(
            self, samples: npt.NDArray[np.float32], sample_rate: int, overlap_len: int, window_hop_size: int,
        ) -> Iterable[Tuple[npt.NDArray[np.float32], Dict[str, float], int]]:
        """
        Replacement for original file-reading code
        Resample wav data (as mono), pad appropriately, and return as windowed signal, with window length = AUDIO_N_SAMPLES

        Returns:
            audio_windowed: tensor with shape (n_windows, AUDIO_N_SAMPLES, 1)
                audio windowed into fixed length chunks
            window_times: list of {'start':.., 'end':...} objects (times in seconds)
            audio_original_length: int
                length of original audio file, in frames, BEFORE padding.
        """
        assert overlap_len % 2 == 0, f"overlap_length must be even, got {overlap_len}"

        samples = samples.astype(np.float32)
        if samples.ndim == 2:
            samples = samples.mean(axis=-1)
        if sample_rate != self.sampling_rate:
            samples = resample(samples, sample_rate, self.sampling_rate)  # librosa.resample(samples, orig_sr=sample_rate, target_sr=self.sampling_rate)  # replacing file loading

        original_length = samples.shape[0]
        samples = np.concatenate([np.zeros((int(overlap_len / 2),), dtype=np.float32), samples])
        for window, window_time in window_audio_file(samples, window_hop_size):
            yield np.expand_dims(window, axis=0), window_time, original_length

    def _local_average(self, activation):
        """
        activations: raw activations ([n], OutputClasses)
        center_indices: scalar or array of scalars
        """
        center_indices = activation.argmax(axis=-1)
        starts = np.maximum(0, center_indices - self.prediction_local_avg_neighborhood)  # fmax
        ends = np.minimum(activation.shape[-1], center_indices + self.prediction_local_avg_neighborhood + 1)  # fmin
        
        r = np.arange(activation.shape[-1])  # Range array for the length of outputs
        mask = (r >= np.expand_dims(starts, -1)) & (r < np.expand_dims(ends, -1))  # Broadcasting magic to give us the mask of places
        masked_activations = activation * mask
        with np.errstate(divide='ignore',invalid='ignore'):
            lavg = np.sum(masked_activations * self.output_midi_values, axis=-1) / np.sum(masked_activations, axis=-1)
        if lavg.ndim == 0:
            return 0 if np.isnan(lavg) else lavg
        lavg[np.isnan(lavg)] = 0
        return lavg
    
        # start = np.maximum(0, peak_idx - 4)  # fmax
        # end = np.minimum(activations.shape[-1], peak_idx + 5)  # fmin
        # activation_range = activations[start:end]
        # _sum = np.sum(activation_range)
        # lavg = 0 if _sum == 0 else np.sum(activation_range * output_midi_values[start:end]) / _sum
        # return lavg
    
    def predict_frames(self, samples, sr):
        model_output = self._run_inference(samples, sr, self.nmp_model)
        times_s = model_frames_to_time(model_output['contour'].shape[0])
        # model_output['contour']  # (n, 264)  88*3
        # model_output['note']  # (n, 88)
        # midi_pitches = model_output['contour'].argmax(axis=1) / 3 + 21  # TODO: explore finer-grained local average
        midi_pitches = self._local_average(model_output['contour'])
        confidences = model_output['contour'].max(axis=1)
        return times_s, midi_pitches, confidences
    
    def predict_frames_multipitch(self, samples: np.ndarray, sr: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        model_output = self._run_inference(samples, sr, self.nmp_model)
        times_s = model_frames_to_time(model_output['contour'].shape[0])

        pitches, confidences = [], []
        for row in model_output['note']:
            indices = np.where(row > self.multipitch_peak_threshold)[0]  # .tolist()
            pitches.append(indices + 21)  # TODO: consider using the note array for thresholding but pick the value from contour
            confidences.append(row[indices])

        # might be faster but might also take some memory for constructing a large mask (~0.8G for a 40min file)
        # rows, cols = np.where(model_output['note'] > 0.3)
        # result = [[] for _ in range(model_output['note'].shape[0])]
        # for r, c in zip(rows, cols):
        #     result[r].append(c)
        # result[150]

        return times_s, pitches, confidences
    
    def predict_scene(self, samples, sr) -> tuple[float, float]:
        model_output = self._run_inference(samples, sr, self.nmp_model)

        scene_pitch_confidences = model_output['contour'].mean(axis=0)
        # midi = scene_pitch_confidences.argmax() / 3 + 21
        midi = self._local_average(scene_pitch_confidences)
        conf = scene_pitch_confidences.max()
        return midi, conf
    
    def predict_low_latency(s, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        # if not s.center:
        #     input_size = int(round(s.INPUT_SIZE / s.MODEL_SAMPLE_RATE * sample_rate))
        #     remainder = len(samples) % input_size
        #     return s.predict_scene(np.pad(samples, (input_size - remainder)), sample_rate)
        return s.predict_scene(samples, sample_rate)
