import warnings
import numpy as np
import torch.nn.utils.prune as prune

import onnxruntime
from transformers import Wav2Vec2Processor
from resampy import resample

from .base_model import UpperModel
from corepit.pitch_models import ModelTrainer, SimplifiedD2vModel, PitchModel, Data2VecFineTuning, MERTv0pFineTuning

class UpperD2vFtModel(UpperModel):
    """ data2vec-music finetuned model """

    def __init__(self, model_path, center=False, voiced_frame_threshold=0.66, multipitch_peak_threshold=0.25, 
                 pruning_method="global", pruning_amount=0, cpu=False):
        self.center = center
        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold
        self.model = ModelTrainer.load(model_path, cpu=cpu).model  # this dependency is ok (like crepe depends on crepe module)
        if hasattr(self.model, 'sampling_rate'):
            self.sampling_rate = self.model.sampling_rate
        else:
            self.sampling_rate = 16_000
            warnings.warn("No model sampling rate found, using default 16kHz", UserWarning)
        
        if pruning_amount:
            if pruning_amount < 0 or pruning_amount > 1.0:
                raise ValueError(f"invalid pruning amount: {pruning_amount}")
            
            layers_to_prune = [cl.conv for cl in self.model.model.feature_extractor.conv_layers] + \
                [self.model.model.feature_projection.projection] + \
                [l.conv for l in self.model.model.encoder.pos_conv_embed.layers] + \
                [self.model.downstream.linear_1, self.model.downstream.linear_2, self.model.downstream.linear_3]

            if pruning_method == "global":  # l1_unstructured
                parameters_to_prune = [(l, 'weight') for l in layers_to_prune]
                prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=pruning_amount)
                for layer in layers_to_prune:
                    prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization)
            elif pruning_method == "l2_structured":
                for layer in layers_to_prune:
                    prune.ln_structured(layer, name="weight", amount=pruning_amount, n=2, dim=0)  # prune 50% of L2 norm along dim0 (channels for conv2d)
                    prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization)
            else:
                raise NotImplementedError(f"pruning method {pruning_method} is not implemented")
            
        if isinstance(self.model, (Data2VecFineTuning, MERTv0pFineTuning)):
            SimplifiedD2vModel.convertD2v(self.model)
        self.model.eval()
    
    def predict_frames(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        activations = self.model.predict(samples, sample_rate, self.center).squeeze()  #  [[Batch], Time, Output] - will do resampling if needed   (remove batch dim)
        pitches = self.model.to_local_average_midi(activations)  # Note: will flatten batch and time - does not really work with batches > 1
        confidences = activations.max(axis=-1)
        times = self._get_times(pitches.shape[-1])
        return times, pitches, confidences
    
    def predict_frames_multipitch(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = self.model.predict(samples, sample_rate, self.center).squeeze()
        pitches, confidences = self.model.to_local_average_midi_multipitch(activations, peak_threshold=self.multipitch_peak_threshold)  # TODO: this threshold is somewhat MAESTRO-specific - find more general way?
        times = self._get_times(len(pitches))
        return times, pitches, confidences
        
    def predict_scene(self, samples, sr, center=True) -> tuple[float, float]:
        activations = self.model.predict(samples, sr, self.center and center).squeeze().mean(axis=-2)  # [[Batch], Output]   (remove batch dimension)
        pitch = self.model.to_local_average_midi(activations)  # Note: will flatten batch and time - does not really work with batches > 1
        confidence = activations.max(axis=-1)
        return pitch, confidence
    
    def predict_low_latency(self, samples: np.ndarray, sampling_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        # input_size = int(round(self.model.input_size / self.sampling_rate * sampling_rate))
        # hop_size = int(round(self.model.hop_size / self.sampling_rate * sampling_rate))
        # if self.center:
        #     samples = np.pad(samples, (0, input_size // 2))  # pad after to center last frame
        
        # if len(samples) < input_size:  # make at least input_size big
        #     to_pad = input_size - len(samples)
        # else:
        #     remainder = (len(samples) - input_size) % hop_size  # ensure full data is used (contained in last hop)
        #     to_pad = hop_size - remainder
        # return self.predict_scene(np.pad(samples, (to_pad, 0)), sampling_rate, center=False)

        # input_size = int(round(self.model.input_size / self.sampling_rate * sampling_rate))
        # return self.predict_scene(np.pad(samples, (0, input_size // 2)), sampling_rate)
                                  
        # if sampling_rate != self.sampling_rate:  # resample before padding ensure consistent results
        #     samples = resample(samples, sampling_rate, self.sampling_rate)  # default axis = -1
        # return self.predict_scene(np.pad(samples, (0, self.model.input_size // 2)), self.sampling_rate))

        if sampling_rate != self.sampling_rate:  # resample before padding ensure consistent results
            raise ValueError(f"expected a sample rate of {self.sampling_rate}, got {sampling_rate}")
        return self.predict_scene(np.pad(samples, (0, self.model.input_size // 2)), self.sampling_rate)
    
    def _get_times(self, length):
        hop_s = self.model.hop_size / self.sampling_rate  # 20 ms
        if self.center:
            return np.arange(0, length) * hop_s
        else:
            first_s = self.model.input_size / self.sampling_rate / 2  # 25/2 = 12.5 ms
            return np.arange(0, length) * hop_s + first_s


class OnnxModel(PitchModel):
    def __init__(self, model_path, cpu=False):
        providers = ["CPUExecutionProvider"] if cpu else \
            ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']  # OpenVINOExecutionProvider, DmlExecutionProvider, XnnpackExecutionProvider, DnnlExecutionProvider, QNNExecutionProvider, NnapiExecutionProvider, NvTensorRTRTXExecutionProvider
        super().__init__((9, 120), 5, None, 4, 400, 320)  # lblRange, outputsPerSemitone, device, neighbourhood, inputSize, hopSize
        self.processor = Wav2Vec2Processor.from_pretrained("facebook/data2vec-audio-base-960h")
        self.sampling_rate = self.processor.feature_extractor.sampling_rate
        self.ort_session = onnxruntime.InferenceSession(model_path, providers=providers)

        self.hide_notifications_dict = {}

    def preproc_inputs(self, audio, sr, center=False):
        # input format [B, S, [C]] = batch, sample, [channel]
        # preproc resample and make mono if needed
        if len(audio.shape) >= 2 and audio.shape[-1] <= 2:  # if the last dimension has size 1 or 2, we assume it to be channels
            audio = audio.mean(-1)  # convert stereo to mono
            if 2 not in self.hide_notifications_dict:
                print("mono: ", audio.shape, audio.dtype, audio.min(), audio.max())
                self.hide_notifications_dict[2] = True

        if sr != self.sampling_rate:
            audio = resample(audio, sr, self.sampling_rate)  # default axis = -1
            if sr not in self.hide_notifications_dict:
                print(f"NOTE: resampling from {sr} to {self.sampling_rate}")
                self.hide_notifications_dict[sr] = True
            sr = self.sampling_rate
        
        if center:
            audio = np.pad(audio, self.input_size // 2)

        inputs = self.processor(audio.astype(np.float64), sampling_rate=sr, return_tensors="np")
        return inputs

    def predict(self, audio, sr, center=False):
        ort_inputs = {self.ort_session.get_inputs()[0].name: self.preproc_inputs(audio, sr, center)['input_values']}
        ort_outs = self.ort_session.run(None, ort_inputs)
        return ort_outs[0]  # torch.sigmoid(outputs).numpy(force=True)


class UpperD2vFtOnnxModel(UpperD2vFtModel):
    """ data2vec-music finetuned model """

    def __init__(self, model_path, center=False, voiced_frame_threshold=0.66, multipitch_peak_threshold=0.25, cpu=False):
        self.center = center
        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold

        if model_path.endswith(".pt.tar"):
            print("converting model to onnx...")
            import torch
            model = ModelTrainer.load(model_path, cpu=True).model
            SimplifiedD2vModel.convertD2v(model)
            model_with_sigmoid = torch.nn.Sequential(model.model, torch.nn.Sigmoid())
            input = torch.zeros(1, model.input_size, dtype=torch.float32, device=model.device)
            model_path = model_path[:-6] + "onnx"
            torch.onnx.export(model_with_sigmoid, input, model_path, input_names=["input"], output_names=["out"],
                              dynamic_axes={"input": {0: "batch", 1: "samples"}, "out": {0: "batch", 1: "time_steps"}})  # dynamo=True, optimize=True -> ignores dynamic_axes in torch2.6
        self.model = OnnxModel(model_path, cpu)
        self.sampling_rate = self.model.sampling_rate
    
    def predict_frames(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        activations = self.model.predict(samples, sample_rate, self.center).squeeze()  #  [[Batch], Time, Output] - will do resampling if needed   (remove batch dim)
        pitches = self.model.to_local_average_midi(activations)  # Note: will flatten batch and time - does not really work with batches > 1
        confidences = activations.max(axis=-1)
        times = self._get_times(pitches.shape[-1])
        return times, pitches, confidences
    
    def predict_frames_multipitch(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = self.model.predict(samples, sample_rate, self.center).squeeze()
        pitches, confidences = self.model.to_local_average_midi_multipitch(activations, peak_threshold=self.multipitch_peak_threshold)  # TODO: this threshold is somewhat MAESTRO-specific - find more general way?
        times = self._get_times(len(pitches))
        return times, pitches, confidences
        
    def predict_scene(self, samples, sr, center=True) -> tuple[float, float]:
        activations = self.model.predict(samples, sr, self.center and center).squeeze().mean(axis=-2)  # [[Batch], Output]   (remove batch dimension)
        pitch = self.model.to_local_average_midi(activations)  # Note: will flatten batch and time - does not really work with batches > 1
        confidence = activations.max(axis=-1)
        return pitch, confidence
    
    def predict_low_latency(self, samples: np.ndarray, sampling_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        if sampling_rate != self.sampling_rate:  # resample before padding ensure consistent results
            raise ValueError(f"expected a sample rate of {self.sampling_rate}, got {sampling_rate}")
        return self.predict_scene(np.pad(samples, (0, self.model.input_size // 2)), self.sampling_rate)
    
    def _get_times(self, length):
        hop_s = self.model.hop_size / self.sampling_rate  # 20 ms
        if self.center:
            return np.arange(0, length) * hop_s
        else:
            first_s = self.model.input_size / self.sampling_rate / 2  # 25/2 = 12.5 ms
            return np.arange(0, length) * hop_s + first_s
