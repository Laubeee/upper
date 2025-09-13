import numpy as np

class UpperModel():
    """ Interface to be implemented for evaluation """
    
    def predict_frames(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ prediction task for frame-level pitch prediction
        samples: input audio samples
        sample_rate: sample rate of provided audio samples
        
        returns: times, estimated pitch (in midi unit) and confidences per frame
        """
        raise NotImplementedError("Model does not support frame predictions")
    
    def predict_frames_multipitch(self, samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """ prediction task for frame-level multipitch prediction
        samples: input audio samples
        sample_rate: sample rate of provided audio samples
        
        returns: times, estimated pitches (in midi unit) and confidences per frame
        """
        raise NotImplementedError("Model does not support multipitch frame predictions")
    
    def predict_scene(self, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for scene pitch prediction
        samples: input audio samples
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        raise NotImplementedError("Model does not support scene predictions")
    
    def predict_low_latency(self, samples: np.ndarray, sample_rate: float) -> tuple[float, float]:
        """ prediction task for low-latency setting
        samples: audio samples available for prediction. Might or might not 
            contain context samples from before the onset 
        sample_rate: sample rate of provided audio samples
        
        returns: estimated pitch (in midi unit) and confidence
        """
        raise NotImplementedError("Model does not support low-latency predictions")
