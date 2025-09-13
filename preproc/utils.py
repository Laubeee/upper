import numpy as np
from scipy.sparse import csr_matrix

def convert_samples_to_float32(audio : np.ndarray):
    if audio.dtype.name.startswith("int"):
        audio = audio / np.iinfo(audio.dtype).max  # normalize
    return audio.astype(np.float32)  # cast to float32
