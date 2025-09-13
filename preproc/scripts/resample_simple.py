import os
import numpy as np
from resampy import resample
from scipy.io import wavfile

RESAMPLE_RATE = 16_000

p_src = "C:/projects/music_transcription/augmentation_data/ESC-50-master/audio/"
p_dst = "C:/projects/music_transcription/augmentation_data/ESC-50-16000/audio/"

def resample_recursively(p_src, p_dst):
    os.makedirs(p_dst, exist_ok=True)
    for f in os.listdir(p_src):
        if os.path.isdir(p_src + f):
            resample_recursively(p_src + f + "/", p_dst + f + "/")
        elif f.endswith(".wav"):
            sr, audio = wavfile.read(p_src + f)
            # print(f, sr, audio.shape)
            audio = resample(audio, sr, RESAMPLE_RATE, axis=0)
            wavfile.write(p_dst + f, RESAMPLE_RATE, audio)

# def check_lens(p_src, p_dst):
#     for f in os.listdir(p_src):
#         if os.path.isdir(p_src + f):
#             check_lens(p_src + f + "/", p_dst + f + "/")
#         elif f.endswith(".wav"):
#             sr, audio = wavfile.read(p_src + f)
#             sr2, audio2 = wavfile.read(p_dst + f)
#             if len(audio) == len(audio2):
#                 print(f, sr, audio.shape)


resample_recursively(p_src, p_dst)
