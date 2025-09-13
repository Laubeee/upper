import os
import time
import argparse
import numpy as np
from scipy.io import wavfile
import pandas as pd
from resampy import resample
from preproc.utils import convert_samples_to_float32
from note_seq.midi_io import midi_file_to_note_sequence
from note_seq.sequences_lib import apply_sustain_control_changes

# pylint: disable=import-not-at-top
try:
    import soxr
except:
    soxr = None

# example: python -m preproc.scripts.maestro_resample C:/projects/music_transcription/ --sampling_rate 16000 --resampler soxr_vhq

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("base_dir", type=str, help="base directory")
    p.add_argument("--sampling_rate", type=int, default=16000, help="specify sampling rate")
    p.add_argument("--resampler", choices=["resampy", "soxr", "soxr_qq", "soxr_lq", "soxr_mq", "soxr_hq", "soxr_vhq"], default="resampy", help="resampler method")
    return(p.parse_args())

def main():
    args = cmdline_args()

    base_dir = os.path.abspath(args.base_dir)  # C:/projects/music_transcription
    base_path = os.path.join(base_dir, "data", "MAESTRO", "maestro-v3.0.0")
    base_path_target = os.path.join(base_dir, "data", "MAESTRO", f"maestro-v3.0.0-{args.sampling_rate}")
    os.makedirs(os.path.join(base_path_target, "train/"), exist_ok=True)
    os.makedirs(os.path.join(base_path_target, "validation/"), exist_ok=True)
    os.makedirs(os.path.join(base_path_target, "test/"), exist_ok=True)

    metadata = pd.read_csv(os.path.join(base_path, "maestro-v3.0.0.csv"))
    notes_oor_list = []

    # for i, row in metadata[metadata["split"].isin(["train"])].iterrows():
    for i, row in metadata.iterrows():
        # if row["split"] != "validation":
        #     continue
        
        print(f"{time.strftime('%H:%M:%S')}: processing {i}/{len(metadata)}")
        sr, audio = wavfile.read(os.path.join(base_path, row["audio_filename"]))
        audio = convert_samples_to_float32(audio)
        
        if len(audio.shape) == 2:
            audio = audio.mean(1)  # make mono
        
        if sr != args.sampling_rate:
            if args.resampler == "SOXR" and soxr is not None:
                q = args.resampler.split("_")[1] if "_" in args.resampler else "HQ"  # QQ, LQ, MQ, HQ, VHQ
                audio = soxr.resample(audio, sr, args.sampling_rate, q)
            else:
                audio = resample(audio, sr, args.sampling_rate)  # default axis = -1
            sr = args.sampling_rate
        
        target_path = os.path.join(base_path_target, row["split"], row["audio_filename"].split("/")[-1])
        wavfile.write(target_path, args.sampling_rate, audio)

        note_seq = midi_file_to_note_sequence(os.path.join(base_path, row["midi_filename"]))
        note_seq = apply_sustain_control_changes(note_seq)

        notes_oor = [n for n in note_seq.notes if n.pitch > 108 or n.pitch < 21]
        if len(notes_oor) > 0:
            notes_oor_list.append((i, notes_oor))
        
        notes_data = pd.DataFrame(
            [
                (note.pitch, note.velocity, note.start_time, note.end_time)
                for note in note_seq.notes
                if 21 <= note.pitch <= 108
            ],
            columns=["pitch", "velocity", "start_s", "end_s"],
        )
        notes_data.sort_values("start_s", inplace=True)
        notes_data.to_csv(target_path.replace(".wav", ".csv"), index=False)

    print("done. out-of-range:")
    for i, ns in notes_oor_list:
        print(i, [n.pitch for n in ns])

if __name__ == "__main__":
    t0 = time.time()
    main()
    t = time.time() - t0
    print(f"{t:.1f}s = {t/60:.1f}m")
