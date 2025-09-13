from collections.abc import Generator, Iterable

import os
from typing import Union
import numpy as np
import logging

from scipy.io import wavfile, loadmat
import librosa
import pandas as pd
import h5py
from resampy import resample

from intervaltree import IntervalTree
import mirdata
import mirdata.core
import mirdata.annotations
from note_seq.midi_io import midi_file_to_note_sequence
from note_seq.sequences_lib import apply_sustain_control_changes

from audiomentations import AddGaussianSNR

from upper.utils import convert_hz2midi
from preproc.utils import convert_samples_to_float32


log = logging.getLogger("upper.dataloaders")
log.setLevel(logging.INFO)


class UpperTaskTrackData:
    audio_samples: np.ndarray
    sample_rate: float
    scene_pitch: Union[float, None]
    frame_pitches: Union[np.ndarray, None]
    frame_multipitches: Union[list[np.ndarray], None]
    frame_times: Union[np.ndarray, None]
    notes: Union[np.ndarray, None]

    """ Contains data and annotations belonging to one track (one audio file) """
    def __init__(self, audio_samples: np.ndarray, sample_rate: float,  
                 scene_pitch: Union[float, None] = None, 
                 frame_pitches: Union[np.ndarray, None] = None, 
                 frame_multipitches: Union[list[np.ndarray], None] = None,
                 frame_times: Union[np.ndarray, None] = None, 
                 notes: Union[np.ndarray, None] = None):
        self.audio_samples = audio_samples
        self.sample_rate = sample_rate
        self.scene_pitch = scene_pitch
        self.frame_pitches = frame_pitches
        self.frame_multipitches = frame_multipitches
        self.frame_times = frame_times
        self.notes = notes


class UpperDataLoader():
    def load_tracks(self) -> Union[list[UpperTaskTrackData], Generator[UpperTaskTrackData]]:
        """ loads the data and returns an UpperTaskData object """
        raise NotImplementedError("Generic class UpperDataLoader does not support the load method")


class NoisyUpperDataLoader(UpperDataLoader):
    def __init__(self, dataloader: UpperDataLoader, snr: float):
        self.dl = dataloader
        self.noisifier = AddGaussianSNR(min_snr_db=snr, max_snr_db=snr, p=1.0)
    
    def __len__(self):
        return len(self.dl)
    
    def load_tracks(self) -> Generator[UpperTaskTrackData]:
        for t in self.dl.load_tracks():
            noisy_audio = self.noisifier(t.audio_samples, t.sample_rate)
            yield UpperTaskTrackData(noisy_audio, t.sample_rate, t.scene_pitch, t.frame_pitches, t.frame_multipitches, t.frame_times, t.notes)


class Hdf5DataLoader(UpperDataLoader):
    def __init__(self, hdf5_path):
        self.hdf5_path = hdf5_path
        with h5py.File(self.hdf5_path, 'r') as f:
            self.len = len(f.keys())
    
    def __len__(self):
        return self.len
    
    def load_tracks(self) -> Generator[UpperTaskTrackData]:
        with h5py.File(self.hdf5_path, 'r') as f:
            for entry_key in f.keys():
            # for i in range(self.len):  # for restoring original order
            #     entry_key = f'audio_{i}'
                entry = f[entry_key]
                sr = entry['audio'].attrs['sample_rate']
                scene_pitch = entry['audio'].attrs['scene_pitch'] if 'scene_pitch' in entry['audio'].attrs else None
                values = [entry[k][:] if k in entry else None for k in ['frame_pitches', 'frame_times', 'notes']]
                frame_multipitches = None
                if 'frame_multipitches' in entry:
                    mpdset = entry['frame_multipitches']
                    frame_multipitches = [mpdset[i] for i in range(len(mpdset))]
                yield UpperTaskTrackData(entry['audio'][:], sr, scene_pitch, values[0], frame_multipitches, values[1], values[2])
    
    @staticmethod
    def store_as_hdf5(tracks: Iterable[UpperTaskTrackData], hdf5_path: str, resample_to: Union[float, None] = None):
        with h5py.File(hdf5_path, 'w') as f:
            for i, track in enumerate(tracks):
                entry = f.create_group(f'audio_{i}')
                if resample_to and resample_to != track.sample_rate:
                    track.audio_samples = resample(track.audio_samples, track.sample_rate, resample_to)
                    track.sample_rate = resample_to
                dset = entry.create_dataset('audio', data=track.audio_samples)
                dset.attrs['sample_rate'] = track.sample_rate
                if track.scene_pitch:
                    dset.attrs['scene_pitch'] = track.scene_pitch
                for k in ['frame_pitches', 'frame_times', 'notes']:
                    attr = getattr(track, k, None)
                    if attr is not None:
                        entry.create_dataset(k, data=attr)
                if track.frame_multipitches is not None:
                    dt = h5py.special_dtype(vlen=np.dtype('float32'))
                    mpdset = entry.create_dataset('frame_multipitches', (len(track.frame_multipitches),), dtype=dt)
                    for j, arr in enumerate(track.frame_multipitches):
                        mpdset[j] = arr


class MirDataLoader(UpperDataLoader):
    def __init__(self, dataset_name, data_home, validate=True, audio_attr="audio"):
        self.data: mirdata.core.Dataset = mirdata.initialize(dataset_name, data_home=data_home)
        self.audio_attr = audio_attr
        self.len = 0

        if not validate:
            return
        missing_files, invalid_files = self.data.validate(verbose=False)
        validation_success = True
        for k in missing_files:
            if len(missing_files[k]) > 0:
                validation_success = False
                log.warning(f"missing {len(missing_files[k])} '{k}'-files: {missing_files[k]}")
        for k in invalid_files:
            if len(invalid_files[k]) > 0:
                validation_success = False
                log.warning(f"invalid {len(invalid_files[k])} '{k}'-files (checksum mismatch): {invalid_files[k]}")
        if not validation_success:
            raise ValueError("Provided dataset differs from mirdata")
    
    def __len__(self):
        return self.len
    
    def load_tracks(self, idx=None) -> list[UpperTaskTrackData]:
        tracks = []
        for key, track in self.data.load_tracks().items():
            if idx is not None:
                if isinstance(idx, list):
                    if key not in idx:
                        continue
                elif key != idx:
                    continue
            samples, sr = getattr(track, self.audio_attr)
            scene_pitch = None  # TODO: assign correct attribute
            frame_pitches = None
            frame_multipitches = None
            frame_times = None
            
            f0 = getattr(track, "f0", None)
            if f0 is not None:
                frame_pitches = self._check_and_convert_freq(f0.frequencies, f0.frequency_unit)
                frame_times = self._check_and_convert_times(f0.times, f0.time_unit)
                
                # we assume pitch is 0 where voicing is 0 -> warn if this is violated
                if not np.all((frame_pitches == 0) == (track.f0.voicing == 0)):
                    log.warning("unvoiced frames != zero pitch - setting pitches to 0")
                    frame_pitches[track.f0.voicing == 0] = 0

            mf0 = getattr(track, "multif0", None)
            if mf0 is not None:
                frame_multipitches = self._check_and_convert_freq(mf0.frequency_list, mf0.frequency_unit)
                times = self._check_and_convert_times(mf0.times, mf0.time_unit)

                # we assume if both pitches and multipitches exist, that they have the same timing. print warning otherwise
                if frame_times is not None and not np.array_equal(times, frame_times):
                    log.warning("pitches and multipitches have different timings!")
                frame_times = times
            notes = self._get_notes(track)  # (N,3): onsets, offsets, pitch (midi)
            
            tracks.append(UpperTaskTrackData(samples, sr, scene_pitch, frame_pitches, frame_multipitches, frame_times, notes))
        self.len = len(tracks)
        return tracks
    
    def _check_and_convert_times(self, times, unit):
        if unit != "s":  # convert units if needed. current supported units are "s" and "ms"
            return mirdata.annotations.convert_time_units(times, unit, "s")
        return times
    
    def _check_and_convert_freq(self, pitches, unit):
        if unit == "hz":  # current units are "hz", "midi" and "note_name"
            return convert_hz2midi(pitches)  # avoids div by 0
        elif unit != "midi":
            return mirdata.annotations.convert_pitch_units(pitches, unit, "midi")  # NOTE: this does divide by 0, but overwrites the result (-inf) with 0
        # if track.f0.frequency_unit == "note_name":  # current units are "hz", "midi" and "note_name"
        #     librosa.note_to_hz(frame_pitches)
        return pitches
    
    def _get_notes(self, track):
        return None


class VocaditoDataLoader(MirDataLoader):
    def __init__(self, data_home, validate=True):
        super().__init__("vocadito", data_home, validate, "audio")
    
    def _get_notes(self, track):
        pitches = self._check_and_convert_freq(track.notes_a1.pitches, track.notes_a1.pitch_unit)
        intervals = self._check_and_convert_times(track.notes_a1.intervals, track.notes_a1.interval_unit)
        ok_indices = []
        for i, onset in enumerate(track.notes_a1.intervals[:,0]):
            min_diff = np.abs(track.notes_a2.intervals[:,0] - onset).min()
            if min_diff < 0.01:  # max 10ms deviation
                ok_indices.append(i)
        return np.hstack((intervals[ok_indices], pitches[ok_indices].reshape((-1, 1))))


class GuitarSetDataLoader(MirDataLoader):
    def __init__(self, data_home, validate=True):
        super().__init__("guitarset", data_home, validate, "audio_mic")
    
    def _get_notes(self, track):
        pitches = self._check_and_convert_freq(track.notes_all.pitches, track.notes_all.pitch_unit)
        intervals = self._check_and_convert_times(track.notes_all.intervals, track.notes_all.interval_unit)
        return np.hstack((intervals, pitches.reshape((-1, 1))))


class NSynthDataLoader(UpperDataLoader):
    def __init__(self, audio_dir, pitch_range=(0,127)):
        self.audio_dir = audio_dir
        self.pitch_range = pitch_range
        self.len = 0
    
    def __len__(self):
        return self.len

    def load_tracks(self) -> list[UpperTaskTrackData]:
        tracks = []
        for f in os.listdir(self.audio_dir):
            scene_pitch = int(f.split("-")[1])
            if not f.endswith(".wav") or scene_pitch < self.pitch_range[0] or scene_pitch > self.pitch_range[1]:
                continue  # skip any non-wav files
            sr, audio = wavfile.read(os.path.join(self.audio_dir, f))
            audio = convert_samples_to_float32(audio)
            frame_times = np.arange(0, audio.shape[0]/sr + 0.001, 0.01)  # np.arange(0, audio.shape[0]/sr*1000 + 1, 10)
            frame_pitches = np.repeat(scene_pitch, len(frame_times))  # notes are only held 3s but sustain typically causes pitch to remain audible 
            notes = np.array([[0.0, 3.0, scene_pitch]])  # (N,3): onsets, offsets, pitch (midi)
            tracks.append(UpperTaskTrackData(audio, sr, scene_pitch, frame_pitches, None, frame_times, notes))
        self.len = len(tracks)
        return tracks

class MaestroDataLoader(UpperDataLoader):
    audio_dir: str
    hop_s: float
    chunk_s: float  # audio chunk size (roughly)
    xy_tuples: tuple[str, np.ndarray]  # (audio path, notes_data)
    len: int

    def __init__(self, audio_dir, sr=16000, split="test", hop_s=0.01, chunk_s=30.0):
        self.audio_dir = audio_dir + f"-{sr}/{split}" if os.path.isdir(audio_dir + f"-{sr}") else audio_dir
        print(f"using folder {self.audio_dir} for sr={sr}")
        self.hop_s = hop_s  # time step between pitch annotations - for evaluation the default should be used
        self.chunk_s = chunk_s  # test also arbitrary mid-file cuts

        if self.audio_dir.endswith(split):
            self.xy_tuples = []
            for file in [f for f in os.listdir(self.audio_dir) if f.endswith(".wav")]:
            # for p in [f for f in os.listdir(self.audio_dir) if f.endswith(".wav") and 'MIDI-UNPROCESSED_01-03_R1_2014_MID--AUDIO' in f]:
                csv_path = os.path.join(self.audio_dir, file.replace(".wav", ".csv"))
                targets = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(2,3,0))  # rearrange (pitch, velocity, start, end) -> (start, end pitch)
                self.xy_tuples.append((file, targets))
        else:
            def _midi_to_notes(midi_file):
                note_seq = midi_file_to_note_sequence(os.path.join(self.audio_dir, midi_file))
                note_seq = apply_sustain_control_changes(note_seq)
                # notes_data = pd.DataFrame(  # Start time and end time are in s
                #     [(note.start_time, note.end_time, note.pitch) for note in note_seq.notes],  # if 21 <= note.pitch <= 108
                #     columns=["start", "end", "pitch"],  # "velocity" = note.velocity
                # )
                # notes_data.sort_values("start", inplace=True)
                notes_data = np.array([(note.start_time, note.end_time, note.pitch) for note in note_seq.notes])  # Start and end time are in s, pitch in midi
                notes_data = notes_data[notes_data[:,0].argsort()]  # np.array(sorted(notes_data, key=lambda row: row[0]))
                return notes_data
            
            md = pd.read_csv(os.path.join(self.audio_dir, "maestro-v3.0.0.csv"))
            md = md[md["split"] == split]
            # md = md[md["audio_filename"].str.contains('MIDI-UNPROCESSED_01-03_R1_2014_MID--AUDIO')]
            self.xy_tuples = [(row["audio_filename"], _midi_to_notes(row["midi_filename"])) for i, row in md.iterrows()]

        # self.len = int(sum([data[:,1].max() // chunk_s for data in [y for x,y in self.xy_tuples]]))  # NOTE: this is an estimate as we would need to read all audio files to get the correct length
        self.len = 0
        for audio_filename, notes_data in self.xy_tuples:
            duration = librosa.get_duration(path=os.path.join(self.audio_dir, audio_filename))  # sr, audio = wavfile.read(os.path.join(audio_dir, audio_filename))
            self.len += int(np.round(duration/chunk_s))
        

    def __len__(self):
        return self.len  # len(self.xy_tuples)
    
    def load_tracks(self) -> Generator[UpperTaskTrackData]:
        for audio_filename, notes_data in self.xy_tuples:
            sr, audio = wavfile.read(os.path.join(self.audio_dir, audio_filename))

            itree = IntervalTree()
            # IntervalTree.from_tuples([(row["start"], row["end"], row["pitch"]) for i,row in notes.iterrows()])
            for row in notes_data:
                itree.addi(row[0], row[1], row[2])  # start, end, pitch  (use int(pitch) ?)

            n_chunks = max(1, int(round(audio.shape[0] / sr / self.chunk_s)))
            n_samples = int(np.ceil(len(audio) / n_chunks))
            dt = n_samples / sr + self.hop_s - 1
            for j in range(n_chunks):
                audio_chunk = audio[j*n_samples:(j+1)*n_samples]
                t_start = j*n_samples / sr
                times = np.arange(t_start, t_start + dt, self.hop_s)
            
                # onehots = np.eye(88, dtype=np.int32)
                # multi_onehot = lambda l: onehots[l].sum(axis=0)  # numpy one_hot version
                # labels = [multi_onehot([interval.data - 21 for interval in itree[t]]) for t in timestamps]  # convert to 0-87 one-hot vectors
                multipitches = [np.array([interval.data for interval in itree[t]]) for t in times]
                yield UpperTaskTrackData(audio_chunk, sr, None, None, multipitches, times - t_start, notes_data)  # lazy loading
            # else:  # if not self.hop_s:
            #     yield UpperTaskTrackData(audio, sr, None, None, None, None, notes_data)  # lazy loading


class Bach10DataLoader(UpperDataLoader):
    def __init__(self, dir, mono=True, read_notes=False):
        self.dir = dir
        self.len = 0
        self.mono = mono
        self.read_notes = read_notes
    
    def __len__(self):
        return self.len
    
    def load_tracks(self) -> list[UpperTaskTrackData]:
        tracks = []

        wavs = {"-bassoon.wav": [], "-clarinet.wav": [], "-saxphone.wav": [], "-violin.wav": [], ".wav": [] }
        gtf0 = {"-bassoon.wav": [], "-clarinet.wav": [], "-saxphone.wav": [], "-violin.wav": [], ".wav": [] }
        gtf0_order = ["-violin.wav", "-clarinet.wav", "-saxphone.wav", "-bassoon.wav"]  # Violin, Clarinet, Saxophone and Bassoon
        gtnotes = {"-bassoon.wav": [], "-clarinet.wav": [], "-saxphone.wav": [], "-violin.wav": [], ".wav": [] }
        # NOTE: "For each frame of the mixture signal, if its RMS value was less than 0.075, then the frame was thought of unvoiced and no ground-pitch of any individual part was detected"
        #       This is a bit strange, it means either all or none of the instruments play...
        for root, dirs, files in os.walk(self.dir):
            for file in files:
                if file.endswith("-GTF0s.mat"):
                    mat = loadmat(os.path.join(root, file))['GTF0s']  # row = instrument, col = f0 at frame c
                    times = np.arange(0.023, 0.022+mat.shape[1]*0.01, 0.01)  #  np.linspace(23, 13+mat.shape[1]*10, mat.shape[1])
                    if self.mono:
                        for i, k in enumerate(gtf0_order):
                            gtf0[k].append((mat[i], times))
                    else:
                        gtf0[".wav"].append((mat.T, times))

                elif file.endswith("-GTNotes.mat"):
                    if self.read_notes:
                        mat = loadmat(os.path.join(root, file))['GTNotes'].squeeze()
                        
                        notes_poly = []
                        for i, k in enumerate(gtf0_order):
                            notes = []
                            for note_array in mat[i].squeeze():
                                onset = 0.023 + note_array[0,0] * 0.01
                                offset = 0.023 + note_array[0,-1] * 0.01
                                pitch = np.mean(note_array[1])
                                notes.append((onset, offset, pitch))
                            notes = np.array(notes)
                            if self.mono:
                                notes = notes[notes[:,0].argsort()]  # sort by onset
                                gtnotes[k].append(notes)
                            else:
                                notes_poly.append(notes)
                        if not self.mono and len(notes_poly) > 0:
                            notes = np.concatenate(notes_poly)
                            notes = notes[notes[:,0].argsort()]  # sort by onset
                            gtnotes[".wav"].append(notes)

                elif file.endswith(".wav"):  # if file.endswith(("bassoon.wav", "clarinet.wav", "saxphone.wav", "violin.wav")):
                    instrument_key = ".wav"
                    for e in wavs.keys():
                        if file.endswith(e):
                            instrument_key = e
                            break
                    if (self.mono and instrument_key != ".wav") or ((not self.mono) and instrument_key == ".wav"):
                        sr, audio = wavfile.read(os.path.join(root, file))
                        wavs[instrument_key].append((audio, sr))
                            
        if self.mono:
            for k in gtf0_order:
                for i in range(len(wavs[k])):  # for (audio, sr), (f0, times) in zip(wavs[k], gtf0[k]):
                    audio, sr = wavs[k][i]
                    f0, times = gtf0[k][i]
                    notes = gtnotes[k][i] if self.read_notes else None
                    tracks.append(UpperTaskTrackData(audio, sr, None, f0, None, times, notes))
        else:
            k = ".wav"
            for i in range(len(wavs[k])):  #for (audio, sr), (multif0, times) in zip(wavs[".wav"], gtf0[".wav"]):
                audio, sr = wavs[k][i]
                multif0, times = gtf0[k][i]
                notes = gtnotes[k][i] if self.read_notes else None
                tracks.append(UpperTaskTrackData(audio, sr, None, None, multif0, times, notes))
        self.len = len(tracks)
        return tracks


class IDMTDataLoader(UpperDataLoader):
    def __init__(self, dir, mask_notes_with_effects=True, noise_extraction_n_fft=4096):
        self.dir = dir
        self.mask_notes_with_effects = mask_notes_with_effects
        self.noise_extraction_n_fft = noise_extraction_n_fft
        self.len = 0
        self.rng = np.random.default_rng(666)
    
    def __len__(self):
        return self.len

    def load_tracks(self) -> list[UpperTaskTrackData]:
        tracks = []
        audio_dir = os.path.join(self.dir, "audio")
        for f in os.listdir(audio_dir):
            if not f.endswith(".wav"):
                continue

            sr, audio = wavfile.read(os.path.join(audio_dir, f))
            audio = convert_samples_to_float32(audio)
            fn = os.path.join(self.dir, "misc", "notes_csv", f[:-4] + "_note_parameters.csv")
            # onset (s), offset (s), MIDI pitch, string number (1=E, 2=A, 3=D, 4=G), fret number (0=open string), plucking style, expression style, modulation (bend/slide) frequency (in Hz), modulation (bend/slide) range (in cent)
            note_data = np.genfromtxt(fn, delimiter=",", usecols=(0,1,2,7,8))
            
            if self.mask_notes_with_effects:
                noise_audio = self._get_noise_from_audio(audio)
            
            dt = 0.01  # 10ms
            times = np.arange(0, audio.shape[0] / sr + 0.001, dt)
            f0 = np.zeros(times.shape[0])
            for onset, offset, pitch, modulation_hz, modulation_cent in note_data:
                if self.mask_notes_with_effects and modulation_cent != 0:  # zero-out audio and skip pitch writing as we cannot reliably estimate how the modulation affects the pitch
                    start = int(np.rint(onset * sr))
                    end = min(int(np.rint(offset * sr)), len(audio))
                    fade_duration = min(int(np.rint(sr / 500)), (end - start) // 2)  # 2ms or half note duration
                    fade_curve = np.linspace(0.0, 1.0, fade_duration)
                    fade = np.hstack((fade_curve[::-1], np.zeros(end - start - fade_duration*2), fade_curve))
                    audio[start:end] = audio[start:end] * fade + noise_audio[start:end] * (1.0 - fade)  # crossfade
                    continue
                start = int(np.rint(onset / dt))
                end = int(np.rint(offset / dt))
                if f0[start] != 0:
                    print(f"file {f} has overlapping pitches at {onset}s")
                f0[start:end] = pitch
            
            if self.mask_notes_with_effects:  # remove zeroed notes
                note_data = note_data[np.where(note_data[:,4] == 0)]
            
            tracks.append(UpperTaskTrackData(audio, sr, None, f0, None, times, note_data[:, 0:3]))
        self.len = len(tracks)
        return tracks
    
    def _get_noise_from_audio(self, audio):
        # extract noise: use ifft of min of each bin, hence only keeping noise, then crossfade signals where needed
        stft = librosa.stft(audio, n_fft=self.noise_extraction_n_fft)
        magnitude, phase = librosa.magphase(stft)
        # mad = stats.median_abs_deviation(magnitude, axis=1) * 1.4826  # multiply by 1.4826 to get its expected value towards the expected value of stddev
        loc = np.min(magnitude, axis=1)
        noise_mag = self.rng.normal(loc=loc, scale=loc, size=(magnitude.shape[1]+1, magnitude.shape[0])).T  # +1 ensures noise track is longer
        noise_mag[noise_mag < 0] = 0  # clip negative values
        # noise_stft = noise_mag * np.exp(1j * phase)  # preserve phase -- kind of creates pitched artefacts
        noise_audio = librosa.istft(noise_mag, n_fft=self.noise_extraction_n_fft)

        # multiply noise by mean ratio of median and min to get somewhat close to the original noise level
        mag_log = np.log10(magnitude + 1)
        noise_audio *= np.mean(np.median(mag_log, axis=1) / (np.min(mag_log, axis=1) + 1e-8))
        return noise_audio
