from typing import Union

import numpy as np
from scipy.stats import hmean
from tqdm import tqdm
import time
import logging

from intervaltree import IntervalTree
from mir_eval.multipitch import *

from upper.models.base_model import UpperModel
from upper.dataloaders import *
from upper.utils import resample_freqs


log = logging.getLogger("upper.tasks")
log.setLevel(logging.INFO)


class UpperTask():
    def run(self, model: UpperModel, show_progress=True) -> dict[str, float]:
        """ Runs the task """
        raise NotImplementedError("Generic class UpperTask does not support the run method")
    
    def run_timed(self, model: UpperModel, show_progress=True)-> dict[str, float]:
        wall_t0 = time.time()
        cpu_t0 = time.process_time()
        gpu_t = np.nan  # TODO: gpu time -> GPUtil? https://stackoverflow.com/questions/58291988/how-to-measure-both-cpu-and-gpu-time-taken-for-each-line-for-python-code
        results = self.run(model, show_progress)
        wall_t = time.time() - wall_t0
        cpu_t = time.process_time() - cpu_t0
        return results, {'wall': wall_t, 'cpu': cpu_t}
    
    @staticmethod
    def stringify_results(results: dict[str, float]):
        results = sorted([f"{k}: {results[k]*100:.2f}" for k in results])
        return ", ".join(results)


class UpperFramePitchTask(UpperTask):
    def __init__(self, dataloader: UpperDataLoader, pitch_tolerances=[0.2, 0.5]):
        self.dataloader = dataloader
        self.pitch_tolerances = pitch_tolerances

    def run(self, model: UpperModel, show_progress=True) -> dict[str, float]:
        """
        returns: Dictionary with Raw Pitch Accuracy (RPA) and Overall Accuracy (OA) for every pitch tolerance value
        """
        total_oa, total_rpa = 0, 0
        true_oa, true_rpa = [0]*len(self.pitch_tolerances), [0]*len(self.pitch_tolerances)  # init a 0 per pitch_tol
        voiced_true, voiced_false, total_voiced, total_unvoiced = 0,0,0,0
        for track in tqdm(self.dataloader.load_tracks(), disable=not show_progress, total=len(self.dataloader)):
            # dt = track.f0.times[1] - t1.f0.times[0]  # delta time
            # hop = int(round(dt / sr))
            
            times, pitches, confidences = model.predict_frames(track.audio_samples, track.sample_rate)

            lengths_align = len(times) == len(track.frame_times)
            if (not lengths_align) or (not np.all(np.abs(times - track.frame_times) < 1e-8)):  # not interpolating made it WORSE??
                if lengths_align:
                    log.info(f"resampled freqs. max diff: {np.abs(times-track.frame_times).max()}")
                # plt.plot(times, frequencies, "b.-")
                pitches = resample_freqs(pitches, times, track.frame_times)
                confidences = resample_freqs(confidences, times, track.frame_times)

            voiced_idx = track.frame_pitches > 0
            pitch_diffs = np.abs(pitches[voiced_idx] - track.frame_pitches[voiced_idx])
            for i, thresh in enumerate(self.pitch_tolerances):
                true_rpa[i] += np.sum(pitch_diffs < thresh)
            total_rpa += voiced_idx.sum()

            pitches[confidences < model.voiced_frame_threshold] = 0  # set frames with low confidence to 0
            pitch_diffs = np.abs(pitches - track.frame_pitches)
            for i, thresh in enumerate(self.pitch_tolerances):
                true_oa[i] += np.sum(pitch_diffs < thresh)
            total_oa += len(pitches)

            voiced_ref = track.frame_pitches > 0
            voiced_est = pitches > 0
            voiced_true += voiced_est[voiced_ref].astype(np.int32).sum()
            voiced_false += voiced_est[~voiced_ref].astype(np.int32).sum() 
            total_voiced += voiced_ref.astype(np.int32).sum()
            total_unvoiced += (~voiced_ref).astype(np.int32).sum()

        results = {}
        for i, thresh in enumerate(self.pitch_tolerances):
            results[f'RPA{round(thresh, 2)}'] = 0 if total_rpa == 0 else true_rpa[i] / total_rpa
            results[f'OA{round(thresh, 2)}'] = 0 if total_oa == 0 else true_oa[i] / total_oa
        voicing_recall = voiced_true / total_voiced  # percentage of voiced_ref that were correctly detected
        results['voic_miss'] = 1 - voicing_recall
        results['voic_fa'] = voiced_false / total_unvoiced  # percantage of unvoiced that were wrongly detected
        return results


class UpperFrameMultiPitchTask(UpperTask):
    def __init__(self, dataloader: UpperDataLoader, pitch_tolerances=[0.2, 0.5]):
        self.dataloader = dataloader
        self.pitch_tolerances = pitch_tolerances

    def run(self, model: UpperModel, show_progress=True) -> dict[str, float]:
        """
        returns: Dictionary with Raw Pitch Accuracy (RPA) and Overall Accuracy (OA) for every pitch tolerance value

        similar to mir_eval.multipitch.metrics (https://github.com/craffel/mir_eval/blob/4d52264c90ec6f69d5dcfa013eba98d1479ae7af/mir_eval/multipitch.py#L347)
        but works directly on midi input and only computes f1
        """
        total_ref, total_est = 0, 0
        tps = [0]*len(self.pitch_tolerances)  # init a 0 per pitch_tol
        e_miss, e_fa = 0, 0
        for track in tqdm(self.dataloader.load_tracks(), disable=not show_progress, total=len(self.dataloader)):
            times, pitches, confidences = model.predict_frames_multipitch(track.audio_samples, track.sample_rate)

            if track.frame_multipitches is not None:
                lengths_align = len(times) == len(track.frame_times)
                if (not lengths_align) or (not np.all(np.abs(times - track.frame_times) < 1e-8)):  # not interpolating made it WORSE??
                    if lengths_align:
                        log.info(f"resampled freqs. max diff: {np.abs(times - track.frame_times).max()}")
                    # plt.plot(times, frequencies, "b.-")
                    pitches = resample_multipitch(times, pitches, track.frame_times)
                    confidences = resample_multipitch(times, confidences, track.frame_times)
            elif track.notes is not None:
            # if track.frame_multipitches is None and track.notes is not None:
                itree = IntervalTree()
                for row in track.notes:
                    itree.addi(row[0], row[1], row[2])  # start, end, pitch  (use int(pitch) ?)
                track.frame_multipitches = [[interval.data for interval in itree[t]] for t in times]
            else:
                raise ValueError("Dataloader does not provide pitches for multi-pitch estimation")

            # taken from mir_eval.multipitch.metrics
            n_ref = compute_num_freqs(track.frame_multipitches)
            n_est = compute_num_freqs(pitches)
            for i, p_tol in enumerate(self.pitch_tolerances):
                tp = compute_num_true_positives(track.frame_multipitches, pitches, p_tol, chroma=False)
                tps[i] += tp.sum()
            
            # taken from mir_eval.multipitch.compute_err_score -> _sub, _miss, _fa, _tot = compute_err_score(tp, n_ref, n_est)
            e_miss_numerator = n_ref - n_est  # compute the max of (n_ref - n_est) and 0
            e_miss_numerator[e_miss_numerator < 0] = 0
            e_miss += e_miss_numerator.sum()  # Misses

            e_fa_numerator = n_est - n_ref  # compute the max of (n_est - n_ref) and 0
            e_fa_numerator[e_fa_numerator < 0] = 0
            e_fa += e_fa_numerator.sum()  # False alarms

            total_ref += n_ref.sum()
            total_est += n_est.sum()

        results = {}
        for i, p_tol in enumerate(self.pitch_tolerances):
            precision, recall, __acc = compute_accuracy(tps[i], np.array(total_ref), np.array(total_est))  # NOTE: resulting accuracy is invalid, as we pass the totals as single number instead of arrays with numbers per time step. This works for precision and recall, but not for accuracy.
            results[f'f1_OA{round(p_tol, 2)}'] = hmean([precision, recall])
        results['miss'] = e_miss / total_ref
        results['fa'] = e_fa / total_ref
        return results


class UpperScenePitchTask(UpperTask):
    def __init__(self, dataloader: UpperDataLoader, pitch_tolerances=[0.2, 0.5]):
        self.dataloader = dataloader
        self.pitch_tolerances = pitch_tolerances

    def run(self, model: UpperModel, show_progress=True) -> dict[str, float]:
        """
        returns: Dictionary with Accuracy score for every pitch tolerance value.
        """
        total = 0
        tp = [0]*len(self.pitch_tolerances)  # init a 0 per pitch_tol
        for track in tqdm(self.dataloader.load_tracks(), disable=not show_progress, total=len(self.dataloader)):
            pitch, confidence = model.predict_scene(track.audio_samples, track.sample_rate)

            pitch_diff = np.abs(pitch - track.scene_pitch)
            for i, thresh in enumerate(self.pitch_tolerances):
                tp[i] += int(pitch_diff < thresh)
            total += 1

        results = {}
        for i, thresh in enumerate(self.pitch_tolerances):
            results[f'Acc{round(thresh, 2)}'] = 0 if total == 0 else tp[i] / total
        return results


class LowLatencyPitchTask(UpperTask):
    def __init__(self, dataloader: UpperDataLoader, pitch_tolerances=[0.5], delays=[0.2, 0.1, 0.05]):
        self.dataloader = dataloader
        self.pitch_tolerances = pitch_tolerances
        self.delays = delays  # note that 1/16th at 300bpm = 50ms = 1/32 at 150bpm
    
    def run(self, model: UpperModel, show_progress=True) -> dict[str, float]:
        """
        returns: Dictionary with Accuracy score for every delay at every pitch tolerance value.
        """
        total = 0
        tp = np.zeros((len(self.pitch_tolerances), len(self.delays)), dtype=np.int32)  # init a 0 per pitch_tol and delay
        for track in tqdm(self.dataloader.load_tracks(), disable=not show_progress, total=len(self.dataloader)):
            audio = track.audio_samples
            if track.sample_rate != model.sampling_rate:  # resample before padding ensure consistent results
                audio = resample(audio, track.sample_rate, model.sampling_rate)  # default axis = -1
            for onset_s, offset_s, pitch_gt in track.notes:
                s0 = int(round(onset_s * model.sampling_rate))
                for i_d, delay in enumerate(self.delays):
                    delay_samples = int(round(delay * model.sampling_rate))
                    s1 = min(len(audio), s0 + delay_samples)
                    # NOTE: we don't batch these to simulate streaming setting
                    pitch_est, confidence = model.predict_low_latency(audio[s0:s1], model.sampling_rate)
                    pitch_diff = np.abs(pitch_gt - pitch_est)

                    for i_pt, thresh in enumerate(self.pitch_tolerances):
                        tp[i_pt, i_d] += int(pitch_diff < thresh)
                total += 1

        results = {}
        for i_d, delay in enumerate(self.delays):
            for i_pt, thresh in enumerate(self.pitch_tolerances):
                results[f'Acc{round(thresh, 2)}@{round(delay*1000)}ms'] = 0 if total == 0 else tp[i_pt, i_d] / total
        return results


def create_tasks(data_home="./data", tasks:Union[str, list[str]]="all", sr: int = 16000, pitch_range=(0,127)) -> dict[str, UpperTask]:
    """ Create tasks for benchmark.

    data_home: base-folder where the data is stored
    tasks: name of task(s) or 'all'
    """

    tasklist = [t.upper() for t in tasks]
    all = len(tasklist) == 0 or "ALL" in tasklist
    task_dict = {}
    if all or "VOCADITO" in tasklist:
        if os.path.isfile(data_home + f"/Vocadito_{sr}.hdf5"):
            task_dict['vocadito'] = UpperFramePitchTask(Hdf5DataLoader(data_home + f"/Vocadito_{sr}.hdf5"))
        else:
            task_dict['vocadito'] = UpperFramePitchTask(VocaditoDataLoader(data_home + "/vocadito"))
    if all or "VOCADITO_LL" in tasklist:
        if os.path.isfile(data_home + f"/Vocadito_{sr}.hdf5"):
            task_dict['vocadito_LL'] = LowLatencyPitchTask(Hdf5DataLoader(data_home + f"/Vocadito_{sr}.hdf5"))
        else:
            task_dict['vocadito_LL'] = LowLatencyPitchTask(VocaditoDataLoader(data_home + "/vocadito"))
    if all or "NSYNTH" in tasklist:
        if pitch_range[0] <= 9 and pitch_range[1] >= 120 and os.path.isfile(data_home + f"/NSynth_{sr}.hdf5"):
            task_dict['NSynth'] = UpperScenePitchTask(Hdf5DataLoader(data_home + f"/NSynth_{sr}.hdf5"))
        else:
            task_dict['NSynth'] = UpperScenePitchTask(NSynthDataLoader(data_home + "/NSynth/nsynth-test/audio", pitch_range))
    if all or "NSYNTH_LL" in tasklist:
        if pitch_range[0] <= 9 and pitch_range[1] >= 120 and os.path.isfile(data_home + f"/NSynth_{sr}.hdf5"):
            task_dict['NSynth_LL'] = LowLatencyPitchTask(Hdf5DataLoader(data_home + f"/NSynth_{sr}.hdf5"))
        else:
            task_dict['NSynth_LL'] = LowLatencyPitchTask(NSynthDataLoader(data_home + "/NSynth/nsynth-test/audio", pitch_range))
    if all or "MAESTRO" in tasklist:
        if os.path.isfile(data_home + f"/MAESTRO_v3.0.0_{sr}.hdf5"):
            task_dict['MAESTRO'] = UpperFrameMultiPitchTask(Hdf5DataLoader(data_home + f"/MAESTRO_v3.0.0_{sr}.hdf5"))
        else:
            task_dict['MAESTRO'] = UpperFrameMultiPitchTask(MaestroDataLoader(data_home + "/MAESTRO/maestro-v3.0.0", sr=sr))
    if all or "BACH10" in tasklist:
        if os.path.isfile(data_home + f"/Bach10_v1.1_{sr}.hdf5"):
            task_dict['Bach10'] = UpperFramePitchTask(Hdf5DataLoader(data_home + f"/Bach10_v1.1_{sr}.hdf5"))
        else:
            task_dict['Bach10'] = UpperFramePitchTask(Bach10DataLoader(data_home + "/Bach10_v1.1-main"))
    if all or "BACH10POLY" in tasklist:
        if os.path.isfile(data_home + f"/Bach10poly_v1.1_{sr}.hdf5"):
            task_dict['Bach10poly'] = UpperFrameMultiPitchTask(Hdf5DataLoader(data_home + f"/Bach10poly_v1.1_{sr}.hdf5"))
        else:
            task_dict['Bach10poly'] = UpperFrameMultiPitchTask(Bach10DataLoader(data_home + "/Bach10_v1.1-main", mono=False))
    if all or "IDMT_BASS" in tasklist:
        if os.path.isfile(data_home + f"/IDMT-SMT-BASS-SINGLE-TRACKS_no_effects_{sr}.hdf5"):
            task_dict['IDMTbass'] = UpperFramePitchTask(Hdf5DataLoader(data_home + f"/IDMT-SMT-BASS-SINGLE-TRACKS_no_effects_{sr}.hdf5"))
        else:
            task_dict['IDMTbass'] = UpperFramePitchTask(IDMTDataLoader(data_home + "/IDMT-SMT-BASS-SINGLE-TRACKS"))
    if all or "GUITARSET" in tasklist:
        if os.path.isfile(data_home + f"/GuitarSet-V1.1_{sr}.hdf5"):
            task_dict['GuitarSet'] = UpperFrameMultiPitchTask(Hdf5DataLoader(data_home + f"/GuitarSet-V1.1_{sr}.hdf5"))
        else:
            task_dict['GuitarSet'] = UpperFrameMultiPitchTask(GuitarSetDataLoader(data_home + "GuitarSet-V1.1"))

    # for quick, preliminary evaluation on MAESTRO
    if "MAESTRO_TINY" in tasklist:
        dl = MaestroDataLoader(data_home + "/MAESTRO/maestro-v3.0.0", sr=sr)
        
        dl.xy_tuples = dl.xy_tuples[:len(dl.xy_tuples)//20]  # limit to ~5% of data
        dl.len = 0
        for audio_filename, notes_data in dl.xy_tuples:
            duration = librosa.get_duration(path=os.path.join(dl.audio_dir, audio_filename))  # sr, audio = wavfile.read(os.path.join(audio_dir, audio_filename))
            dl.len += int(np.round(duration/dl.chunk_s))
        task_dict['MAESTRO'] = UpperFrameMultiPitchTask(dl)
    return task_dict
