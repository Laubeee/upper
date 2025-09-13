"""
Run Upper Benchmark with the specified model

Examples:
  - python -m upper.benchmark /path/to/data d2v /path/to/model.pt.tar True 0.6 0.4
  - python -m upper.benchmark /path/to/data crepe small False True 20 0.7 0.01
  - python -m upper.benchmark /path/to/data nmp True 0.3 0.3
"""

import os
import argparse
import logging
import time
import json
import re

import random
import numpy as np

from upper.tasks import NoisyUpperDataLoader, create_tasks, UpperTask, UpperModel

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("data_dir", type=str, help="Data directory. Should contain datasets")
    p.add_argument("model", type=str, help="continue training the provided model")
    p.add_argument("model_args", type=str, nargs="*", help="continue training the provided model")  # defaults to [] b.c. its not optional
    # p.add_argument("-T", "--task", type=str, action="append", help="task to run. If none provided, all tasks are run.")
    p.add_argument("-T", "--tasks", type=str, nargs="+", default=["all"], help="task to run. If none provided, all tasks are run.")
    p.add_argument("-v", "--verbose", action="store_true", help="display progress bars")
    p.add_argument("-N", "--noise_snr", type=float, default=-1, help="gaussian white noise SNR ratio")
    p.add_argument("-P", "--pitch_range", nargs=2, type=int, default=[0, 127], help="Optional range of MIDI pitches (min, max). Defaults to (0, 127).",)
    return(p.parse_args())


def jsonIndentLimit(data, indent, limit):
    """ helper function to limit json indents (e.g. keep list values on the same line) """
    jsonString = json.dumps(data, indent=indent)
    indent_str = " " * indent
    regexPattern = re.compile(f'\n({indent_str}){{{limit}}}(({indent_str})+|(?=(}}|])))')
    return regexPattern.sub('', jsonString)


def run(model: UpperModel, tasks: dict[str, UpperTask], json_name="", verbose=False):
    log.info(f"evaluating {len(tasks)} tasks: {list(tasks.keys())}")
    result_dict = {}
    for task_str in tasks:
        random.seed(666) # reset python random seed
        np.random.seed(666) # reset numpy random seed

        task = tasks[task_str]
        results, t = task.run_timed(model, verbose)
        print(f"{task_str}: ", task.stringify_results(results), f"| time: {t['wall']:.3f}s = {t['wall']/60:.1f}m (CPU: {t['cpu']:.3f}s)", flush=True)
        ts = task_str.lower()
        for r in results:
            result_dict[f"{ts}-{r}"] = f"{results[r]*100:.2f}"
        result_dict[f"{ts}-time"] = f"{t['wall']:.3f}"
    result_order = ["nsynth-Acc0.2","nsynth-Acc0.5","nsynth-time",
                    "nsynth_ll-Acc0.5@50ms","nsynth_ll-Acc0.5@100ms","nsynth_ll-Acc0.5@200ms","nsynth_ll-time",
                    "vocadito-OA0.2","vocadito-OA0.5","vocadito-RPA0.2","vocadito-RPA0.5","vocadito-time",
                    "vocadito_ll-Acc0.5@50ms","vocadito_ll-Acc0.5@100ms","vocadito_ll-Acc0.5@200ms","vocadito_ll-time",
                    "maestro-f1_OA0.2","maestro-f1_OA0.5","maestro-time",
                    "bach10-OA0.2","bach10-OA0.5","bach10-RPA0.2","bach10-RPA0.5","bach10-time",
                    "bach10poly-f1_OA0.2", "bach10poly-f1_OA0.5", "bach10poly-time",
                    "idmtbass-OA0.2", "idmtbass-OA0.5","idmtbass-RPA0.2","idmtbass-RPA0.5","idmtbass-time",
                    "guitarset-f1_OA0.2", "guitarset-f1_OA0.5", "guitarset-time"]
    scores = [float(result_dict[m]) if m in result_dict else 0 for m in result_order]
    print(",".join([s.split("-")[1] for s in result_order]))
    print(",".join(map(str, scores)), flush=True)
    
    additional_metrics_order = ["vocadito-voic_fa", "vocadito-voic_miss", "maestro-fa", "maestro-miss", 
                                "bach10-voic_fa", "bach10-voic_miss", "bach10poly-fa", "bach10poly-miss", 
                                "idmtbass-voic_fa", "idmtbass-voic_miss", "guitarset-fa", "guitarset-miss"]
    additional_metrics = [float(result_dict[m]) if m in result_dict else 0 for m in additional_metrics_order]
    print(",".join([m.split("-")[1] for m in additional_metrics_order]))
    print(",".join(map(str, additional_metrics)), flush=True)

    # report list results as JSON to allow advanced reporting
    if json_name:
        data = {}
        data['columns'] = result_order
        data['scores'] = scores
        data['scores_tab'] = "\t".join(map(str, scores))  # tabs are not JSON conform, but allow easy copy-paste into table sheets
        data['additional_metric_names'] = additional_metrics_order
        data['additional_metrics'] = additional_metrics
        with open(json_name, "w") as f:
            jsondata = jsonIndentLimit(data, 2, 1)
            f.write(jsondata.replace("\\t", "\t"))


def build_model_from_args(model, model_args):
    p2 = argparse.ArgumentParser()
    str2bool = lambda s: str(s).lower() in ["true", "t", "1", "yes", "y"]
    if model == "d2v":
        from upper.models.d2vft_model import UpperD2vFtModel
        p2.add_argument("model_path", type=str, help="path to model")  # required argument
        p2.add_argument("center", type=str2bool, nargs="?", default=True, help="threshold in activations for voiced frames")
        p2.add_argument("voiced_frame_threshold", type=float, nargs="?", default=0.1, help="threshold in activations for voiced frames")
        p2.add_argument("multipitch_peak_threshold", type=float, nargs="?", default=0.25, help="threshold in activations for voiced frames")
        methods = ["global", "l2_structured"]  # l1_structured, ...
        p2.add_argument("pruning_method", choices=methods, nargs="?", default="global", help=f"type of pruning: {', '.join(methods)}")
        p2.add_argument("pruning_amount", type=float, nargs="?", default=0, help="pruning amount")
        p2.add_argument("cpu", type=str2bool, nargs="?", default=False, help="enforce CPU inference")
        return UpperD2vFtModel(**vars(p2.parse_args(model_args)))
    if model == "d2v_onnx":
        from upper.models.d2vft_model import UpperD2vFtOnnxModel
        p2.add_argument("model_path", type=str, help="path to model")  # required argument
        p2.add_argument("center", type=str2bool, nargs="?", default=True, help="threshold in activations for voiced frames")
        p2.add_argument("voiced_frame_threshold", type=float, nargs="?", default=0.1, help="threshold in activations for voiced frames")
        p2.add_argument("multipitch_peak_threshold", type=float, nargs="?", default=0.25, help="threshold in activations for voiced frames")
        p2.add_argument("cpu", type=str2bool, nargs="?", default=False, help="enforce CPU inference")
        return UpperD2vFtOnnxModel(**vars(p2.parse_args(model_args)))
    if model == "crepe":
        from upper.models.crepe_model import UpperCrepeModel
        p2.add_argument("model_capacity", type=str, nargs="?", choices=["full", "large", "medium", "small", "tiny"], default="full", help="model capacity")
        p2.add_argument("viterbi", type=str2bool, nargs="?", default=False, help="viterbi decoding")
        p2.add_argument("center", type=str2bool, nargs="?", default=True, help="add padding such that the sample frames are centered around each time step")
        p2.add_argument("step_size_ms", type=int, nargs="?", default=10, help="hop size in ms")
        p2.add_argument("voiced_frame_threshold", type=float, nargs="?", default=0.66, help="threshold if a frame is voiced or not")
        p2.add_argument("multipitch_peak_threshold", type=float, nargs="?", default=0.1, help="threshold in activations for voiced frames")
        return UpperCrepeModel(**vars(p2.parse_args(model_args)))
    if model == "nmp" or model == "basic_pitch":
        from upper.models.basic_pitch_model import UpperBasicPitchModel
        p2.add_argument("center", type=str2bool, nargs="?", default=True, help="add padding such that the sample frames are centered around each time step")
        p2.add_argument("voiced_frame_threshold", type=float, nargs="?", default=0.3, help="threshold if a frame is voiced or not")
        p2.add_argument("multipitch_peak_threshold", type=float, nargs="?", default=0.3, help="threshold in activations for voiced frames")
        return UpperBasicPitchModel(**vars(p2.parse_args(model_args)))
    if model == "pyin":
        from upper.models.pyin_model import UpperPyinModel
        p2.add_argument("midi_range", type=lambda x: tuple([int(e) for e in x.split(',')]), nargs="?", default=(21,108), help="midi range as: min,max")
        p2.add_argument("frame_size", type=int, nargs="?", default=1024, help="frame size")
        p2.add_argument("sampling_rate", type=int, nargs="?", default=16000, help="sampling rate")
        return UpperPyinModel(**vars(p2.parse_args(model_args)))
    else:
        raise ValueError(f"unknown model {model}")


if __name__ == "__main__":  # python -m upper.benchmark [taskname1[,taskname2[,...]]]
    log = logging.getLogger("upper.benchmark")
    log.setLevel(logging.INFO)
    
    args = cmdline_args()
    log.info(args)

    model = build_model_from_args(args.model, args.model_args)
    # log.info(vars(model))

    tasks = create_tasks(args.data_dir, args.tasks, model.sampling_rate, args.pitch_range)
    # tasks = {"NSynthLL0.5-3.0": LowLatencyPitchTask(NSynthDataLoader(data_home + "/NSynth/nsynth-test/audio"), delays=[0.5, 1.0, 2.0, 3.0])}

    # noise injection
    if args.noise_snr >= 0.0:
        for t in tasks:
            tasks[t].dataloader = NoisyUpperDataLoader(tasks[t].dataloader, args.noise_snr)

    noise_str = "" if args.noise_snr < 0.0 else f"-SNR{args.noise_snr:.0f}"
    json_out = args.model_args[0].replace(".pt.tar", ".").rsplit(".", 1)[0] + f"-{'_'.join(args.tasks)}{noise_str}.json"
    if os.path.isfile(json_out):
        json_out.replace(".json", time.strftime("%Y-%m-%d_%H%M%S") + ".json")
    run(model, tasks, json_out, args.verbose)
