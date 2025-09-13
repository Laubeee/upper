# UPPER: Universal Pitch Performance Evaluation Reference Benchmark

This is the development repository for the UPPER benchmark and its baseline model.

### Get started

- Install requirements.txt
- Download datasets (an automated download script does not yet exist):
  - NSynth
  - Vocadito
  - MAESTRO
  - Bach10
  - IDMT-SMT-BASS-SINGLE-TRACKS
  - GuitarSet
- Prepare Datasets:
  - MAESTRO: to organize the dataset into train/validation/test folders with associated multipitch annotations, as well as resample it to mono (and if desired a custom sample-rate) use `maestro_resample`, e.g.: `python -m preproc.scripts.maestro_resample C:/projects/music_transcription/ --sampling_rate 16000 --resampler soxr_vhq`
  - (optional) to exclude resampling from the runtime measurement, as well as to eliminate any side effects from dataset pre-processing, we recommend organizing the datasets in a single .hdf5 file using `convert_to_hdf5.py`
- Get a model
  - Our model checkpoints: 
    - [d2v-lean+](https://drive.google.com/file/d/1rbKvVJsOALq4YvtXmltCTRXnK5Qafd1M)  (`True 0.6 0.4`)
    - [d2v-lean](https://drive.google.com/file/d/1ndYfG6w2tyyRt1RMBtMaWDGBp6txkUh2)  (`True 0.5 0.35`)
    - [d2v-retrain+](https://drive.google.com/file/d/1IcoMkYcH6pi9N6BreSKBYnYtq0OZyVrs)  (`True 0.6 0.35`)
    - [d2v-retrain](https://drive.google.com/file/d/1HbAioT38SrTIPHvhWHy0be20jPIKS_AR)  (`True 0.5 0.4`)
  - CREPE: `pip install crepe`
  - NMP: `pip install basic-pitch`
  - Custom: implement the benchmark interface (`/upper/models/base_model.py`)
- Run benchmark: `python -m upper.benchmark /path/to/data MODEL MODEL_ARGS [--tasks task_list] [-N snr_db] [-v]`
  - Our lean+ model config: `python -m upper.benchmark /path/to/data d2v /path/to/model.pt.tar True 0.6 0.4`
  - Our CREPE config: `python -m upper.benchmark /path/to/data crepe small False True 20 0.7 0.01` 
  - Our NMP config: `python -m upper.benchmark /path/to/data nmp True 0.3 0.3`
  