import argparse
import os
import sys

from upper.dataloaders import UpperDataLoader, Hdf5DataLoader, VocaditoDataLoader, NSynthDataLoader, MaestroDataLoader, Bach10DataLoader, IDMTDataLoader, GuitarSetDataLoader

# Define a dictionary to map dataset names to their respective dataloader classes and prefixes.
DATASET_MAP = {
    'vocadito': (VocaditoDataLoader, "vocadito", "Vocadito"),
    'bach10': (Bach10DataLoader, "Bach10_v1.1-main", "Bach10_v1.1"),
    'bach10poly': (lambda path: Bach10DataLoader(path, mono=False), "Bach10_v1.1-main", "Bach10poly_v1.1"),
    'idmt': (IDMTDataLoader, "IDMT-SMT-BASS-SINGLE-TRACKS", "IDMT-SMT-BASS-SINGLE-TRACKS_no_effects"),
    'guitarset': (GuitarSetDataLoader, "GuitarSet-V1.1", "GuitarSet-V1.1"),
    'nsynth': (NSynthDataLoader, "NSynth/nsynth-test/audio", "NSynth"),
    'maestro': (MaestroDataLoader, "MAESTRO/maestro-v3.0.0", "MAESTRO_v3.0.0"),
}


def parse_args():
    """
    Parses command-line arguments to determine the data path and dataset to convert.

    Returns:
        argparse.Namespace: An object containing the parsed arguments.
    """
    p = argparse.ArgumentParser(description='Convert a music dataset to HDF5 format.')
    p.add_argument('data_path', type=str, help='The base path where the dataset directories are located.')
    p.add_argument('dataset', type=str, choices=DATASET_MAP.keys(), help='The name of the dataset to convert.')
    p.add_argument('--target_sr', type=int, default=16000, help='The target sample rate for the converted audio. Defaults to 16000.')
    return p.parse_args()


def convert(data_path: str, dataloader: UpperDataLoader, prefix: str, target_sr: int):
    """
    Loads tracks from a dataloader and stores them as an HDF5 file.

    Args:
        dataloader (UpperDataLoader): The dataloader to use for loading tracks.
        prefix (str): The prefix for the output HDF5 filename.
        target_sr (int): The target sample rate for the converted audio.
    """
    tracks = dataloader.load_tracks()
    if not tracks:
        print("No tracks found to convert.")
        return
    print(f"Converting {len(tracks)} tracks with sample_rate {tracks[0].sample_rate}")

    Hdf5DataLoader.store_as_hdf5(tracks, os.path.join(data_path, f"{prefix}_{target_sr}.hdf5"), target_sr)


def main():
    """
    Example: python convert_to_hdf5.py /path/to/data/ vocadito --target_sr 22050
    """
    if len(sys.argv) < 3:
        ds = ", ".join(DATASET_MAP.keys())
        print("Usage: python convert_dataset.py <data_path> <dataset>. Supported datasets are: " + ds)
        sys.exit(1)

    args = parse_args()
    data_path = args.data_path
    dataset_name = args.dataset
    target_sr = args.target_sr
    
    if not os.path.isdir(data_path):
        print("Provided data path does not exist: " + data_path)
        sys.exit(1)

    # Get the DataLoader class and prefix from the map
    dataloader_class, dataset_subfolder, prefix = DATASET_MAP[dataset_name]
    dataloader = dataloader_class(os.path.join(data_path, dataset_subfolder))

    convert(data_path, dataloader, prefix, target_sr)


if __name__ == "__main__":
    main()
