import numpy as np
import sys
import os

# Add parent directory to path to allow importing lattice
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import mne
from mne.datasets import eegbci
from lattice import LatticePipeline
from sklearn.metrics import accuracy_score
import warnings

# Suppress MNE and PyRiemann warnings for cleaner output
warnings.filterwarnings("ignore")
mne.set_log_level('ERROR')

def validate_subject(subject_id):
    print(f"\nProcessing Subject {subject_id}...")
    
    # Load Real and Imagined Motor Imagery runs (Left/Right Fist)
    # Runs 3, 7, 11: Real
    # Runs 4, 8, 12: Imagined
    runs = [3, 4, 7, 8, 11, 12]
    
    try:
        files = eegbci.load_data(subject_id, runs)
    except Exception as e:
        print(f"Failed to download data for Subject {subject_id}: {e}")
        return None

    raws = [mne.io.read_raw_edf(f, preload=True) for f in files]
    raw = mne.io.concatenate_raws(raws)
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage('standard_1005')
    raw.set_montage(montage)
    
    # Epoching
    events, event_id_map = mne.events_from_annotations(raw)
    
    # Select Motor Imagery Channels
    target_channels = ['C3', 'C4', 'Cz', 'FC3', 'FC4', 'CP3', 'CP4', 'Pz']
    available_channels = [ch for ch in target_channels if ch in raw.info['ch_names']]
    picks = mne.pick_channels(raw.info['ch_names'], available_channels)
    
    # Map Events
    # T0=Rest, T1=Left Fist, T2=Right Fist
    # We classify Rest vs Left Fist (or Left vs Right if we wanted)
    # Let's stick to Rest vs Left Fist for consistency with previous tests
    if 'T0' in event_id_map and 'T1' in event_id_map:
        target_event_ids = {'Rest': event_id_map['T0'], 'LeftFist': event_id_map['T1']}
    else:
        print("  Missing required events.")
        return None

    tmin, tmax = 0., 4.
    epochs = mne.Epochs(raw, events, event_id=target_event_ids, tmin=tmin, tmax=tmax, 
                        proj=True, picks=picks, baseline=None, preload=True)
    
    X = epochs.get_data()
    y = epochs.events[:, -1]
    
    # Binary Labels: 0=Rest, 1=LeftFist
    y_binary = np.zeros(len(y))
    y_binary[y == event_id_map['T1']] = 1
    
    # Train/Test Split (Chronological to simulate calibration -> usage)
    split = int(len(X) * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y_binary[:split], y_binary[split:]
    
    # Initialize Pipeline with Filter Bank
    bands = [(8, 12), (12, 30), (30, 45)]
    pipeline = LatticePipeline(bands=bands)
    
    # Set srate manually
    pipeline.ingestion.srate = raw.info['sfreq']
    
    # Train
    pipeline.train(X_train, y_train)
    
    # Test
    features = pipeline.processing.process(X_test, srate=pipeline.ingestion.srate)
    preds = pipeline.classifier.predict(features)
    acc = accuracy_score(y_test, preds)
    
    print(f"  Accuracy: {acc:.4f} ({len(X_train)} train, {len(X_test)} test samples)")
    return acc

def main():
    # Validate on first 5 subjects
    subjects = [1, 2, 3, 4, 5]
    accuracies = []
    
    print(f"Starting Large Scale Validation on {len(subjects)} subjects...")
    print("Configuration: FBRTS (Mu/Beta/Gamma) + LDA | Task: Rest vs Left Fist")
    
    for sub in subjects:
        acc = validate_subject(sub)
        if acc is not None:
            accuracies.append(acc)
            
    if accuracies:
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print("\n=== Validation Summary ===")
        print(f"Subjects: {len(accuracies)}")
        print(f"Mean Accuracy: {mean_acc:.4f}")
        print(f"Std Deviation: {std_acc:.4f}")
        print(f"Min: {np.min(accuracies):.4f} | Max: {np.max(accuracies):.4f}")
    else:
        print("No results obtained.")

if __name__ == "__main__":
    main()
