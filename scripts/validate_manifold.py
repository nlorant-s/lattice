import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path to allow importing lattice if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import cross_val_score, StratifiedKFold

import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM

def validate_manifold():
    print("Fetching PhysioNet Motor Imagery dataset...")
    # Subject 1, runs 4, 8, 12 (Motor imagery: left vs right fist)
    subject = 1
    runs = [4, 8, 12]
    
    # Fetch data
    files = eegbci.load_data(subject, runs)
    raws = [read_raw_edf(f, preload=True) for f in files]
    raw = concatenate_raws(raws)

    # Rename channels to standard 10-05 system if needed (PhysioNet uses standard names usually)
    eegbci.standardize(raw)
    
    # Set montage
    montage = mne.channels.make_standard_montage('standard_1005')
    raw.set_montage(montage)

    # Strip annotations to just get the events we want
    # T1 = Left Fist, T2 = Right Fist
    events, event_id_map = mne.events_from_annotations(raw)
    
    # Pick EEG channels
    picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False,
                           exclude='bads')

    # Epoching
    # Read epochs (train will be done only between 1 and 2s)
    # Testing will be done with a running classifier
    tmin, tmax = -1., 4.
    
    # Map annotations to event_ids we want
    # Standard PhysioNet: T0=Rest, T1=Left Fist, T2=Right Fist
    # We want Left Fist vs Right Fist
    if 'T1' in event_id_map and 'T2' in event_id_map:
        event_id = {'left_fist': event_id_map['T1'], 'right_fist': event_id_map['T2']}
    else:
        print("Could not find T1/T2 events. Available events:", event_id_map)
        return

    # Apply band-pass filter
    raw.filter(7., 30., fir_design='firwin', skip_by_annotation='edge')

    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        proj=True, picks=picks, baseline=None, preload=True)
    
    labels = epochs.events[:, -1]
    
    # Define a monte-carlo cross-validation generator (reduce variance):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # -------------------------------------------------------------------------
    # Riemannian Geometry Pipeline
    # -------------------------------------------------------------------------
    print("\nRunning Riemannian Geometry Pipeline...")
    
    # 1. Covariance Estimation (SCM)
    # 2. Tangent Space Projection
    # 3. Linear Discriminant Analysis
    
    # We use 'oas' or 'lw' for better covariance estimation in high dim
    cov_est = Covariances(estimator='oas')
    ts = TangentSpace()
    lda = LDA()
    
    clf = make_pipeline(cov_est, ts, lda)
    
    scores = cross_val_score(clf, epochs.get_data(), labels, cv=cv, n_jobs=1)
    
    print(f"Riemannian + LDA Accuracy: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")

    # -------------------------------------------------------------------------
    # Comparison with MDM (Minimum Distance to Mean) - Pure Riemannian
    # -------------------------------------------------------------------------
    mdm = make_pipeline(Covariances(estimator='oas'), MDM())
    scores_mdm = cross_val_score(mdm, epochs.get_data(), labels, cv=cv, n_jobs=1)
    print(f"MDM Accuracy: {np.mean(scores_mdm):.4f} (+/- {np.std(scores_mdm):.4f})")

if __name__ == "__main__":
    try:
        validate_manifold()
    except Exception as e:
        print(f"An error occurred: {e}")
