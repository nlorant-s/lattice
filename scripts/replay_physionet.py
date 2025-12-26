import time
import numpy as np
import mne
from mne.datasets import eegbci
from pylsl import StreamInfo, StreamOutlet

def replay_data(subject=1, run=4, stream_name='PhysioNet-Replay'):
    # Load data
    print(f"Loading Subject {subject}, Run {run}...")
    # Check if data is already downloaded, if not this will download it
    raw_fname = eegbci.load_data(subject, run)[0]
    raw = mne.io.read_raw_edf(raw_fname, preload=True)
    
    # Standardize
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage('standard_1005')
    raw.set_montage(montage)
    
    # Pick EEG
    picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
    raw.pick(picks)
    
    # Filter (important for the pipeline)
    raw.filter(7., 30., fir_design='firwin', skip_by_annotation='edge')
    
    data = raw.get_data().T # (n_samples, n_channels)
    sfreq = raw.info['sfreq']
    n_channels = data.shape[1]
    
    print(f"Data loaded: {data.shape} @ {sfreq}Hz")
    
    # Create Outlet
    info = StreamInfo(stream_name, 'EEG', n_channels, sfreq, 'float32', 'physionet_replay_1')
    outlet = StreamOutlet(info)
    
    print(f"Streaming to LSL stream '{stream_name}'...")
    print("Press Ctrl+C to stop.")
    
    chunk_size = 10
    delay = chunk_size / sfreq
    
    try:
        start_idx = 0
        while True:
            end_idx = start_idx + chunk_size
            if end_idx > len(data):
                start_idx = 0
                end_idx = chunk_size
                print("Looping data...")
                
            chunk = data[start_idx:end_idx].astype(np.float32)
            outlet.push_chunk(chunk)
            
            start_idx += chunk_size
            time.sleep(delay)
            
    except KeyboardInterrupt:
        print("Stopping stream.")

if __name__ == "__main__":
    replay_data()
