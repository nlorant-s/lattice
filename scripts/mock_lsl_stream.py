import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet

def run_mock_stream(name='Lattice-Test', type='EEG', channels=8, srate=250):
    print(f"Starting mock LSL stream: {name} ({type}) - {channels} ch @ {srate} Hz")
    
    # Create StreamInfo
    info = StreamInfo(name, type, channels, srate, 'float32', 'myuid12345')
    
    # Create Outlet
    outlet = StreamOutlet(info)
    
    print("Stream is active. Press Ctrl+C to stop.")
    
    start_time = time.time()
    try:
        while True:
            # Generate random data
            # We push chunks of data to simulate real device behavior
            # e.g., 10 samples at a time
            chunk_size = 10
            data = np.random.randn(chunk_size, channels).astype(np.float32)
            
            # Push chunk
            outlet.push_chunk(data)
            
            # Sleep to match sampling rate roughly
            time.sleep(chunk_size / srate)
            
    except KeyboardInterrupt:
        print("Stopping stream...")

if __name__ == "__main__":
    run_mock_stream()
