import time
import threading
import numpy as np
from pylsl import StreamInlet, resolve_byprop

class LSLBuffer:
    def __init__(self, buffer_duration=30, stream_name=None, stream_type='EEG'):
        """
        Initialize the LSL Buffer.
        
        Args:
            buffer_duration (float): Duration of the buffer in seconds.
            stream_name (str): Name of the LSL stream to connect to.
            stream_type (str): Type of the LSL stream (if name is not provided).
        """
        self.buffer_duration = buffer_duration
        self.stream_name = stream_name
        self.stream_type = stream_type
        
        self.inlet = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        
        self.buffer = None
        self.timestamps = None
        self.ptr = 0
        self.n_channels = 0
        self.srate = 0
        self.total_samples = 0 # Total samples received
        
    def connect(self, timeout=5):
        """Resolve and connect to the LSL stream."""
        print(f"Looking for LSL stream (Name: {self.stream_name}, Type: {self.stream_type})...")
        
        streams = []
        if self.stream_name:
            streams = resolve_byprop('name', self.stream_name, timeout=timeout)
        else:
            streams = resolve_byprop('type', self.stream_type, timeout=timeout)
            
        if not streams:
            raise TimeoutError("Could not find an LSL stream.")
            
        print(f"Found {len(streams)} stream(s). Connecting to the first one...")
        self.inlet = StreamInlet(streams[0])
        
        # Get stream info
        info = self.inlet.info()
        self.n_channels = info.channel_count()
        self.srate = info.nominal_srate()
        if self.srate == 0:
            self.srate = 250 # Default if irregular
            print("Warning: Irregular sampling rate. Assuming 250Hz.")
            
        print(f"Connected to {info.name()} ({self.n_channels} ch @ {self.srate} Hz)")
        
        # Initialize buffer
        n_samples = int(self.buffer_duration * self.srate)
        self.buffer = np.zeros((n_samples, self.n_channels), dtype=np.float32)
        self.timestamps = np.zeros(n_samples, dtype=np.float64)
        self.ptr = 0
        
    def start(self):
        """Start the acquisition thread."""
        if self.inlet is None:
            raise RuntimeError("Not connected to a stream. Call connect() first.")
            
        self.running = True
        self.thread = threading.Thread(target=self._acquisition_loop)
        self.thread.daemon = True
        self.thread.start()
        print("Acquisition started.")
        
    def stop(self):
        """Stop the acquisition thread."""
        self.running = False
        if self.thread:
            self.thread.join()
        print("Acquisition stopped.")
        
    def _acquisition_loop(self):
        """Internal loop to pull data from LSL."""
        while self.running:
            try:
                # Pull chunk
                chunk, ts = self.inlet.pull_chunk(timeout=1.0)
                
                if ts:
                    with self.lock:
                        n_new = len(ts)
                        self.total_samples += n_new
                        
                        # Handle wrapping if chunk is larger than buffer (unlikely but possible)
                        if n_new > len(self.buffer):
                            # Just take the last part
                            chunk = chunk[-len(self.buffer):]
                            ts = ts[-len(self.buffer):]
                            n_new = len(ts)
                        
                        # Write to ring buffer
                        # Check if we need to wrap around
                        if self.ptr + n_new <= len(self.buffer):
                            self.buffer[self.ptr:self.ptr+n_new] = chunk
                            self.timestamps[self.ptr:self.ptr+n_new] = ts
                            self.ptr += n_new
                            if self.ptr >= len(self.buffer):
                                self.ptr = 0
                        else:
                            # Wrap around
                            first_part = len(self.buffer) - self.ptr
                            second_part = n_new - first_part
                            
                            self.buffer[self.ptr:] = chunk[:first_part]
                            self.timestamps[self.ptr:] = ts[:first_part]
                            
                            self.buffer[:second_part] = chunk[first_part:]
                            self.timestamps[:second_part] = ts[first_part:]
                            
                            self.ptr = second_part
                            
            except Exception as e:
                print(f"Error in acquisition loop: {e}")
                time.sleep(0.1)

    def get_latest_data(self, n_samples=None):
        """
        Get the latest n_samples from the buffer.
        If n_samples is None, returns the whole buffer (unrolled).
        """
        with self.lock:
            if self.buffer is None:
                return None, None
                
            if n_samples is None:
                n_samples = len(self.buffer)
            
            # Ensure we don't ask for more than we have
            # (Though we initialize with zeros, so it's fine, but maybe we want to know if we have enough)
            
            # Unroll the buffer
            # If ptr is at P, the latest sample is at P-1
            # The oldest sample is at P
            
            indices = np.arange(self.ptr - n_samples, self.ptr)
            # Handle negative indices (numpy does this automatically for -1 etc, but we want modulo behavior)
            indices = indices % len(self.buffer)
            
            return self.buffer[indices], self.timestamps[indices]

if __name__ == "__main__":
    # Simple test
    buff = LSLBuffer(stream_name='Lattice-Test')
    try:
        buff.connect()
        buff.start()
        
        while True:
            time.sleep(1)
            data, ts = buff.get_latest_data(10)
            if data is not None:
                print(f"Latest data shape: {data.shape}, Mean: {np.mean(data):.3f}")
                
    except KeyboardInterrupt:
        buff.stop()
    except Exception as e:
        print(e)
