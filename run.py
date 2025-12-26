import argparse
import time
import threading
import sys
import numpy as np
from lattice import LatticePipeline
from scripts.mock_lsl_stream import run_mock_stream

def start_mock_stream():
    run_mock_stream()

def main():
    parser = argparse.ArgumentParser(description="Lattice: Software-Native Neural Middleware")
    parser.add_argument('--mock', action='store_true', help='Start a mock LSL stream')
    parser.add_argument('--stream', type=str, default='Lattice-Test', help='LSL Stream Name')
    parser.add_argument('--duration', type=int, default=30, help='Buffer duration in seconds')
    
    args = parser.parse_args()
    
    if args.mock:
        print("Starting Mock Stream in background thread...")
        t = threading.Thread(target=start_mock_stream)
        t.daemon = True
        t.start()
        time.sleep(2) # Wait for stream to start
        
    pipeline = LatticePipeline(stream_name=args.stream, buffer_duration=args.duration)
    
    try:
        print(f"Connecting to stream: {args.stream}...")
        pipeline.connect()
        
        print("\n=== Lattice Calibration Phase ===")
        input("Press Enter to start recording Class 0 (Rest)...")
        epochs_0, labels_0 = pipeline.collect_data(10, label=0)
        
        input("Press Enter to start recording Class 1 (Active)...")
        epochs_1, labels_1 = pipeline.collect_data(10, label=1)
        
        if epochs_0 is None or epochs_1 is None:
            print("Error: Not enough data collected.")
            return
            
        X = np.concatenate([epochs_0, epochs_1])
        y = np.concatenate([labels_0, labels_1])
        
        print(f"\nTraining on {len(X)} epochs...")
        pipeline.train(X, y)
        
        print("\n=== Lattice Online Phase ===")
        print("Press Ctrl+C to stop.")
        pipeline.run_online()
        
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        pipeline.disconnect()
        sys.exit(0)

if __name__ == "__main__":
    main()
