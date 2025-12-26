import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import joblib

from .ingestion import LSLBuffer
from .processing import ManifoldEngine

class LatticePipeline:
    def __init__(self, stream_name=None, buffer_duration=30, epoch_len=1.0, overlap=0.5, bands=None):
        """
        Initialize the Lattice Pipeline.
        
        Args:
            stream_name (str): Name of the LSL stream.
            buffer_duration (float): Buffer size in seconds.
            epoch_len (float): Length of processing window in seconds.
            overlap (float): Overlap between windows (0 to 1).
            bands (list): List of frequency bands for FBRTS.
        """
        self.epoch_len = epoch_len
        self.overlap = overlap
        self.step_len = epoch_len * (1 - overlap)
        
        self.ingestion = LSLBuffer(buffer_duration=buffer_duration, stream_name=stream_name)
        self.processing = ManifoldEngine(bands=bands)
        # Use Logistic Regression with balanced class weights
        self.classifier = LogisticRegression(class_weight='balanced', solver='liblinear')
        
        self.is_trained = False
        
    def connect(self):
        self.ingestion.connect()
        self.ingestion.start()
        
    def disconnect(self):
        self.ingestion.stop()
        
    def collect_data(self, duration, label=None):
        """
        Collect data for a specific duration.
        Returns: (epochs, label_array)
        """
        print(f"Collecting data for {duration} seconds (Label: {label})...")
        time.sleep(duration)
        
        # Get data from buffer
        # Note: This is a simplification. In a real scenario, we'd need to mark the start and end 
        # times precisely to extract the exact chunk corresponding to the stimulus.
        # For now, we just grab the last 'duration' seconds.
        
        n_samples = int(duration * self.ingestion.srate)
        data, ts = self.ingestion.get_latest_data(n_samples)
        
        if data is None or len(data) < n_samples:
            print("Not enough data collected.")
            return None, None
            
        # Epoching
        # We chop the continuous data into epochs
        n_samples_epoch = int(self.epoch_len * self.ingestion.srate)
        n_samples_step = int(self.step_len * self.ingestion.srate)
        
        epochs = []
        # Simple sliding window
        for i in range(0, len(data) - n_samples_epoch, n_samples_step):
            epoch = data[i:i+n_samples_epoch].T # Transpose to (n_channels, n_times)
            epochs.append(epoch)
            
        epochs = np.array(epochs)
        labels = np.full(len(epochs), label) if label is not None else None
        
        print(f"Collected {len(epochs)} epochs.")
        return epochs, labels

    def train(self, epochs, labels):
        """
        Train the pipeline (Manifold + Classifier).
        """
        print("Training pipeline...")
        
        # Get srate from ingestion if available, else assume 250
        srate = self.ingestion.srate if self.ingestion.srate > 0 else 250
        
        # 1. Calibrate Manifold (using all data or specific rest data)
        # Ideally we use rest data for reference, but here we use the mean of all training data
        self.processing.calibrate(epochs, srate=srate)
        
        # 2. Project to Tangent Space
        features = self.processing.process(epochs, srate=srate)
        
        # 3. Train Classifier
        self.classifier.fit(features, labels)
        self.is_trained = True
        print("Training complete.")
        
    def run_online(self, callback=None):
        """
        Run the online inference loop.
        
        Args:
            callback (func): Function to call with prediction result.
        """
        if not self.is_trained:
            print("Pipeline not trained! Cannot run online.")
            return
            
        print("Starting online inference...")
        n_samples_epoch = int(self.epoch_len * self.ingestion.srate)
        n_samples_step = int(self.step_len * self.ingestion.srate)
        srate = self.ingestion.srate
        
        try:
            while True:
                # Wait for enough new data
                # We need to sync this properly. 
                # For simplicity, we sleep for the step duration.
                time.sleep(self.step_len)
                
                # Get latest epoch
                data, ts = self.ingestion.get_latest_data(n_samples_epoch)
                
                if data is not None and len(data) == n_samples_epoch:
                    epoch = data.T # (n_channels, n_times)
                    
                    # Process
                    features = self.processing.process(epoch, srate=srate)
                    
                    # Predict
                    prediction = self.classifier.predict(features)
                    probs = self.classifier.predict_proba(features)
                    
                    result = {
                        "prediction": prediction[0],
                        "probabilities": probs[0],
                        "timestamp": ts[-1]
                    }
                    
                    if callback:
                        callback(result)
                    else:
                        print(f"Pred: {result['prediction']}, Probs: {result['probabilities']}")
                        
        except KeyboardInterrupt:
            print("Stopping online inference...")

if __name__ == "__main__":
    # Simple test script
    pipeline = LatticePipeline(stream_name='Lattice-Test')
    
    try:
        pipeline.connect()
        
        # Simulate training data collection
        # We need at least 2 classes for LDA
        print("Please imagine we are recording Class 0 (Rest)...")
        epochs_0, labels_0 = pipeline.collect_data(5, label=0)
        
        print("Please imagine we are recording Class 1 (Active)...")
        epochs_1, labels_1 = pipeline.collect_data(5, label=1)
        
        if epochs_0 is not None and epochs_1 is not None:
            X = np.concatenate([epochs_0, epochs_1])
            y = np.concatenate([labels_0, labels_1])
            
            pipeline.train(X, y)
            
            pipeline.run_online()
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        pipeline.disconnect()
