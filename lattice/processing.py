import numpy as np
from scipy.signal import butter, sosfilt
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.tangentspace import TangentSpace

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], analog=False, btype='band', output='sos')
    return sos

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    # data: (..., n_times)
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    y = sosfilt(sos, data, axis=-1)
    return y

class ManifoldEngine:
    def __init__(self, estimator='lwf', bands=None):
        """
        Initialize the Manifold Engine.
        
        Args:
            estimator (str): Covariance estimator ('oas', 'lw', 'scm', etc.)
            bands (list of tuples): List of frequency bands e.g. [(8, 12), (12, 30)].
                                    If None, broadband processing is used.
        """
        self.estimator = estimator
        self.bands = bands
        self.cov_est = Covariances(estimator=estimator)
        
        # Create a TangentSpace processor for each band
        if self.bands:
            self.ts_processors = [TangentSpace() for _ in self.bands]
        else:
            self.ts_processors = [TangentSpace()]
            
        self.is_calibrated = False
        
    def calibrate(self, rest_data, srate=250):
        """
        Calibrate the manifold using rest data.
        
        Args:
            rest_data (np.ndarray): Epochs of rest data. Shape (n_epochs, n_channels, n_times)
            srate (float): Sampling rate.
        """
        print("Calibrating Manifold Engine...")
        
        # Handle single epoch case
        if rest_data.ndim == 2:
            rest_data = rest_data[np.newaxis, :, :]
            
        if self.bands:
            for i, (lo, hi) in enumerate(self.bands):
                # Filter
                filtered = butter_bandpass_filter(rest_data, lo, hi, srate)
                
                # Covariance
                covs = self.cov_est.transform(filtered)
                
                # Regularize
                n_channels = covs.shape[1]
                covs += 1e-5 * np.eye(n_channels)
                
                # Fit Tangent Space (computes mean internally)
                self.ts_processors[i].fit(covs)
        else:
            # Broadband
            covs = self.cov_est.transform(rest_data)
            n_channels = covs.shape[1]
            covs += 1e-5 * np.eye(n_channels)
            self.ts_processors[0].fit(covs)
        
        self.is_calibrated = True
        print("Calibration complete.")
        
    def process(self, epoch_data, srate=250):
        """
        Process a single epoch or multiple epochs.
        
        Args:
            epoch_data (np.ndarray): Data to process. Shape (n_epochs, n_channels, n_times)
                                     or (n_channels, n_times) for single epoch.
            srate (float): Sampling rate.
        
        Returns:
            np.ndarray: Tangent space vectors. Shape (n_epochs, n_features * n_bands)
        """
        # Handle single epoch case
        if epoch_data.ndim == 2:
            epoch_data = epoch_data[np.newaxis, :, :]
            
        features_list = []
        
        if self.bands:
            for i, (lo, hi) in enumerate(self.bands):
                # Filter
                filtered = butter_bandpass_filter(epoch_data, lo, hi, srate)
                
                # Covariance
                covs = self.cov_est.transform(filtered)
                
                # Regularize
                n_channels = covs.shape[1]
                covs += 1e-5 * np.eye(n_channels)
                
                # Project
                if not self.is_calibrated:
                    # Fallback if not calibrated (should warn)
                    if i == 0: print("Warning: Not calibrated. Fitting on batch.")
                    self.ts_processors[i].fit(covs)
                    
                feat = self.ts_processors[i].transform(covs)
                features_list.append(feat)
        else:
            # Broadband
            covs = self.cov_est.transform(epoch_data)
            n_channels = covs.shape[1]
            covs += 1e-5 * np.eye(n_channels)
            
            if not self.is_calibrated:
                print("Warning: Not calibrated. Fitting on batch.")
                self.ts_processors[0].fit(covs)
                
            feat = self.ts_processors[0].transform(covs)
            features_list.append(feat)
            
        # Concatenate features from all bands
        # feat shape: (n_epochs, n_features)
        # We want (n_epochs, n_features * n_bands)
        return np.concatenate(features_list, axis=1)

if __name__ == "__main__":
    # Simple test
    n_channels = 8
    n_times = 250
    n_epochs = 20
    srate = 250
    
    # Generate random data
    data = np.random.randn(n_epochs, n_channels, n_times)
    
    # Test with bands
    bands = [(8, 12), (12, 30)]
    engine = ManifoldEngine(bands=bands)
    
    # Calibrate with half the data
    engine.calibrate(data[:10], srate=srate)
    
    # Process the other half
    features = engine.process(data[10:], srate=srate)
    
    print(f"Input shape: {data[10:].shape}")
    print(f"Output features shape: {features.shape}")
