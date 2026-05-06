import os
import numpy as np
from scipy.io import wavfile

# Configuration
FRAME_SIZE = 160  # 20ms frame at 8kHz
NUM_TEST_SAMPLES = 4  # Change this to however many TEST_X.wav files you have

TEMPLATES = {
    "ON": [9603.52, 14.68],
    "LEFT": [7004.57, 20.04], 
    "START": [6818.08, 25.71], 
    "RIGHT": [7773.97, 18.19]  
}

def compute_features(signal):
    # Remove DC Offset
    signal = signal.astype(float) - 128.0
    
    num_frames = len(signal) // FRAME_SIZE
    energies = []
    zcrs = []
    
    for i in range(num_frames):
        frame = signal[i*FRAME_SIZE : (i+1)*FRAME_SIZE]
        
        # Energy
        energy = np.sum(frame ** 2)
        energies.append(energy)
        
        # ZCR
        signs = np.sign(frame)
        zcr = np.sum(np.abs(np.diff(signs))) / 2
        zcrs.append(zcr)
        
    return np.mean(energies), np.mean(zcrs)

def calculate_euclidean_distance(vec1, vec2):
    # Standard Euclidean distance between two 2D points
    return np.sqrt((vec1[0] - vec2[0])**2 + (vec1[1] - vec2[1])**2)

def simulate_classification():
    print("--- Starting Testing Phase ---\n")
    
    for i in range(1, NUM_TEST_SAMPLES + 1):
        filename = f"TEST_{i}.wav"
        
        if os.path.exists(filename):
            rate, data = wavfile.read(filename)
            
            if rate != 8000:
                print(f"Warning: {filename} is not 8kHz. Rate is {rate}")
                
            test_energy, test_zcr = compute_features(data)
            print(f"File: {filename} | Extracted Features -> Energy: {test_energy:.2f}, ZCR: {test_zcr:.2f}")
            
            # Find the closest template
            min_distance = float('inf')
            predicted_word = "UNKNOWN"
            
            for word, template_features in TEMPLATES.items():
                distance = calculate_euclidean_distance([test_energy, test_zcr], template_features)
                print(f"  -> Distance to {word}: {distance:.2f}")
                
                if distance < min_distance:
                    min_distance = distance
                    predicted_word = word
                    
            print(f">>> PREDICTION: {predicted_word} <<<\n")
        else:
            print(f"Error: {filename} not found.")

if __name__ == "__main__":
    simulate_classification()