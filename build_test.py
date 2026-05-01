import os
import numpy as np
from scipy.io import wavfile
from itertools import combinations

# Configuration
WORDS = ["ON", "START", "LEFT", "RIGHT"]
NUM_TRAIN_SAMPLES = 8
NUM_TEST_SAMPLES = 12

# Sequence Configuration
NUM_WINDOWS = 10
SAMPLES_PER_WINDOW = 800  # 8000 samples / 10 windows = 100ms per window

# Trapezoidal weighting: emphasize center frames (4, 5) and de-emphasize edges (0, 9)
FRAME_WEIGHTS = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 1.5, 1.2, 1.0, 0.8, 0.5])

# modify trim silence
def trim_silence(signal, frame_length=160, click_blind_frames=12, noise_frames=5, noise_multiplier=3.0):
    num_frames = len(signal) // frame_length
    energies = np.array([np.sum(signal[i*frame_length : (i+1)*frame_length]**2) for i in range(num_frames)])
    
    # If the signal is shorter than the click blind spot, return as is
    if len(energies) <= click_blind_frames:
        return signal 
        
    # 1. Isolate valid audio by ignoring the initial button click
    valid_energies = energies[click_blind_frames:]
    
    # 2. Find the noise floor by averaging the quietest frames in the valid audio
    sorted_energies = np.sort(valid_energies)
    noise_floor = np.mean(sorted_energies[:noise_frames])
    
    # 3. Calculate the dynamic threshold
    dynamic_threshold = noise_floor * noise_multiplier
    
    # Fallback to prevent dividing/comparing against pure digital zero
    min_threshold = np.max(valid_energies) * 0.02 
    actual_threshold = max(dynamic_threshold, min_threshold)
    
    # 4. Locate the active speech frames within the valid region
    active_valid_frames = np.where(valid_energies > actual_threshold)[0]
    
    if len(active_valid_frames) == 0:
        return signal 
        
    # 5. Map the valid frames back to the absolute timeline
    start_frame = active_valid_frames[0] + click_blind_frames
    end_frame = active_valid_frames[-1] + click_blind_frames
    
    start_idx = start_frame * frame_length
    end_idx = min(len(signal), (end_frame + 1) * frame_length) 
    
    return signal[start_idx:end_idx]

def extract_raw_sequence(signal):
    # Remove DC Offset
    signal = signal.astype(float) - 128.0
    
    # Trim the silence
    trimmed_signal = trim_silence(signal)
    
    sequence = []
    
    # Dynamically calculate window size based on the trimmed audio length
    window_size = len(trimmed_signal) // NUM_WINDOWS
    
    for w in range(NUM_WINDOWS):
        window = trimmed_signal[w*window_size : (w+1)*window_size]
        
        if len(window) == 0:
            sequence.append([0.0, 0.0, 0.0])
            continue
            
        energy = np.sum(window ** 2)
        signs = np.sign(window)
        zcr = np.sum(np.abs(np.diff(signs))) / 2
        
        # Spectral Centroid Calculation
        fft_spectrum = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), d=1/8000)
        sum_spectrum = np.sum(fft_spectrum)
        
        if sum_spectrum == 0:
            centroid = 0.0
        else:
            centroid = np.sum(freqs * fft_spectrum) / sum_spectrum
        
        sequence.append([energy, zcr, centroid])
        
    return np.array(sequence)

def calculate_dtw_distance(seq1, seq2, window=3):
    n, m = len(seq1), len(seq2)
    dtw_matrix = np.full((n + 1, m + 1), float('inf'))
    dtw_matrix[0, 0] = 0
    
    for i in range(1, n + 1):
        # DTW-lite: Sakoe-Chiba band to limit warping distance and save processing time
        start_j = max(1, i - window)
        end_j = min(m + 1, i + window + 1)
        
        for j in range(start_j, end_j):
            # Calculate 3D Euclidean distance for the specific frame alignment
            cost = np.sqrt((seq1[i-1, 0] - seq2[j-1, 0])**2 + 
                           (seq1[i-1, 1] - seq2[j-1, 1])**2 +
                           (seq1[i-1, 2] - seq2[j-1, 2])**2)
            
            # Apply trapezoidal weight to the test sequence frame
            cost *= FRAME_WEIGHTS[i-1]
            
            # Find the minimum accumulation path
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j],    # Insertion
                                          dtw_matrix[i, j-1],    # Deletion
                                          dtw_matrix[i-1, j-1])  # Match
                                          
    return dtw_matrix[n, m]

def build_and_test():
    raw_train_data = {}
    max_energy = 0.0
    max_zcr = 0.0
    max_centroid = 0.0
    
    print("--- PASS 1: Extracting Training Data & Finding Max Values ---")
    for word in WORDS:
        word_sequences = []
        for i in range(1, NUM_TRAIN_SAMPLES + 1):
            filename = f"{word}_{i}.wav"
            if os.path.exists(filename):
                rate, data = wavfile.read(filename)
                seq = extract_raw_sequence(data)
                word_sequences.append(seq)
                
                # Track global maximums for normalization
                max_energy = max(max_energy, np.max(seq[:, 0]))
                max_zcr = max(max_zcr, np.max(seq[:, 1]))
                max_centroid = max(max_centroid, np.max(seq[:, 2]))
                
        if word_sequences:
            raw_train_data[word] = np.array(word_sequences)

    print(f"Global Max Energy: {max_energy:.2f} | Global Max ZCR: {max_zcr:.2f} | Global Max Centroid: {max_centroid:.2f}")

    print("\n--- PASS 2: Normalizing & Building Templates ---")
    templates = {}
    for word, sequences in raw_train_data.items():
        # Normalize the sequences
        sequences[:, :, 0] /= max_energy
        sequences[:, :, 1] /= max_zcr
        sequences[:, :, 2] /= max_centroid
        
        # Average the 8 normalized sequences to create the 10x3 master template
        templates[word] = np.mean(sequences, axis=0)
        
    # Extra:
    print("\n--- PASS 2.5: Measuring Inter-Word Template Similarities ---")
    print("Higher distance = Better separation between words")
    
    # Generate all unique pairs of the trained words
    template_pairs = combinations(templates.keys(), 2)
    
    for word1, word2 in template_pairs:
        template1 = templates[word1]
        template2 = templates[word2]
        
        # Replaced Euclidean loop with DTW function call
        total_distance = calculate_dtw_distance(template1, template2)
            
        print(f"Distance between [{word1}] and [{word2}]: {total_distance:.4f}")

    print("\n--- PASS 3: Testing with Sequence Matching ---")
    
    # Add the labels for the 12 test samples
    expected_labels = [
        "START", "ON", "RIGHT", "LEFT", 
        "START", "ON", "RIGHT", "LEFT", 
        "START", "ON", "RIGHT", "LEFT"
    ]
    correct_predictions = 0

    for i in range(1, NUM_TEST_SAMPLES + 1):
        filename = f"TEST_{i}.wav"
        if os.path.exists(filename):
            rate, data = wavfile.read(filename)
            test_seq = extract_raw_sequence(data)
            
            # Normalize test data using the global maximums from training
            test_seq[:, 0] /= max_energy
            test_seq[:, 1] /= max_zcr
            test_seq[:, 2] /= max_centroid
            
            min_distance = float('inf')
            predicted_word = "UNKNOWN"
            
            print(f"\nFile: {filename}")
            for word, template_seq in templates.items():
                
                # Replaced Euclidean loop with DTW function call
                total_distance = calculate_dtw_distance(test_seq, template_seq)
                    
                print(f"  -> Sequence Distance to {word}: {total_distance:.4f}")
                
                if total_distance < min_distance:
                    min_distance = total_distance
                    predicted_word = word
                    
            print(f">>> PREDICTION: {predicted_word} <<<")
            
            # Check prediction against the expected label
            expected_word = expected_labels[i - 1]
            if predicted_word == expected_word:
                correct_predictions += 1
                print(f"    [Result: CORRECT]")
            else:
                print(f"    [Result: INCORRECT - Expected: {expected_word}]")

    # Calculate and print final accuracy
    accuracy = (correct_predictions / NUM_TEST_SAMPLES) * 100
    print(f"\n--- FINAL ACCURACY: {accuracy:.2f}% ({correct_predictions}/{NUM_TEST_SAMPLES}) ---")

if __name__ == "__main__":
    build_and_test()