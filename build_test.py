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
SAMPLES_PER_WINDOW = 800

# Trapezoidal weighting: emphasize center frames (4, 5) and de-emphasize edges (0, 9)
FRAME_WEIGHTS = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 1.5, 1.2, 1.0, 0.8, 0.5])
# # Flat weighting to ensure edge consonants ('F', 'T') are fully evaluated
# FRAME_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

def export_templates_to_c(templates, filename="templates.h"):
    with open(filename, 'w') as f:
        f.write("#ifndef TEMPLATES_H\n#define TEMPLATES_H\n\n")
        f.write("#include <avr/pgmspace.h>\n")
        f.write("#include <stdint.h>\n\n")
        
        f.write("#define NUM_WORDS 4\n")
        f.write("#define NUM_WINDOWS 10\n")
        f.write("#define NUM_FEATURES 2\n\n")
        
        f.write("const char word_labels[NUM_WORDS][8] = {")
        f.write(", ".join([f'"{w}"' for w in WORDS]))
        f.write("};\n\n")
        
        f.write("const uint8_t frame_weights[NUM_WINDOWS] PROGMEM = {5, 8, 10, 12, 15, 15, 12, 10, 8, 5};\n\n")
        
        f.write("const uint8_t word_templates[NUM_WORDS][NUM_WINDOWS][NUM_FEATURES] PROGMEM = {\n")
        for w_idx, word in enumerate(WORDS):
            # Print the comment line with the f-string
            f.write(f"    // [{w_idx}] {word}\n")
            
            # Print the opening curly brace as a raw string literal
            f.write("    {\n")
            
            seq = templates[word]
            for i in range(NUM_WINDOWS):
                e_val = int(min(max(seq[i, 0] * 255.0, 0), 255))
                z_val = int(min(max(seq[i, 1] * 255.0, 0), 255))
                
                # Use standard string concatenation to completely avoid brace escaping logic
                f.write("        {" + str(e_val) + ", " + str(z_val) + "}")
                
                if i < NUM_WINDOWS - 1:
                    f.write(",")
                f.write("\n")
                
            f.write("    }")
            if w_idx < len(WORDS) - 1:
                f.write(",")
            f.write("\n")
        f.write("};\n\n#endif // TEMPLATES_H\n")

def trim_silence(signal, frame_length=160, click_blind_frames=12, noise_frames=5, noise_multiplier=1.5):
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
    min_threshold = np.max(valid_energies) * 0.005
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
    signal = signal.astype(float) - 128.0
    
    trimmed_signal = trim_silence(signal)
    
    sequence = []
    
    window_size = len(trimmed_signal) // NUM_WINDOWS
    
    for w in range(NUM_WINDOWS):
        window = trimmed_signal[w*window_size : (w+1)*window_size]
        
        if len(window) == 0:
            sequence.append([0.0, 0.0, 0.0])
            continue
            
        # --- FIX 1: Calculate Mean Energy and ZCR Rate instead of absolute sums ---
        energy = np.mean(window ** 2) 
        signs = np.sign(window)
        zcr = (np.sum(np.abs(np.diff(signs))) / 2) / len(window) 
        
        fft_spectrum = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), d=1/8000)
        sum_spectrum = np.sum(fft_spectrum)
        
        if sum_spectrum == 0:
            centroid = 0.0
        else:
            centroid = np.sum(freqs * fft_spectrum) / sum_spectrum
        
        sequence.append([energy, zcr, centroid])
        
    sequence = np.array(sequence)
    
    # --- FIX 2: Local Normalization (Scale features 0.0 to 1.0 per file) ---
    if np.max(sequence[:, 0]) > 0:
        sequence[:, 0] /= np.max(sequence[:, 0])
    if np.max(sequence[:, 1]) > 0:
        sequence[:, 1] /= np.max(sequence[:, 1])
    if np.max(sequence[:, 2]) > 0:
        sequence[:, 2] /= np.max(sequence[:, 2])
        
    return sequence

def calculate_dtw_distance(seq1, seq2, window=3):
    n, m = len(seq1), len(seq2)
    dtw_matrix = np.full((n + 1, m + 1), float('inf'))
    dtw_matrix[0, 0] = 0
    
    for i in range(1, n + 1):
        # TIGHTENED WINDOW: window=3 restricts aggressive warping
        start_j = max(1, i - window)
        end_j = min(m + 1, i + window + 1)
        
        for j in range(start_j, end_j):
            # FEATURE BOOST: Multiply ZCR and Centroid differences by 2.0
            cost = np.sqrt((seq1[i-1, 0] - seq2[j-1, 0])**2 + 
                           (2.0 * (seq1[i-1, 1] - seq2[j-1, 1]))**2 +
                           (2.0 * (seq1[i-1, 2] - seq2[j-1, 2]))**2)
            
            # (Assuming you reverted FRAME_WEIGHTS to the trapezoidal array)
            cost *= FRAME_WEIGHTS[i-1]
            
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j], 
                                          dtw_matrix[i, j-1], 
                                          dtw_matrix[i-1, j-1])
                                          
    return dtw_matrix[n, m]

def build_and_test():
    raw_train_data = {}
    
    print("--- PASS 1: Extracting Training Data ---")
    for word in WORDS:
        word_sequences = []
        for i in range(1, NUM_TRAIN_SAMPLES + 1):
            filename = f"{word}_{i}.wav"
            if os.path.exists(filename):
                rate, data = wavfile.read(filename)
                # Local normalization is now handled entirely inside this function call
                seq = extract_raw_sequence(data) 
                word_sequences.append(seq)
                
        if word_sequences:
            raw_train_data[word] = np.array(word_sequences)

    # Global max tracking removed here

    print("\n--- PASS 2: Building Templates ---")
    templates = {}
    for word, sequences in raw_train_data.items():
        # Global normalization loop removed here
        templates[word] = np.mean(sequences, axis=0)
    #     templates = {}
    # for word, sequences in raw_train_data.items():
    #     # Changed from np.mean to np.median to prevent temporal smearing
    #     templates[word] = np.median(sequences, axis=0)
        
    print("\n--- PASS 2.5: Measuring Inter-Word Template Similarities ---")
    print("Higher distance = Better separation between words")
    
    template_pairs = combinations(templates.keys(), 2)
    
    for word1, word2 in template_pairs:
        template1 = templates[word1]
        template2 = templates[word2]
        
        total_distance = calculate_dtw_distance(template1, template2)
            
        print(f"Distance between [{word1}] and [{word2}]: {total_distance:.4f}")

    print("\n--- PASS 3: Testing with Sequence Matching ---")
    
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
            # Local normalization is handled during extraction
            test_seq = extract_raw_sequence(data)
            
            # Global test normalization block removed here
            
            min_distance = float('inf')
            predicted_word = "UNKNOWN"
            
            print(f"\nFile: {filename}")
            for word, template_seq in templates.items():
                
                total_distance = calculate_dtw_distance(test_seq, template_seq)
                    
                print(f"  -> Sequence Distance to {word}: {total_distance:.4f}")
                
                if total_distance < min_distance:
                    min_distance = total_distance
                    predicted_word = word
                    
            print(f">>> PREDICTION: {predicted_word} <<<")
            
            expected_word = expected_labels[i - 1]
            if predicted_word == expected_word:
                correct_predictions += 1
                print(f"    [Result: CORRECT]")
            else:
                print(f"    [Result: INCORRECT - Expected: {expected_word}]")

    accuracy = (correct_predictions / NUM_TEST_SAMPLES) * 100
    print(f"\n--- FINAL ACCURACY: {accuracy:.2f}% ({correct_predictions}/{NUM_TEST_SAMPLES}) ---")
    
    print("\n--- PASS 4: Validating Training Accuracy ---")
    correct_train_predictions = 0
    total_train_samples = len(WORDS) * NUM_TRAIN_SAMPLES

    for expected_word in WORDS:
        for i in range(1, NUM_TRAIN_SAMPLES + 1):
            filename = f"{expected_word}_{i}.wav"
            if os.path.exists(filename):
                rate, data = wavfile.read(filename)
                
                # Extract and locally normalize (same as testing)
                train_seq = extract_raw_sequence(data)
                
                min_distance = float('inf')
                predicted_word = "UNKNOWN"
                
                for template_word, template_seq in templates.items():
                    total_distance = calculate_dtw_distance(train_seq, template_seq)
                    
                    if total_distance < min_distance:
                        min_distance = total_distance
                        predicted_word = template_word
                        
                if predicted_word == expected_word:
                    correct_train_predictions += 1
                else:
                    print(f"  [WARNING] Training Sample Failed: {filename} - Predicted: {predicted_word}")

    train_accuracy = (correct_train_predictions / total_train_samples) * 100
    print(f"--- TRAINING ACCURACY: {train_accuracy:.2f}% ({correct_train_predictions}/{total_train_samples}) ---")
    
    # export
    export_templates_to_c(templates)

if __name__ == "__main__":
    build_and_test()