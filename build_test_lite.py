import os
import numpy as np
from scipy.io import wavfile
from itertools import combinations

# --- 1. Global Configuration & Hyperparameters ---
WORDS = ["ON", "START", "LEFT", "RIGHT", "UP", "DOWN", "OPEN", "CLOSE"]
NUM_TRAIN_SAMPLES = 8
NUM_TEST_SAMPLES = 24

NUM_WINDOWS = 10
SAMPLES_PER_WINDOW = 800

# Optimal Hyperparameters from Grid Search
PAD_FRAMES = 8
NOISE_MULT = 1.0
GATE_THRESH = 0.0
W_ZCR = 1.5
W_HP = 2.5

FRAME_WEIGHTS = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 1.5, 1.2, 1.0, 0.8, 0.5])

# --- 2. Core Processing Functions ---
def export_templates_to_c(templates, filename="templates.h"):
    with open(filename, 'w') as f:
        f.write("#ifndef TEMPLATES_H\n#define TEMPLATES_H\n\n")
        f.write("#include <avr/pgmspace.h>\n")
        f.write("#include <stdint.h>\n\n")
        
        f.write("#define NUM_WORDS 8\n")
        f.write("#define NUM_WINDOWS 10\n")
        f.write("#define NUM_FEATURES 3\n\n")
        
        f.write("const char word_labels[NUM_WORDS][8] = {")
        f.write(", ".join([f'"{w}"' for w in WORDS]))
        f.write("};\n\n")
        
        f.write("const uint8_t frame_weights[NUM_WINDOWS] PROGMEM = {5, 8, 10, 12, 15, 15, 12, 10, 8, 5};\n\n")
        
        f.write("const uint8_t word_templates[NUM_WORDS][NUM_WINDOWS][NUM_FEATURES] PROGMEM = {\n")
        for w_idx, word in enumerate(WORDS):
            f.write(f"    // [{w_idx}] {word}\n")
            f.write("    {\n")
            
            seq = templates[word]
            for i in range(NUM_WINDOWS):
                e_val = int(min(max(seq[i, 0] * 255.0, 0), 255))
                z_val = int(min(max(seq[i, 1] * 255.0, 0), 255))
                hp_val = int(min(max(seq[i, 2] * 255.0, 0), 255))
                
                f.write("        {" + str(e_val) + ", " + str(z_val) + ", " + str(hp_val) + "}")
                
                if i < NUM_WINDOWS - 1:
                    f.write(",")
                f.write("\n")
                
            f.write("    }")
            if w_idx < len(WORDS) - 1:
                f.write(",")
            f.write("\n")
        f.write("};\n\n#endif // TEMPLATES_H\n")

def trim_silence(signal, frame_length=160, click_blind_frames=12, noise_frames=5):
    num_frames = len(signal) // frame_length
    energies = np.array([np.sum(signal[i*frame_length : (i+1)*frame_length]**2) for i in range(num_frames)])
    
    if len(energies) <= click_blind_frames:
        return signal 
        
    valid_energies = energies[click_blind_frames:]
    sorted_energies = np.sort(valid_energies)
    noise_floor = np.mean(sorted_energies[:noise_frames])
    
    dynamic_threshold = noise_floor * NOISE_MULT
    relative_min = np.max(valid_energies) * 0.005
    min_threshold = max(relative_min, 20.0) 
    
    actual_threshold = max(dynamic_threshold, min_threshold)
    active_valid_frames = np.where(valid_energies > actual_threshold)[0]
    
    if len(active_valid_frames) == 0:
        return signal 
        
    start_frame = max(click_blind_frames, active_valid_frames[0] + click_blind_frames - PAD_FRAMES)
    end_frame = active_valid_frames[-1] + click_blind_frames + PAD_FRAMES
    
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
            
        energy = np.mean(window ** 2) 
        signs = np.sign(window)
        zcr = (np.sum(np.abs(np.diff(signs))) / 2) / len(window) 
        
        diff_window = np.diff(window)
        hp_energy = np.mean(diff_window ** 2) if len(diff_window) > 0 else 0.0
            
        hp_ratio = hp_energy / (energy + 0.001) 
        sequence.append([energy, zcr, hp_ratio])
        
    sequence = np.array(sequence)
    
    if np.max(sequence[:, 0]) > 0:
        sequence[:, 0] /= np.max(sequence[:, 0])
        
    for i in range(NUM_WINDOWS):
        if sequence[i, 0] < GATE_THRESH:
            sequence[i, 1] = 0.0  
            sequence[i, 2] = 0.0  
            
    sequence[:, 2] = np.clip(sequence[:, 2] / 4.0, 0.0, 1.0)
    return sequence

def calculate_dtw_distance(seq1, seq2, window=3):
    n, m = len(seq1), len(seq2)
    dtw_matrix = np.full((n + 1, m + 1), float('inf'))
    dtw_matrix[0, 0] = 0
    w_e = 1.0
    
    for i in range(1, n + 1):
        start_j = max(1, i - window)
        end_j = min(m + 1, i + window + 1)
        
        for j in range(start_j, end_j):
            cost = ((w_e * (seq1[i-1, 0] - seq2[j-1, 0]))**2 + 
                    (W_ZCR * (seq1[i-1, 1] - seq2[j-1, 1]))**2 +
                    (W_HP * (seq1[i-1, 2] - seq2[j-1, 2]))**2)
            
            cost *= FRAME_WEIGHTS[i-1]
            
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j], 
                                          dtw_matrix[i, j-1], 
                                          dtw_matrix[i-1, j-1])
                                          
    return dtw_matrix[n, m]

# --- 3. Main Execution Pipeline ---
def build_and_test():
    raw_train_data = {}
    
    print("--- PASS 1: Extracting Training Data ---")
    for word in WORDS:
        word_sequences = []
        for i in range(1, NUM_TRAIN_SAMPLES + 1):
            filename = f"{word}_{i}.wav"
            if os.path.exists(filename):
                rate, data = wavfile.read(filename)
                seq = extract_raw_sequence(data) 
                word_sequences.append(seq)
                
        if word_sequences:
            raw_train_data[word] = np.array(word_sequences)

    print("\n--- PASS 2: Building Templates (Medoid Selection) ---")
    templates = {}
    for word, sequences in raw_train_data.items():
        num_samples = len(sequences)
        if num_samples == 1:
            templates[word] = sequences[0]
            continue
            
        min_total_distance = float('inf')
        best_medoid_idx = 0
        
        for i in range(num_samples):
            total_distance = 0
            for j in range(num_samples):
                if i != j:
                    total_distance += calculate_dtw_distance(sequences[i], sequences[j])
                    
            if total_distance < min_total_distance:
                min_total_distance = total_distance
                best_medoid_idx = i
                
        templates[word] = sequences[best_medoid_idx]
        
    print("\n--- PASS 2.5: Measuring Inter-Word Template Similarities ---")
    template_pairs = combinations(templates.keys(), 2)
    for word1, word2 in template_pairs:
        template1 = templates[word1]
        template2 = templates[word2]
        total_distance = calculate_dtw_distance(template1, template2)
        print(f"Distance between [{word1}] and [{word2}]: {total_distance:.4f}")

    print("\n--- PASS 3: Testing with Sequence Matching ---")
    expected_labels = ["START", "ON", "RIGHT", "LEFT", "START", "ON", "RIGHT", "LEFT", "START", "ON", "RIGHT", "LEFT"] + ["UP"]*3 + ["DOWN"]*3 + ["OPEN"]*3 + ["CLOSE"]*3
    correct_predictions = 0

    for i in range(1, NUM_TEST_SAMPLES + 1):
        filename = f"ON_TEST/TEST_{i}.wav"
        if os.path.exists(filename):
            rate, data = wavfile.read(filename)
            test_seq = extract_raw_sequence(data)
            
            min_distance = float('inf')
            predicted_word = "UNKNOWN"
            
            for word, template_seq in templates.items():
                total_distance = calculate_dtw_distance(test_seq, template_seq)
                
                if total_distance < min_distance:
                    min_distance = total_distance
                    predicted_word = word
                    
            expected_word = expected_labels[i - 1]
            if predicted_word == expected_word:
                correct_predictions += 1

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
                    print(f"  [WARNING] Training Failed: {filename} - Predicted: {predicted_word}")

    train_accuracy = (correct_train_predictions / total_train_samples) * 100
    print(f"--- TRAINING ACCURACY: {train_accuracy:.2f}% ({correct_train_predictions}/{total_train_samples}) ---")
    
    export_templates_to_c(templates)

if __name__ == "__main__":
    build_and_test()