import os
import numpy as np
from scipy.io import wavfile

# Configuration for Prototype
WORDS = ["ON", "LEFT", "START", "RIGHT"]
NUM_SAMPLES = 8
FRAME_SIZE = 160  # 20ms frame at 8kHz sampling rate

def compute_features(signal):
    # 1. Remove DC Offset
    # ADC outputs 0-255 (uint8). Center the signal around 0.
    signal = signal.astype(float) - 128.0
    
    num_frames = len(signal) // FRAME_SIZE
    energies = []
    zcrs = []
    
    for i in range(num_frames):
        # Extract the current 20ms frame
        frame = signal[i*FRAME_SIZE : (i+1)*FRAME_SIZE]
        
        # 2. Short-time Energy: Sum of the squared samples
        energy = np.sum(frame ** 2)
        energies.append(energy)
        
        # 3. Zero Crossing Rate (ZCR): Count sign changes
        # np.sign returns -1, 0, or 1. np.diff finds the difference between adjacent elements.
        signs = np.sign(frame)
        zcr = np.sum(np.abs(np.diff(signs))) / 2
        zcrs.append(zcr)
        
    # Return the average energy and zcr across all frames in this single audio file
    return np.mean(energies), np.mean(zcrs)

def generate_header():
    templates = []
    
    for word in WORDS:
        word_features = []
        for i in range(1, NUM_SAMPLES + 1):
            filename = f"{word}_{i}.wav"
            
            if os.path.exists(filename):
                rate, data = wavfile.read(filename)
                
                # Verify we are reading the correct format
                if rate != 8000:
                    print(f"Warning: {filename} is not 8kHz. Rate is {rate}")
                
                e, z = compute_features(data)
                word_features.append([e, z])
            else:
                print(f"Error: {filename} not found in the directory.")
        
        # Average the 8 samples to create the master template for this word
        if word_features:
            avg_template = np.mean(word_features, axis=0)
            templates.append(avg_template)
        else:
            templates.append([0.0, 0.0])
            
    # 4. Export to C Header File
    with open("word_templates.h", "w") as f:
        f.write("#ifndef WORD_TEMPLATES_H\n")
        f.write("#define WORD_TEMPLATES_H\n\n")
        f.write("// Features Array Index: [Average Energy, Average ZCR]\n")
        f.write(f"const float word_templates[{len(WORDS)}][2] = {{\n")
        
        for i, word in enumerate(WORDS):
            e, z = templates[i]
            # Format output as a C array row
            f.write(f"    {{{e:.2f}, {z:.2f}}}, // {word}\n")
            
        f.write("};\n\n")
        f.write("#endif // WORD_TEMPLATES_H\n")
        
    print("Successfully generated word_templates.h")

if __name__ == "__main__":
    generate_header()