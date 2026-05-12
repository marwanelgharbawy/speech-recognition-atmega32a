import serial
import numpy as np
from scipy.io import wavfile

PORT = 'COM5'
BAUD_RATE = 115200
SAMPLE_RATE = 8000
DURATION_SEC = 1
TOTAL_SAMPLES = SAMPLE_RATE * DURATION_SEC

def record_word(ser, filename):
    print(f"\nWaiting for trigger for {filename}... Press the button and speak.")
    
    raw_data = ser.read(TOTAL_SAMPLES)
    print("Recording complete. Processing data...")
    
    # Read the raw buffer directly as uint8
    audio_data_uint8 = np.frombuffer(raw_data, dtype=np.uint8)
    
    # Pass the uint8 array directly to the write function
    wavfile.write(filename, SAMPLE_RATE, audio_data_uint8)
    print(f"Saved successfully as {filename}")

if __name__ == '__main__':
    word_name = "TEST"
    total_samples_needed = 12 + 12
    
    print(f"Opening {PORT} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(PORT, BAUD_RATE, timeout=None)
        
        for sample_number in range(13, total_samples_needed + 1):
            output_filename = f"ON_TEST/{word_name}_{sample_number}.wav"
            record_word(ser, output_filename)
            
        ser.close()
        print("\nAll samples collected successfully.")
        
    except serial.SerialException as e:
        print(f"Error: {e}")
        
        # 1. start
        # 2. on
        # 3. right
        # 4. left
        
        # 5. start
        # 6. on 
        # 7. right
        # 8. left
        
        # 9. start --
        # 10. on
        # 11. right --
        # 12. left
        
        # 13. up --
        # 14. up --
        # 15. up --
        
        # 16. down --
        # 17. down --
        # 18. down --
        
        # 19. open --
        # 20. open --
        # 21. open --
        
        # 22. close --
        # 23. close --
        # 24. close --