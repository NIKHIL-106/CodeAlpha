import torch
import torch.nn as nn
import os
import sys
import numpy as np
import librosa

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(EmotionCNN, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        self.fc_layer = nn.Sequential(
            nn.Linear(32 * 5 * 20, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        out = self.conv_layer(x)
        out = out.view(out.size(0), -1)
        out = self.fc_layer(out)
        return out

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def get_input(prompt, val_type=int, default=None, options=None):
    prompt_suffix = f" (default: {default})" if default is not None else ""
    if options:
        prompt_suffix += f" Options: {', '.join(map(str, options))}"
        
    while True:
        try:
            user_input = input(f"{prompt}{prompt_suffix}: ").strip()
            if user_input == "" and default is not None:
                return default
            val = val_type(user_input)
            if options and val not in options:
                print(f"Error: Input must be one of the options: {options}")
                continue
            return val
        except ValueError:
            print(f"Error: Invalid input format. Expected {val_type.__name__}.")

def draw_ascii_spectrogram(mfcc, rows=10, cols=60):
    """Draws an ASCII spectrogram in the terminal for visual flair."""
    # Resample or slice MFCC to target dimensions
    h, w = mfcc.shape
    
    # Subsample in time (columns)
    time_indices = np.linspace(0, w - 1, cols, dtype=int)
    # Subsample in frequency (rows)
    freq_indices = np.linspace(0, h - 1, rows, dtype=int)
    
    sub_mfcc = mfcc[freq_indices][:, time_indices]
    
    # Normalize to 0-8 range for ASCII mapping
    min_val = np.min(sub_mfcc)
    max_val = np.max(sub_mfcc)
    if max_val > min_val:
        norm_mfcc = (sub_mfcc - min_val) / (max_val - min_val) * 8
    else:
        norm_mfcc = np.zeros_like(sub_mfcc)
        
    chars = [' ', '.', '-', '=', '+', '*', '#', '%', '@']
    
    print("\n" + "-" * (cols + 14))
    print(" " * 6 + "ASCII MFCC SPECTROGRAM (Frequency vs Time)")
    print("-" * (cols + 14))
    
    # Print frequency bands from high to low
    for r in reversed(range(rows)):
        freq_label = f"Band {r:02d} | "
        row_str = "".join([chars[int(val)] for val in norm_mfcc[r]])
        print(freq_label + row_str + " |")
        
    print("-" * (cols + 14))
    print(" " * 9 + "<- Time Frames (0.0s to 2.0s) ->")
    print("-" * (cols + 14) + "\n")

def main():
    clear_screen()
    print("=" * 65)
    print("          SPEECH EMOTION RECOGNITION TERMINAL PREDICTOR          ")
    print("=" * 65)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    model_path = os.path.join(models_dir, "cnn_emotion_model.pth")
    raw_audio_dir = os.path.join(base_dir, "data", "raw_audio")
    
    if not os.path.exists(model_path):
        print("\n[!] Error: PyTorch model weights not found!")
        print("Please run the 'speech_emotion_recognition.ipynb' Jupyter notebook first")
        print("to generate the dataset, train the CNN, and serialize the weights.")
        print(f"Expected file at: {model_path}\n")
        sys.exit(1)
        
    # Load model
    try:
        model = EmotionCNN(num_classes=4)
        # Load weights on CPU
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        print("[*] Successfully loaded PyTorch EmotionCNN weights.\n")
    except Exception as e:
        print(f"[!] Error loading model: {e}")
        sys.exit(1)
        
    # Check if raw_audio directory exists and has wav files
    wav_files = []
    if os.path.exists(raw_audio_dir):
        wav_files = sorted([f for f in os.listdir(raw_audio_dir) if f.endswith('.wav')])
        
    if not wav_files:
        print("[!] Warning: No generated wav files found in data/raw_audio.")
        file_path = input("Please enter the absolute path to a custom .wav file: ").strip()
        if not os.path.exists(file_path):
            print("[!] Error: File does not exist.")
            sys.exit(1)
    else:
        print("Select a sample .wav file from the database to evaluate:")
        # List some representative samples of each emotion
        samples_to_show = []
        emotions = ["happy", "angry", "sad", "calm"]
        for emotion in emotions:
            emotion_wavs = [f for f in wav_files if f.startswith(emotion)]
            if emotion_wavs:
                # Add first 3 files of each
                samples_to_show.extend(emotion_wavs[:3])
                
        for i, fname in enumerate(samples_to_show):
            print(f"  {i+1:2d}) {fname}")
            
        print(f"  {len(samples_to_show)+1:2d}) Custom file path...")
        
        choice = get_input("Select file [1-13]", int, default=1, options=list(range(1, len(samples_to_show)+2)))
        
        if choice <= len(samples_to_show):
            file_path = os.path.join(raw_audio_dir, samples_to_show[choice-1])
        else:
            file_path = input("\nEnter absolute path to custom .wav file: ").strip()
            if not os.path.exists(file_path):
                print("[!] Error: File does not exist.")
                sys.exit(1)
                
    # Load audio and extract features
    print(f"\n[*] Loading: {os.path.basename(file_path)}")
    try:
        y, sr = librosa.load(file_path, sr=16000)
        # Extract MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        
        # Pad/truncate to 80 frames
        max_pad = 80
        if mfcc.shape[1] < max_pad:
            pad_width = max_pad - mfcc.shape[1]
            mfcc_padded = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc_padded = mfcc[:, :max_pad]
            
    except Exception as e:
        print(f"[!] Error processing audio: {e}")
        sys.exit(1)
        
    # Draw ASCII spectrogram
    draw_ascii_spectrogram(mfcc_padded, rows=12, cols=60)
    
    # Reshape for PyTorch input: (batch_size=1, channel=1, height=20, width=80)
    input_tensor = torch.tensor(mfcc_padded, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0].numpy()
        
    emotions_list = ["Happy", "Angry", "Sad", "Calm"]
    predicted_idx = np.argmax(probabilities)
    predicted_emotion = emotions_list[predicted_idx]
    
    # Display results
    print("=" * 55)
    print("                   CLASSIFICATION RESULT                 ")
    print("=" * 55)
    
    for i, (emotion, prob) in enumerate(zip(emotions_list, probabilities)):
        percentage = prob * 100
        bar_length = int(prob * 20)
        bar = "#" * bar_length + "-" * (20 - bar_length)
        print(f"  {emotion:6s}: [{bar}] {percentage:.2f}%")
        
    print("-" * 55)
    print(f" >>> DETECTED EMOTION: [ {predicted_emotion.upper()} ]")
    
    if predicted_emotion == "Angry":
        print(" Description: High energy, high intensity, rapid frequency shifts.")
    elif predicted_emotion == "Happy":
        print(" Description: High pitch, frequency vibrato, pulsing envelope.")
    elif predicted_emotion == "Sad":
        print(" Description: Low pitch, slow amplitude decay, low volume.")
    elif predicted_emotion == "Calm":
        print(" Description: Stable pitch, steady amplitude, low variance.")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
