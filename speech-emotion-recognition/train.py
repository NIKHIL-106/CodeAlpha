import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split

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

def generate_synthetic_audio(emotion, duration=2.0, sr=16000):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    noise = np.random.normal(0, 0.05, len(t))
    
    if emotion == "happy":
        base_freq = 250
        vibrato = 15 * np.sin(2 * np.pi * 6 * t)
        carrier = np.sin(2 * np.pi * (base_freq * t + vibrato))
        envelope = (1 + np.sin(2 * np.pi * 1.5 * t)) * 0.3 + 0.3
        signal = carrier * envelope + noise * 0.1
        
    elif emotion == "angry":
        base_freq = 320
        jitter = 50 * np.sin(2 * np.pi * 30 * t) * np.random.normal(0, 0.5, len(t))
        carrier = np.sin(2 * np.pi * (base_freq * t + jitter))
        envelope = 0.7 * np.ones_like(t)
        signal = carrier * envelope + noise * 0.3
        
    elif emotion == "sad":
        base_freq = 120
        carrier = np.sin(2 * np.pi * base_freq * t)
        envelope = 0.25 * np.exp(-t)
        signal = carrier * envelope + noise * 0.02
        
    elif emotion == "calm":
        base_freq = 160
        carrier = np.sin(2 * np.pi * base_freq * t)
        envelope = 0.3 * np.ones_like(t)
        signal = carrier * envelope + noise * 0.03
        
    else:
        signal = noise
        
    signal = signal / np.max(np.abs(signal)) * 0.9
    return signal

def extract_features(file_path, max_pad=80):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    
    if mfcc.shape[1] < max_pad:
        pad_width = max_pad - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad]
        
    return mfcc

def main():
    print("=" * 50)
    print("     TRAINING PIPELINE: SPEECH EMOTION CNN      ")
    print("=" * 50)
    
    # 1. Generate audio
    raw_dir = os.path.join("data", "raw_audio")
    os.makedirs(raw_dir, exist_ok=True)
    
    emotions = ["happy", "angry", "sad", "calm"]
    samples_per_emotion = 100
    
    print("\n[*] Generating synthetic audio database (WAV files)...")
    for emotion in emotions:
        for s in range(samples_per_emotion):
            y = generate_synthetic_audio(emotion)
            filename = os.path.join(raw_dir, f"{emotion}_{s:03d}.wav")
            sf.write(filename, y, 16000)
    print(f"[+] Successfully generated {samples_per_emotion * len(emotions)} WAV files in {raw_dir}")
    
    # 2. Extract features
    print("\n[*] Extracting MFCC spectrograms...")
    X_features = []
    y_labels = []
    emotion_to_label = {"happy": 0, "angry": 1, "sad": 2, "calm": 3}
    
    for emotion, label in emotion_to_label.items():
        for s in range(samples_per_emotion):
            filepath = os.path.join(raw_dir, f"{emotion}_{s:03d}.wav")
            mfcc = extract_features(filepath)
            X_features.append(mfcc)
            y_labels.append(label)
            
    X_features = np.array(X_features)
    y_labels = np.array(y_labels)
    print(f"[+] Extracted features matrix: {X_features.shape}")
    
    # Save a CSV summaries
    df_features = pd.DataFrame([f.flatten() for f in X_features])
    df_features['label'] = y_labels
    df_features.to_csv(os.path.join("data", "processed_features.csv"), index=False)
    print("[+] Saved processed features summary to data/processed_features.csv")
    
    # 3. Train split
    X_train, X_test, y_train, y_test = train_test_split(X_features, y_labels, test_size=0.2, random_state=42, stratify=y_labels)
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 4. Train
    print("\n[*] Initializing PyTorch CNN model...")
    model = EmotionCNN(num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    epochs = 25
    
    print("[*] Training model over 25 epochs...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * X_batch.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Test Loss
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for X_val, y_val in test_loader:
                outputs = model(X_val)
                loss = criterion(outputs, y_val)
                val_loss += loss.item() * X_val.size(0)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == y_val).sum().item()
                total += y_val.size(0)
        val_loss /= len(test_loader.dataset)
        accuracy = (correct / total) * 100
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Test Loss: {val_loss:.4f} | Accuracy: {accuracy:.2f}%")
            
    # Save model
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "cnn_emotion_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\n[+] PyTorch model weights saved to {model_path}!")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()
