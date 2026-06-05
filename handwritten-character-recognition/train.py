import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import train_test_split

class CharacterCNN(nn.Module):
    def __init__(self, num_classes=20):
        super(CharacterCNN, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        self.fc_layer = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        out = self.conv_layer(x)
        out = out.view(out.size(0), -1)
        out = self.fc_layer(out)
        return out

def generate_synthetic_character(char, font_path="C:\\Windows\\Fonts\\arial.ttf", size=28):
    img = Image.new('L', (size, size), color=0)
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype(font_path, size=20)
    except IOError:
        font = ImageFont.load_default()
        
    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
    w, h = right - left, bottom - top
    
    x = (size - w) // 2 - left
    y = (size - h) // 2 - top
    
    dx = np.random.randint(-3, 4)
    dy = np.random.randint(-3, 4)
    
    draw.text((x + dx, y + dy), char, fill=255, font=font)
    
    angle = np.random.uniform(-15, 15)
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR)
    
    arr = np.array(img, dtype=float)
    noise = np.random.normal(0, 15, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return arr

def main():
    print("=" * 50)
    print("   TRAINING PIPELINE: HANDWRITTEN CHARACTER CNN   ")
    print("=" * 50)
    
    # Set up folders
    data_dir = os.path.join("data", "characters")
    os.makedirs(data_dir, exist_ok=True)
    
    chars = [str(i) for i in range(10)] + [chr(c) for c in range(ord('A'), ord('K'))]
    samples_per_class = 50
    
    # 1. Generate PNGs
    print("\n[*] Generating EMNIST-style PNG dataset...")
    for char in chars:
        char_folder = os.path.join(data_dir, char)
        os.makedirs(char_folder, exist_ok=True)
        for s in range(samples_per_class):
            arr = generate_synthetic_character(char)
            img = Image.fromarray(arr)
            img.save(os.path.join(char_folder, f"sample_{s:03d}.png"))
    print(f"[+] Successfully generated {samples_per_class * len(chars)} images under {data_dir}")
    
    # 2. Load and scale
    print("\n[*] Loading and preprocessing images...")
    X_images = []
    y_labels = []
    char_to_label = {char: idx for idx, char in enumerate(chars)}
    
    for char in chars:
        char_folder = os.path.join(data_dir, char)
        for s in range(samples_per_class):
            img_path = os.path.join(char_folder, f"sample_{s:03d}.png")
            img = Image.open(img_path)
            arr = np.array(img, dtype=float) / 255.0
            X_images.append(arr)
            y_labels.append(char_to_label[char])
            
    X_images = np.array(X_images)
    y_labels = np.array(y_labels)
    print(f"[+] Features shape: {X_images.shape} | Labels shape: {y_labels.shape}")
    
    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_images, y_labels, test_size=0.2, random_state=42, stratify=y_labels)
    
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
    model = CharacterCNN(num_classes=20)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002)
    epochs = 20
    
    print("[*] Training CNN over 20 epochs...")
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
        
        # Test accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_val, y_val in test_loader:
                outputs = model(X_val)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == y_val).sum().item()
                total += y_val.size(0)
        accuracy = (correct / total) * 100
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")
            
    # Save weights
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "mnist_cnn_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\n[+] PyTorch model weights saved to {model_path}!")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()
