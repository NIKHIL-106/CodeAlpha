import torch
import torch.nn as nn
import os
import sys
import numpy as np
from PIL import Image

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

def draw_ascii_image(arr, size=28):
    """Draws a 28x28 image using ASCII pixels in the console."""
    print("\n" + "-" * (size * 2 + 3))
    print(" " * 6 + "ASCII CHARACTER PIXEL MAP (28 x 28)")
    print("-" * (size * 2 + 3))
    
    # Pixel scale
    chars = [' ', '.', '*', '#', '@']
    
    for r in range(size):
        row_str = " | "
        for c in range(size):
            val = arr[r, c]
            # Map float value 0..1 to 0..4
            idx = int(np.clip(val * 4, 0, 4))
            # Double characters horizontally to make the aspect ratio square
            row_str += chars[idx] * 2
        print(row_str + " |")
        
    print("-" * (size * 2 + 3) + "\n")

def main():
    clear_screen()
    print("=" * 65)
    print("        HANDWRITTEN CHARACTER RECOGNITION TERMINAL PREDICTOR     ")
    print("=" * 65)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    model_path = os.path.join(models_dir, "mnist_cnn_model.pth")
    data_dir = os.path.join(base_dir, "data", "characters")
    
    if not os.path.exists(model_path):
        print("\n[!] Error: PyTorch model weights not found!")
        print("Please run the 'handwritten_character_recognition.ipynb' Jupyter notebook first")
        print("to generate the dataset, train the CNN, and serialize the weights.")
        print(f"Expected file at: {model_path}\n")
        sys.exit(1)
        
    chars = [str(i) for i in range(10)] + [chr(c) for c in range(ord('A'), ord('K'))]
    
    # Load model
    try:
        model = CharacterCNN(num_classes=20)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        print("[*] Successfully loaded PyTorch CharacterCNN weights.\n")
    except Exception as e:
        print(f"[!] Error loading model: {e}")
        sys.exit(1)
        
    # Check data directory
    if not os.path.exists(data_dir):
        print(f"[!] Error: Characters directory not found at {data_dir}")
        sys.exit(1)
        
    # Select sample to predict
    print("Select a character class to test:")
    for idx, c in enumerate(chars):
        print(f"  {idx+1:2d}) Class '{c}'", end="    " if (idx + 1) % 4 != 0 else "\n")
    print()
    
    choice = get_input("\nChoose class number [1-20]", int, default=1, options=list(range(1, 21)))
    selected_char = chars[choice-1]
    
    # List samples inside selected char folder
    char_folder = os.path.join(data_dir, selected_char)
    sample_files = sorted([f for f in os.listdir(char_folder) if f.endswith('.png')])
    
    if not sample_files:
        print(f"[!] Error: No samples found in {char_folder}")
        sys.exit(1)
        
    # Select sample index (0 to 49)
    sample_idx = get_input(f"Select sample index for class '{selected_char}' [0-49]", int, default=0, options=list(range(50)))
    file_path = os.path.join(char_folder, sample_files[sample_idx])
    
    # Load image
    print(f"\n[*] Loading image: {selected_char}/{sample_files[sample_idx]}")
    try:
        img = Image.open(file_path)
        arr = np.array(img, dtype=float) / 255.0 # Scale to 0..1
    except Exception as e:
        print(f"[!] Error loading image: {e}")
        sys.exit(1)
        
    # Draw ASCII image
    draw_ascii_image(arr)
    
    # Reshape for PyTorch CNN: (batch_size=1, channels=1, height=28, width=28)
    input_tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0].numpy()
        
    # Sort top 5 candidate predictions
    top_indices = np.argsort(probabilities)[::-1][:5]
    
    # Display results
    print("=" * 55)
    print("                   CLASSIFICATION RESULT                 ")
    print("=" * 55)
    
    for rank, idx in enumerate(top_indices):
        label = chars[idx]
        prob = probabilities[idx]
        percentage = prob * 100
        bar_length = int(prob * 20)
        bar = "#" * bar_length + "-" * (20 - bar_length)
        prefix = " >>> " if rank == 0 else "  -  "
        print(f"{prefix}Class '{label}': [{bar}] {percentage:.2f}%")
        
    print("-" * 55)
    detected = chars[top_indices[0]]
    print(f" >>> DETECTED CHARACTER: [  {detected}  ]")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
