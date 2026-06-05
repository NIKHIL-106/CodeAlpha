import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Task 3: Handwritten Character Recognition\n",
    "**Objective**: Identify handwritten characters or alphabets (MNIST/EMNIST simulation).\n",
    "\n",
    "### Workflow Steps:\n",
    "1. **Synthetic Character Synthesis**: Render alphanumeric characters ('0'-'9' and 'A'-'J') into 28x28 grayscale images using Pillow, applying random rotations, translations, and noise to simulate handwritten styles.\n",
    "2. **Preprocessing**: Load character PNG files, normalize pixel values to `0.0..1.0`, and compile dataset.\n",
    "3. **Data Splitting**: Split data into train and test partitions.\n",
    "4. **PyTorch CNN Model**: Define a 2D Convolutional Neural Network that accepts single-channel 28x28 inputs.\n",
    "5. **Model Training**: Train the model over 20 epochs using Cross-Entropy loss and the Adam optimizer.\n",
    "6. **Evaluation**: Generate the classification report and plot training curves and the Confusion Matrix heatmap.\n",
    "7. **Model Serialization**: Save the trained model weights for CLI predictor integration."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.optim as optim\n",
    "from torch.utils.data import DataLoader, TensorDataset\n",
    "import os\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from PIL import Image, ImageDraw, ImageFont\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.metrics import classification_report, confusion_matrix\n",
    "\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "print(\"Libraries imported successfully!\")\n",
    "print(\"PyTorch available version:\", torch.__version__)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Synthetic Character Dataset Generation\n",
    "Using Pillow, we render character symbols ('0'-'9' and 'A'-'J') into 28x28 grayscale PNG images. To simulate handwritten variance, we introduce random pixel offsets, random rotation (-15 to 15 degrees), and Gaussian pixel noise. We create 50 samples per class (1,000 images total)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def generate_synthetic_character(char, font_path=\"C:\\\\Windows\\\\Fonts\\\\arial.ttf\", size=28):\n",
    "    img = Image.new('L', (size, size), color=0)\n",
    "    draw = ImageDraw.Draw(img)\n",
    "    \n",
    "    try:\n",
    "        font = ImageFont.truetype(font_path, size=20)\n",
    "    except IOError:\n",
    "        font = ImageFont.load_default()\n",
    "        \n",
    "    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)\n",
    "    w, h = right - left, bottom - top\n",
    "    \n",
    "    x = (size - w) // 2 - left\n",
    "    y = (size - h) // 2 - top\n",
    "    \n",
    "    dx = np.random.randint(-3, 4)\n",
    "    dy = np.random.randint(-3, 4)\n",
    "    \n",
    "    draw.text((x + dx, y + dy), char, fill=255, font=font)\n",
    "    \n",
    "    angle = np.random.uniform(-15, 15)\n",
    "    img = img.rotate(angle, resample=Image.Resampling.BILINEAR)\n",
    "    \n",
    "    arr = np.array(img, dtype=float)\n",
    "    noise = np.random.normal(0, 15, arr.shape)\n",
    "    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)\n",
    "    \n",
    "    return arr\n",
    "\n",
    "data_dir = os.path.join(\"data\", \"characters\")\n",
    "os.makedirs(data_dir, exist_ok=True)\n",
    "\n",
    "chars = [str(i) for i in range(10)] + [chr(c) for c in range(ord('A'), ord('K'))]\n",
    "samples_per_class = 50\n",
    "print(\"Generating synthetic character images...\")\n",
    "\n",
    "for char in chars:\n",
    "    char_folder = os.path.join(data_dir, char)\n",
    "    os.makedirs(char_folder, exist_ok=True)\n",
    "    for s in range(samples_per_class):\n",
    "        arr = generate_synthetic_character(char)\n",
    "        img = Image.fromarray(arr)\n",
    "        img.save(os.path.join(char_folder, f\"sample_{s:03d}.png\"))\n",
    "        \n",
    "print(f\"Successfully generated {samples_per_class * len(chars)} images inside {data_dir}!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load and Preprocess Dataset\n",
    "We load each PNG file, scale the pixel intensities to `0.0..1.0`, and bundle them into feature and label arrays."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_images = []\n",
    "y_labels = []\n",
    "char_to_label = {char: idx for idx, char in enumerate(chars)}\n",
    "\n",
    "print(\"Loading PNG files and scaling pixel intensities...\")\n",
    "for char in chars:\n",
    "    char_folder = os.path.join(data_dir, char)\n",
    "    for s in range(samples_per_class):\n",
    "        img_path = os.path.join(char_folder, f\"sample_{s:03d}.png\")\n",
    "        img = Image.open(img_path)\n",
    "        arr = np.array(img, dtype=float) / 255.0\n",
    "        X_images.append(arr)\n",
    "        y_labels.append(char_to_label[char])\n",
    "        \n",
    "X_images = np.array(X_images)\n",
    "y_labels = np.array(y_labels)\n",
    "\n",
    "print(f\"Feature matrix shape: {X_images.shape}\")\n",
    "print(f\"Label array shape: {y_labels.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Data Partitioning\n",
    "We split the dataset into train (80%) and test (20%) sets, structured as PyTorch tensors with shape `(N, 1, 28, 28)`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(X_images, y_labels, test_size=0.2, random_state=42, stratify=y_labels)\n",
    "\n",
    "X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)\n",
    "y_train_t = torch.tensor(y_train, dtype=torch.long)\n",
    "X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)\n",
    "y_test_t = torch.tensor(y_test, dtype=torch.long)\n",
    "\n",
    "train_dataset = TensorDataset(X_train_t, y_train_t)\n",
    "test_dataset = TensorDataset(X_test_t, y_test_t)\n",
    "\n",
    "train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)\n",
    "test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)\n",
    "\n",
    "print(f\"Train tensor shape: {X_train_t.shape}\")\n",
    "print(f\"Test tensor shape: {X_test_t.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. PyTorch Convolutional Neural Network (CNN)\n",
    "We define the 2D CNN mapping the `(1, 28, 28)` character grid to 20 classes."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "class CharacterCNN(nn.Module):\n",
    "    def __init__(self, num_classes=20):\n",
    "        super(CharacterCNN, self).__init__()\n",
    "        self.conv_layer = nn.Sequential(\n",
    "            # Block 1: Input (1, 28, 28) -> Output (16, 14, 14)\n",
    "            nn.Conv2d(1, 16, kernel_size=3, padding=1),\n",
    "            nn.BatchNorm2d(16),\n",
    "            nn.ReLU(),\n",
    "            nn.MaxPool2d(kernel_size=2, stride=2),\n",
    "            \n",
    "            # Block 2: Input (16, 14, 14) -> Output (32, 7, 7)\n",
    "            nn.Conv2d(16, 32, kernel_size=3, padding=1),\n",
    "            nn.BatchNorm2d(32),\n",
    "            nn.ReLU(),\n",
    "            nn.MaxPool2d(kernel_size=2, stride=2),\n",
    "            nn.Dropout(0.25)\n",
    "        )\n",
    "        self.fc_layer = nn.Sequential(\n",
    "            nn.Linear(32 * 7 * 7, 128),\n",
    "            nn.ReLU(),\n",
    "            nn.Dropout(0.5),\n",
    "            nn.Linear(128, num_classes)\n",
    "        )\n",
    "        \n",
    "    def forward(self, x):\n",
    "        out = self.conv_layer(x)\n",
    "        out = out.view(out.size(0), -1)\n",
    "        out = self.fc_layer(out)\n",
    "        return out\n",
    "\n",
    "model = CharacterCNN(num_classes=20)\n",
    "print(model)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Model Training\n",
    "We train the model using Cross-Entropy Loss and the Adam optimizer over 20 epochs."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "criterion = nn.CrossEntropyLoss()\n",
    "optimizer = optim.Adam(model.parameters(), lr=0.002)\n",
    "epochs = 20\n",
    "\n",
    "train_losses = []\n",
    "val_losses = []\n",
    "\n",
    "print(\"Training PyTorch CharacterCNN...\")\n",
    "for epoch in range(epochs):\n",
    "    model.train()\n",
    "    running_loss = 0.0\n",
    "    for X_batch, y_batch in train_loader:\n",
    "        optimizer.zero_grad()\n",
    "        outputs = model(X_batch)\n",
    "        loss = criterion(outputs, y_batch)\n",
    "        loss.backward()\n",
    "        optimizer.step()\n",
    "        running_loss += loss.item() * X_batch.size(0)\n",
    "        \n",
    "    epoch_loss = running_loss / len(train_loader.dataset)\n",
    "    train_losses.append(epoch_loss)\n",
    "    \n",
    "    # Test Loss\n",
    "    model.eval()\n",
    "    val_loss = 0.0\n",
    "    with torch.no_grad():\n",
    "        for X_val, y_val in test_loader:\n",
    "            outputs = model(X_val)\n",
    "            loss = criterion(outputs, y_val)\n",
    "            val_loss += loss.item() * X_val.size(0)\n",
    "    val_loss /= len(test_loader.dataset)\n",
    "    val_losses.append(val_loss)\n",
    "    \n",
    "    if (epoch + 1) % 5 == 0 or epoch == 0:\n",
    "        print(f\"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Test Loss: {val_loss:.4f}\")\n",
    "\n",
    "print(\"Training complete!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Plotting Loss Curves"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(10, 6))\n",
    "plt.plot(train_losses, label='Train Loss', linewidth=2.5)\n",
    "plt.plot(val_losses, label='Test Loss', linewidth=2.5)\n",
    "plt.title('CharacterCNN Train vs Test Loss Curves', fontsize=14, fontweight='bold')\n",
    "plt.xlabel('Epochs', fontsize=12)\n",
    "plt.ylabel('Loss', fontsize=12)\n",
    "plt.legend(fontsize=11)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Model Assessment & Confusion Matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "model.eval()\n",
    "all_preds = []\n",
    "all_targets = []\n",
    "\n",
    "with torch.no_grad():\n",
    "    for X_batch, y_batch in test_loader:\n",
    "        outputs = model(X_batch)\n",
    "        preds = torch.argmax(outputs, dim=1)\n",
    "        all_preds.extend(preds.cpu().numpy())\n",
    "        all_targets.extend(y_batch.cpu().numpy())\n",
    "        \n",
    "print(\"Classification Report:\\n\")\n",
    "print(classification_report(all_targets, all_preds, target_names=chars))\n",
    "\n",
    "cm = confusion_matrix(all_targets, all_preds)\n",
    "plt.figure(figsize=(12, 10))\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=chars, yticklabels=chars, annot_kws={\"size\": 11})\n",
    "plt.title('Character Recognition Confusion Matrix', fontsize=14, fontweight='bold')\n",
    "plt.xlabel('Predicted Character', fontsize=12)\n",
    "plt.ylabel('True Character', fontsize=12)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Serializing the CNN Weights"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "models_dir = os.path.join(os.getcwd(), \"models\")\n",
    "os.makedirs(models_dir, exist_ok=True)\n",
    "\n",
    "model_path = os.path.join(models_dir, \"mnist_cnn_model.pth\")\n",
    "torch.save(model.state_dict(), model_path)\n",
    "print(f\"Model weights saved successfully to {model_path}!\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

output_file = os.path.join("d:\\summer\\internships\\CodeAlpha\\handwritten-character-recognition", "handwritten_character_recognition.ipynb")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print(f"Jupyter Notebook file successfully built at {output_file}")
