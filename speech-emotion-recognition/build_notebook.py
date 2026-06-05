import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Task 2: Speech Emotion Recognition\n",
    "**Objective**: Recognize human emotions (Happy, Angry, Sad, Calm) from speech audio.\n",
    "\n",
    "### Workflow Steps:\n",
    "1. **Synthetic Audio Generation**: Programmatically generate synthetic speech audio signals representing different emotions (Happy, Angry, Sad, Calm) and save them as WAV files.\n",
    "2. **Feature Extraction (MFCCs)**: Load audio files using `librosa` and compute Mel-Frequency Cepstral Coefficients (MFCCs). Pad/truncate MFCC frames to uniform dimensions.\n",
    "3. **Data Splitting**: Split preprocessed MFCC spectrograms into train and test sets.\n",
    "4. **Deep Learning Model (PyTorch 2D CNN)**: Define a Convolutional Neural Network architecture in PyTorch to classify the 2D MFCC spectrograms.\n",
    "5. **Training**: Train the CNN model with PyTorch Cross-Entropy loss and the Adam optimizer.\n",
    "6. **Evaluation**: Compute Accuracy, Precision, Recall, F1-Score, and plot the Confusion Matrix and training loss/accuracy curves.\n",
    "7. **Model Export**: Save the trained PyTorch model."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import librosa\n",
    "import soundfile as sf\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.metrics import classification_report, confusion_matrix\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.optim as optim\n",
    "from torch.utils.data import DataLoader, TensorDataset\n",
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
    "## 1. Synthetic Audio Generation\n",
    "Since public audio emotion datasets (like RAVDESS, TESS, or EMO-DB) can be hundreds of megabytes and require manual downloading, we programmatically model and synthesize audio waveforms representing four human emotions:\n",
    "- **Happy**: High pitch (250Hz base) with vibrato frequency modulation (6Hz) and pulsing amplitude envelope.\n",
    "- **Angry**: Very high pitch (320Hz base) with jitter/shimmer frequency fluctuations and high noise component.\n",
    "- **Sad**: Low pitch (120Hz base) with a decaying, soft amplitude envelope.\n",
    "- **Calm**: Stable moderate-low pitch (160Hz base) with flat, steady amplitude.\n",
    "\n",
    "We generate 100 samples per emotion (400 total) and write them as 16kHz `.wav` files."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def generate_synthetic_audio(emotion, duration=2.0, sr=16000):\n",
    "    t = np.linspace(0, duration, int(sr * duration), endpoint=False)\n",
    "    noise = np.random.normal(0, 0.05, len(t))\n",
    "    \n",
    "    if emotion == \"happy\":\n",
    "        base_freq = 250\n",
    "        vibrato = 15 * np.sin(2 * np.pi * 6 * t)\n",
    "        carrier = np.sin(2 * np.pi * (base_freq * t + vibrato))\n",
    "        envelope = (1 + np.sin(2 * np.pi * 1.5 * t)) * 0.3 + 0.3\n",
    "        signal = carrier * envelope + noise * 0.1\n",
    "        \n",
    "    elif emotion == \"angry\":\n",
    "        base_freq = 320\n",
    "        jitter = 50 * np.sin(2 * np.pi * 30 * t) * np.random.normal(0, 0.5, len(t))\n",
    "        carrier = np.sin(2 * np.pi * (base_freq * t + jitter))\n",
    "        envelope = 0.7 * np.ones_like(t)\n",
    "        signal = carrier * envelope + noise * 0.3\n",
    "        \n",
    "    elif emotion == \"sad\":\n",
    "        base_freq = 120\n",
    "        carrier = np.sin(2 * np.pi * base_freq * t)\n",
    "        envelope = 0.25 * np.exp(-t)\n",
    "        signal = carrier * envelope + noise * 0.02\n",
    "        \n",
    "    elif emotion == \"calm\":\n",
    "        base_freq = 160\n",
    "        carrier = np.sin(2 * np.pi * base_freq * t)\n",
    "        envelope = 0.3 * np.ones_like(t)\n",
    "        signal = carrier * envelope + noise * 0.03\n",
    "        \n",
    "    else:\n",
    "        signal = noise\n",
    "        \n",
    "    # Normalize\n",
    "    signal = signal / np.max(np.abs(signal)) * 0.9\n",
    "    return signal\n",
    "\n",
    "raw_dir = os.path.join(\"data\", \"raw_audio\")\n",
    "os.makedirs(raw_dir, exist_ok=True)\n",
    "\n",
    "emotions = [\"happy\", \"angry\", \"sad\", \"calm\"]\n",
    "samples_per_emotion = 100\n",
    "print(\"Generating synthetic audio waveforms...\")\n",
    "\n",
    "for emotion in emotions:\n",
    "    for s in range(samples_per_emotion):\n",
    "        y = generate_synthetic_audio(emotion)\n",
    "        filename = os.path.join(raw_dir, f\"{emotion}_{s:03d}.wav\")\n",
    "        sf.write(filename, y, 16000)\n",
    "        \n",
    "print(f\"Generated {samples_per_emotion * len(emotions)} audio files inside {raw_dir}!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Feature Extraction (MFCCs)\n",
    "Using `librosa`, we extract 20 Mel-Frequency Cepstral Coefficients (MFCCs) from each audio file. Because audio files can vary slightly in length, we pad or truncate the MFCC outputs to a uniform width of 80 frames (representing shape `(20, 80)`)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def extract_features(file_path, max_pad=80):\n",
    "    y, sr = librosa.load(file_path, sr=16000)\n",
    "    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)\n",
    "    \n",
    "    if mfcc.shape[1] < max_pad:\n",
    "        pad_width = max_pad - mfcc.shape[1]\n",
    "        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')\n",
    "    else:\n",
    "        mfcc = mfcc[:, :max_pad]\n",
    "        \n",
    "    return mfcc\n",
    "\n",
    "X_features = []\n",
    "y_labels = []\n",
    "emotion_to_label = {\"happy\": 0, \"angry\": 1, \"sad\": 2, \"calm\": 3}\n",
    "\n",
    "print(\"Extracting Mel-Frequency Cepstral Coefficients (MFCCs)...\")\n",
    "for emotion, label in emotion_to_label.items():\n",
    "    for s in range(samples_per_emotion):\n",
    "        filepath = os.path.join(raw_dir, f\"{emotion}_{s:03d}.wav\")\n",
    "        mfcc = extract_features(filepath)\n",
    "        X_features.append(mfcc)\n",
    "        y_labels.append(label)\n",
    "        \n",
    "X_features = np.array(X_features)\n",
    "y_labels = np.array(y_labels)\n",
    "\n",
    "print(f\"MFCC features matrix shape: {X_features.shape}\")\n",
    "print(f\"Labels matrix shape: {y_labels.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Data Splitting\n",
    "We split the MFCC datasets into an 80% train and 20% test partition, reshaped into PyTorch format (batch, channel, height, width) -> `(N, 1, 20, 80)`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(X_features, y_labels, test_size=0.2, random_state=42, stratify=y_labels)\n",
    "\n",
    "# Add channel dimension\n",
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
    "## 4. PyTorch 2D CNN Architecture\n",
    "We define a 2D Convolutional Neural Network that accepts the `(1, 20, 80)` input. It features alternating `Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, and `Dropout` layers, followed by a linear classification head."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "class EmotionCNN(nn.Module):\n",
    "    def __init__(self, num_classes=4):\n",
    "        super(EmotionCNN, self).__init__()\n",
    "        self.conv_layer = nn.Sequential(\n",
    "            # Block 1: Input (1, 20, 80) -> Output (16, 10, 40)\n",
    "            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),\n",
    "            nn.BatchNorm2d(16),\n",
    "            nn.ReLU(),\n",
    "            nn.MaxPool2d(kernel_size=2, stride=2),\n",
    "            \n",
    "            # Block 2: Input (16, 10, 40) -> Output (32, 5, 20)\n",
    "            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),\n",
    "            nn.BatchNorm2d(32),\n",
    "            nn.ReLU(),\n",
    "            nn.MaxPool2d(kernel_size=2, stride=2),\n",
    "            nn.Dropout(0.25)\n",
    "        )\n",
    "        self.fc_layer = nn.Sequential(\n",
    "            nn.Linear(32 * 5 * 20, 64),\n",
    "            nn.ReLU(),\n",
    "            nn.Dropout(0.5),\n",
    "            nn.Linear(64, num_classes)\n",
    "        )\n",
    "        \n",
    "    def forward(self, x):\n",
    "        out = self.conv_layer(x)\n",
    "        out = out.view(out.size(0), -1)\n",
    "        out = self.fc_layer(out)\n",
    "        return out\n",
    "\n",
    "model = EmotionCNN(num_classes=4)\n",
    "print(model)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Model Training\n",
    "We train the model using Cross-Entropy Loss and the Adam optimizer over 25 epochs."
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
    "epochs = 25\n",
    "\n",
    "train_losses = []\n",
    "val_losses = []\n",
    "\n",
    "print(\"Training PyTorch CNN...\")\n",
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
    "    # Validation Loss\n",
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
    "        \n",
    "print(\"Training completed successfully!\")"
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
    "plt.title('CNN Train vs Test Loss curves', fontsize=14, fontweight='bold')\n",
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
    "emotions_list = [\"Happy\", \"Angry\", \"Sad\", \"Calm\"]\n",
    "print(\"Classification Report:\\n\")\n",
    "print(classification_report(all_targets, all_preds, target_names=emotions_list))\n",
    "\n",
    "cm = confusion_matrix(all_targets, all_preds)\n",
    "plt.figure(figsize=(8, 6))\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=emotions_list, yticklabels=emotions_list, annot_kws={\"size\": 13})\n",
    "plt.title('Emotion Recognition CNN Confusion Matrix', fontsize=14, fontweight='bold')\n",
    "plt.xlabel('Predicted Emotion', fontsize=12)\n",
    "plt.ylabel('True Emotion', fontsize=12)\n",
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
    "model_path = os.path.join(models_dir, \"cnn_emotion_model.pth\")\n",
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

output_file = os.path.join("d:\\summer\\internships\\CodeAlpha\\speech-emotion-recognition", "speech_emotion_recognition.ipynb")
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print(f"Jupyter Notebook file successfully built at {output_file}")
