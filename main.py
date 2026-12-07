import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
# Points to your train_dataset folder inside Dataset
DATA_DIR = "Dataset/train_dataset" 
OUTPUT_DIR = "outputs"        # Folder to save trained models and plots
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class names matching your exact folder names
CLASS_NAMES = ["downSyndrome", "healthy"]

# ==========================================
# 2. DATA PIPELINE
# ==========================================
def get_dataloaders():
    """Applies transformations and splits dataset into 80% train / 20% val."""
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Directory '{DATA_DIR}' not found. Ensure 'Dataset/train_dataset' exists.")

    full_dataset = datasets.ImageFolder(root=DATA_DIR)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_subset.dataset.transform = train_transforms
    val_subset.dataset.transform = val_transforms

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return train_loader, val_loader

# ==========================================
# 3. MODEL BUILDER (ResNet50 Transfer Learning)
# ==========================================
def build_resnet_model(num_classes=2):
    """Loads pre-trained ResNet50 and replaces classification head."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    # Freeze pre-trained layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head for 2 classes
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    return model

# ==========================================
# 4. TRAINING & EVALUATION ENGINE
# ==========================================
def train_and_evaluate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Operating Device: {DEVICE}")

    train_loader, val_loader = get_dataloaders()
    model = build_resnet_model(num_classes=len(CLASS_NAMES)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0

    print("\n--- Starting Model Training ---")
    for epoch in range(EPOCHS):
        # Training Phase
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            t_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            t_correct += torch.sum(preds == labels.data)
            t_total += labels.size(0)

        train_loss = t_loss / t_total
        train_acc = (t_correct.double() / t_total).item()

        # Validation Phase
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False):
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)

                v_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                v_correct += torch.sum(preds == labels.data)
                v_total += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = v_loss / v_total
        val_acc = (v_correct.double() / v_total).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Checkpoint Best Model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_downsyndrome_resnet50.pth"))

    print(f"\n[SUCCESS] Training Completed! Peak Validation Accuracy: {best_val_acc * 100:.2f}%")

    # Plot Loss & Accuracy Curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(train_losses, label='Train Loss')
    ax[0].plot(val_losses, label='Val Loss')
    ax[0].set_title('Loss Curves')
    ax[0].legend()

    ax[1].plot(train_accs, label='Train Accuracy')
    ax[1].plot(val_accs, label='Val Accuracy')
    ax[1].set_title('Accuracy Curves')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "learning_curves.png"))
    print("[INFO] Saved learning curves to outputs/learning_curves.png")

    # Plot Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    print("[INFO] Saved confusion matrix to outputs/confusion_matrix.png")

# ==========================================
# 5. INFERENCE ON SINGLE TEST IMAGE
# ==========================================
def predict_image(image_path):
    model_path = os.path.join(OUTPUT_DIR, "best_downsyndrome_resnet50.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Model checkpoint not found. Run training first.")
        return

    model = build_resnet_model(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    tensor_img = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)

    predicted_label = CLASS_NAMES[predicted_idx.item()]
    print("\n--- Inference Result ---")
    print(f"Target Image: {image_path}")
    print(f"Prediction:   {predicted_label}")
    print(f"Confidence:   {confidence.item() * 100:.2f}%")

# ==========================================
# 6. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_image(sys.argv[1])
    else:
        train_and_evaluate()