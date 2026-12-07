import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import gradio as gr

# Setup Device and Hyperparameters
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["downSyndrome", "healthy"]
MODEL_PATH = "outputs/best_downsyndrome_resnet50.pth"

# Load Trained ResNet50 Model
def load_model():
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, len(CLASS_NAMES))
    )
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# Image Preprocessing Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Prediction Function for Gradio UI
def predict_phenotype(image):
    if image is None:
        return "Please upload an image."
    
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    tensor_img = transform(image.convert('RGB')).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    return {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))}

interface = gr.Interface(
    fn=predict_phenotype,
    inputs=gr.Image(type="pil", label="Upload Facial Image"),
    outputs=gr.Label(num_top_classes=2, label="Classification & Confidence"),
    title="Facial Phenotype Compliance & Diagnostic Analyzer",
    description="Upload a facial image to analyze classification confidence using your fine-tuned ResNet50 model (Peak Accuracy: 84.17%)."
)

if __name__ == "__main__":
    interface.launch(share=False, theme="soft")