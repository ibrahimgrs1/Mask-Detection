import torch
import torch.nn as nn
from torchvision.models import resnet18
from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import io
from PIL import Image

class ObjectDetector(nn.Module):
    def __init__(self, baseModel, numClasses):
        super(ObjectDetector, self).__init__()
        self.baseModel = baseModel
        self.numClasses = numClasses

        self.regressor = nn.Sequential(
            nn.Linear(baseModel.fc.in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(baseModel.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2), 
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.2), 
            nn.Linear(512, self.numClasses)
        )

        self.baseModel.fc = nn.Identity()

    def forward(self, x):
        features = self.baseModel(x)
        bboxes = self.regressor(features)
        classLogits = self.classifier(features)
        return (bboxes, classLogits)

app = FastAPI(title="DigiNova Mask Detection API")

CLASSES = ["mask_weared_incorrectly", "with_mask", "without_mask"] 
baseModel = resnet18()
model = ObjectDetector(baseModel, numClasses=len(CLASSES))

model.load_state_dict(torch.load("app/detector.pth", map_location=torch.device('cpu')))
model.eval()

@app.get("/")
def read_root():
    return {"message": "DigiNova Mask Detection API is Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_np = np.array(image)
    
    orig_h, orig_w = image_np.shape[:2]
    image_input = cv2.resize(image_np, (224, 224))
    image_input = image_input.astype("float32") / 255.0
    image_input = np.transpose(image_input, (2, 0, 1))
    image_input = torch.from_numpy(image_input).unsqueeze(0)

    with torch.no_grad():
        (bboxes, classLogits) = model(image_input)
        probs = torch.nn.Softmax(dim=-1)(classLogits)
        conf, label_idx = torch.max(probs, dim=-1)
        
        label = CLASSES[label_idx.item()]
        confidence = float(conf.item())
        
        (xmin, ymin, xmax, ymax) = bboxes[0].tolist()
        box = [
            int(xmin * orig_w),
            int(ymin * orig_h),
            int(xmax * orig_w),
            int(ymax * orig_h)
        ]

    return {
        "prediction": {
            "label": label,
            "confidence": round(confidence, 4),
            "bbox": box
        }
    }