"""Part 2: Fashion-MNIST transfer learning with a frozen ResNet-18 backbone.

Run this file in an environment with internet access the first time so
Fashion-MNIST and the pretrained ImageNet weights can be downloaded.
No synthetic substitute is used by this submission script.
"""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "product_classifier.pt"
SAMPLE_DIR = ROOT / "data" / "sample_images"
REPORT_DIR = ROOT.parent / "reports"
MODEL_PATH.parent.mkdir(exist_ok=True); SAMPLE_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 3
INPUT_SIZE = 224

imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3), transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(imagenet_mean, imagenet_std)
])
test_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3), transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(), transforms.Normalize(imagenet_mean, imagenet_std)
])

def build_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for p in model.parameters(): p.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(in_features, 10))
    for p in model.fc.parameters(): p.requires_grad = True
    return model

def train_epochs(model, loader, val_loader, optimizer, epochs):
    loss_fn = nn.CrossEntropyLoss()
    best = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
        val_acc = evaluate(model, val_loader)["accuracy"]
        best = max(best, val_acc)
        print(f"epoch={epoch} val_accuracy={val_acc:.4f}")
    return best

def evaluate(model, loader):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(DEVICE)); ps.extend(logits.argmax(1).cpu().numpy()); ys.extend(y.numpy())
    return {"accuracy": float(accuracy_score(ys, ps)), "y": ys, "pred": ps}

def predict_image(model, image_path):
    model.eval(); image=Image.open(image_path).convert("L"); x=test_tf(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): probs=torch.softmax(model(x), dim=1)[0].cpu().numpy()
    idx=int(probs.argmax()); return {"label": CLASS_NAMES[idx], "class_id": idx, "confidence": float(probs[idx])}

def main():
    torch.manual_seed(42); np.random.seed(42)
    train_ds = datasets.FashionMNIST(ROOT / "data", train=True, download=True, transform=train_tf)
    val_base = datasets.FashionMNIST(ROOT / "data", train=True, download=False, transform=test_tf)
    test_ds = datasets.FashionMNIST(ROOT / "data", train=False, download=True, transform=test_tf)
    y = train_ds.targets.numpy()
    train_idx, val_idx = train_test_split(np.arange(len(y)), test_size=5000, stratify=y, random_state=42)
    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(Subset(val_base, val_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_ds)}")

    model=build_model().to(DEVICE)
    opt=torch.optim.Adam(model.fc.parameters(), lr=HEAD_LR)
    before=train_epochs(model, train_loader, val_loader, opt, HEAD_EPOCHS)
    fine_tuned=False; after=before
    if before < 0.80:
        # Gradual unfreezing: layer4 + head; early/middle blocks remain frozen.
        for name,p in model.named_parameters():
            if name.startswith("layer4") or name.startswith("fc"):
                p.requires_grad=True
        opt=torch.optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=FINETUNE_LR)
        after=train_epochs(model, train_loader, val_loader, opt, FINETUNE_EPOCHS); fine_tuned=True

    result=evaluate(model, test_loader)
    cm=confusion_matrix(result["y"], result["pred"], labels=list(range(10)))
    report=classification_report(result["y"], result["pred"], target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    # Export five real test examples.
    raw_test=datasets.FashionMNIST(ROOT / "data", train=False, download=False)
    chosen=[]
    for cls in range(10):
        idx=int(np.where(raw_test.targets.numpy()==cls)[0][0]); img=Image.fromarray(raw_test.data[idx].numpy(), mode="L"); path=SAMPLE_DIR/f"{cls:02d}_{CLASS_NAMES[cls].lower().replace('/','_').replace(' ','_')}.png"; img.save(path); chosen.append(str(path.relative_to(ROOT)))
    artifact={"state_dict":model.state_dict(),"class_names":CLASS_NAMES,"input_size":INPUT_SIZE,"imagenet_mean":imagenet_mean,"imagenet_std":imagenet_std,"fine_tuned":fine_tuned}
    torch.save(artifact, MODEL_PATH)
    summary={"device":str(DEVICE),"train_size":len(train_idx),"val_size":len(val_idx),"test_size":len(test_ds),"feature_extraction_val_accuracy":before,"fine_tuning_required":fine_tuned,"final_val_accuracy":after,"test_accuracy":result["accuracy"],"confusion_matrix":cm.tolist(),"classification_report":report,"sample_images":chosen}
    (REPORT_DIR/"part2_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('classification_report','confusion_matrix')}, indent=2))

if __name__=="__main__": main()
