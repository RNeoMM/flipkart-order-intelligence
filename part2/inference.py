from pathlib import Path
import torch
from PIL import Image
from torchvision import models, transforms

CLASS_NAMES=["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
MEAN=[0.485,0.456,0.406]; STD=[0.229,0.224,0.225]
_tf=transforms.Compose([transforms.Grayscale(3),transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
_model=None

def _load(path=None):
    global _model
    if _model is not None: return _model
    path=Path(path or Path(__file__).resolve().parent/'models/product_classifier.pt')
    bundle=torch.load(path,map_location='cpu',weights_only=False)
    m=models.resnet18(weights=None); m.fc=torch.nn.Sequential(torch.nn.Dropout(0.25),torch.nn.Linear(m.fc.in_features,10)); m.load_state_dict(bundle['state_dict']); m.eval(); _model=m; return m

def classify_product_image(image_path:str, model_path=None)->dict:
    m=_load(model_path); x=_tf(Image.open(image_path).convert('L')).unsqueeze(0)
    with torch.no_grad(): p=torch.softmax(m(x),dim=1)[0]
    i=int(p.argmax()); return {'label':CLASS_NAMES[i],'class_id':i,'confidence':float(p[i]),'all_probs':{CLASS_NAMES[j]:float(p[j]) for j in range(10)}}
