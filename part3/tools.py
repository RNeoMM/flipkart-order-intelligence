from pathlib import Path
import json, joblib

ROOT=Path(__file__).resolve().parent
MODEL1=ROOT.parent/'part1/models/return_risk_model.pkl'
META=ROOT.parent/'part1/models/return_risk_metadata.json'
MODEL2=ROOT.parent/'part2/models/product_classifier.pt'

_risk_model=None

def check_return_risk(order_features:dict)->dict:
    global _risk_model
    if _risk_model is None: _risk_model=joblib.load(MODEL1)
    meta=json.loads(META.read_text()); t=float(meta['t_star_rf']); high=t+0.15
    p=float(_risk_model.predict_proba(__import__('pandas').DataFrame([order_features]))[0,1])
    bucket='Low' if p<t else ('High' if p>=high else 'Medium')
    return {'return_probability':p,'risk_bucket':bucket,'t_star_rf':t,'medium_cut':t,'high_cut':high}

def classify_product_image(image_path:str)->dict:
    from part2.inference import classify_product_image as _predict
    return _predict(image_path, str(MODEL2))
