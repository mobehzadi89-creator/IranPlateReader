#!/usr/bin/env python3
"""Train/evaluate a compact 28-class Iranis character CNN.

Input is the extracted class-folder dataset produced by prepare_iranis_character_dataset.py.
Exact duplicate image bytes are grouped before splitting to prevent duplicate leakage.
This is a character classifier only; it is not a full-plate OCR or detector.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE = (32, 48)

def build_split(root: Path, seed: int = 42):
    labels_file = root / "labels.json"
    mapping = json.loads(labels_file.read_text(encoding="utf-8"))["class_to_label"]
    records, digest_labels = [], {}
    for class_name in sorted(mapping):
        folder = root / class_name
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in digest_labels and digest_labels[digest] != class_name:
                raise ValueError("Identical image bytes appear under different class labels")
            digest_labels[digest] = class_name
            records.append((str(path), class_name, digest))
    if not records:
        raise ValueError("No character images found")
    groups = defaultdict(list)
    for row in records:
        groups[(row[1], row[2])].append(row)
    per_class = defaultdict(list)
    for (label, _), rows in groups.items():
        per_class[label].append(rows)
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for label, class_groups in sorted(per_class.items()):
        rng.shuffle(class_groups)
        n = len(class_groups)
        n_test = max(1, round(n * .10))
        n_val = max(1, round(n * .10))
        if n - n_test - n_val < 1:
            raise ValueError(f"Not enough unique images in class {label}")
        for i, group in enumerate(class_groups):
            key = "test" if i < n_test else "validation" if i < n_test+n_val else "train"
            splits[key].extend(group)
    for rows in splits.values():
        rng.shuffle(rows)
    return mapping, splits

class CharacterDataset(Dataset):
    def __init__(self, rows, class_names, augment=False):
        self.rows, self.class_names, self.augment = rows, class_names, augment
        self.index = {name:i for i,name in enumerate(class_names)}
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        path, label, _ = self.rows[i]
        image = Image.open(path).convert("L").resize(SIZE)
        if self.augment and random.random() < .5:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.8,1.2))
        x = torch.from_numpy(__import__("numpy").asarray(image, dtype="float32").copy()/255.0).unsqueeze(0)
        return x, self.index[label]

class SmallCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,96,3,padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)))
        self.head = nn.Linear(96, classes)
    def forward(self,x): return self.head(self.features(x).flatten(1))

def evaluate(model, loader, device, class_names):
    import numpy as np
    matrix = np.zeros((len(class_names),len(class_names)),dtype="int64")
    model.eval()
    with torch.no_grad():
        for x,y in loader:
            pred=model(x.to(device)).argmax(1).cpu().numpy()
            for actual,guess in zip(y.numpy(),pred): matrix[actual,guess]+=1
    total=int(matrix.sum()); correct=int(matrix.diagonal().sum())
    per={}
    f1s=[]
    for i,name in enumerate(class_names):
        tp=int(matrix[i,i]); fp=int(matrix[:,i].sum()-tp); fn=int(matrix[i,:].sum()-tp)
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        per[name]={"support":int(matrix[i,:].sum()),"precision":precision,"recall":recall,"f1":f1}
        f1s.append(f1)
    return {"accuracy":correct/total if total else 0.0,"macro_f1":sum(f1s)/len(f1s),
            "per_class":per,"confusion_matrix":matrix.tolist()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    mapping,splits=build_split(a.dataset,a.seed)
    names=sorted(mapping)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders={k:DataLoader(CharacterDataset(v,names,k=="train"),batch_size=a.batch_size,
                          shuffle=k=="train",num_workers=2) for k,v in splits.items()}
    model=SmallCNN(len(names)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    loss_fn=nn.CrossEntropyLoss()
    best=-1; history=[]
    for epoch in range(a.epochs):
        model.train(); running=0; count=0
        for x,y in loaders["train"]:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); optimizer.step()
            running+=float(loss.item())*len(y); count+=len(y)
        val=evaluate(model,loaders["validation"],device,names)
        history.append({"epoch":epoch+1,"train_loss":running/max(1,count),"validation_accuracy":val["accuracy"],"validation_macro_f1":val["macro_f1"]})
        if val["macro_f1"]>best:
            best=val["macro_f1"]
            a.output.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"state_dict":model.cpu().state_dict(),"class_names":names,"class_to_label":mapping,
                        "input_size":SIZE,"seed":a.seed},a.output)
            model.to(device)
    checkpoint=torch.load(a.output,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    report={"task":"single_character_classification","classes":len(names),
            "counts":{k:len(v) for k,v in splits.items()},
            "unique_exact_images":len({r[2] for rows in splits.values() for r in rows}),
            "history":history,"test":evaluate(model,loaders["test"],device,names),
            "note":"Not a full-plate OCR model; no plate detection or character segmentation."}
    a.output.with_suffix(".report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"checkpoint":str(a.output),"test_accuracy":report["test"]["accuracy"],
                      "test_macro_f1":report["test"]["macro_f1"],"counts":report["counts"]}))

if __name__=="__main__": main()
