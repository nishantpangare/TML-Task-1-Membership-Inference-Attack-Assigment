import os
import sys
import torch
import pandas as pd
import requests
import random
import argparse

from pathlib import Path
from torch.utils.data import Dataset, Subset
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Tuple
from sklearn.model_selection import train_test_split
import torch.optim as optim
import numpy as np
from scipy.stats import norm


BASE       = Path(__file__).parent
PUB_PATH   = BASE / "pub.pt"
PRIV_PATH  = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

BASE_URL = "http://34.63.153.158"   # DO NOT CHANGE
API_KEY  = "4ffd0e8bba3b9e8977c5c163c465fd4f"
TASK_ID  = "01-mia"                 # DO NOT CHANGE

MEAN = [0.7406, 0.5331, 0.7059]
STD  = [0.1491, 0.1864, 0.1301]

transform = transforms.Compose([
    transforms.Resize(32),                     # resize to match training resolution
    transforms.Normalize(mean=MEAN, std=STD),  # (pixel - mean) / std per channel
])

class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids, self.imgs, self.labels = [], [], []
        self.transform = transform

    def __getitem__(self, index) -> Tuple[int, torch.Tensor, int]:
        img = self.imgs[index]
        if self.transform:
            img = self.transform(img)
        return self.ids[index], img, self.labels[index]

    def __len__(self):
        return len(self.ids)


class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []

    def __getitem__(self, index) -> Tuple[int, torch.Tensor, int, int]:
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]

#load datasets
print("Loading datasets...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

if hasattr(priv_ds, "membership"):
    priv_ds.membership = [0] * len(priv_ds.ids)

pub_ds.transform  = transform
priv_ds.transform = transform

pub_n = len(pub_ds)
priv_n = len(priv_ds)
print("No. of samples in the public dataset:",pub_n)
print("No of samples in the private dataset:", priv_n)

shadow_n = 50
num_classes = 9
epochs = 20

def Resnet18_model():
    model = resnet18(weights=None)
    model.conv1   = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = torch.nn.Identity()
    model.fc      = torch.nn.Linear(512, 9)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#load model
print("Loading model...")
target_model = Resnet18_model()
target_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
target_model.eval().to(device)


def logit_scaling(probs: torch.Tensor, labels: torch.Tensor):
    epsilon = 1e-9
    N = probs.shape[0]

    true_prob = probs[torch.arange(N),labels]
    true_prob_log = torch.log(true_prob + epsilon)

    other_probs = probs.sum(dim=1) - true_prob
    other_probs_log = torch.log(other_probs + epsilon)

    phi_value = true_prob_log - other_probs_log

    return phi_value.cpu().numpy()

print(f"Training {shadow_n} Shadow models")
confs_out = [[] for _ in range(pub_n)]

for s in range(shadow_n):
    train_indices, out_indices = train_test_split(range(pub_n),test_size=0.5,shuffle=True)

    shadow_model = Resnet18_model().to(device)
    shaodw_loader = DataLoader(Subset(pub_ds, train_indices),batch_size=32,shuffle=True,num_workers=0)
    optimizer = optim.SGD(shadow_model.parameters(),lr=0.01,weight_decay=5e-4,momentum=0.9)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        shadow_model.train()
        for _, imgs, labels, *_ in shaodw_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            criterion(shadow_model(imgs),labels).backward()
            optimizer.step()
            del imgs, labels
        torch.cuda.empty_cache()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch{epoch+1}/{epochs}")

    shadow_model.eval()
    out_loader = DataLoader(Subset(pub_ds,out_indices),batch_size=32,shuffle= False,num_workers=0)

    all_probs = []
    all_labels = []
    with torch.no_grad():
        for _, imgs, labels, *_ in out_loader:
            probs = F.softmax(shadow_model(imgs.to(device)),dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(labels)

    all_probs = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    phi_values = logit_scaling(all_probs,all_labels)

    for local_index, pub_index in enumerate(out_indices):
        confs_out[pub_index].append(float(phi_values[local_index]))

    del shadow_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

pub_ds_labels = np.array(pub_ds.labels)
out_mu_per_image = np.zeros(len(confs_out))
out_sigma_per_image = np.zeros(len(confs_out))
mask = np.zeros(pub_n,dtype=bool)

for i, c in enumerate(confs_out):
    if len(c) >= 2:
        out_mu_per_image[i] = np.mean(c)
        out_sigma_per_image[i] = np.std(c) + 1e-9
        mask[i] = True
    
out_mu_pub = np.zeros(num_classes)
out_sigma_pub = np.zeros(num_classes)

for c in range(num_classes):
    class_indices = (pub_ds_labels == c) & mask

    if class_indices.any():
        out_mu_pub[c] = out_mu_per_image[class_indices].mean()
        out_sigma_pub[c] = out_sigma_per_image[class_indices].mean()
    else:
        out_mu_pub[c] = out_mu_per_image[mask].mean()
        out_sigma_pub[c] = out_sigma_per_image[mask].mean()

missing_index = ~mask
out_mu_per_image[missing_index] = out_mu_pub[pub_ds_labels[missing_index]]
out_sigma_per_image[missing_index] = out_sigma_pub[pub_ds_labels[missing_index]] + 1e-9

print(f"Per-class out_mu: {out_mu_pub.round(2)}")
print(f"Per-class out_sigma: {out_sigma_pub.round(2)}")

priv_loader = DataLoader(priv_ds,batch_size=64,shuffle=False,num_workers=0)

all_ids = []
all_phi = []
all_labels = []

with torch.no_grad():
    for id_, imgs, labels, _ in priv_loader:
        probs = F.softmax(target_model(imgs.to(device)), dim=1)
        all_ids.extend(id_.tolist())
        all_phi.extend(logit_scaling(probs,labels).tolist())
        all_labels.extend(labels.tolist())

all_phi = np.array(all_phi)
all_labels = np.array(all_labels)

mu_priv = out_mu_pub[all_labels]
sigma_priv = out_sigma_pub[all_labels]

priv_scores = norm.cdf(all_phi, loc=mu_priv, scale = sigma_priv)

df = pd.DataFrame({
    "id": all_ids,
    "score": priv_scores
})

df.to_csv(OUTPUT_CSV, index=False)
print("Saved:", OUTPUT_CSV)


# submit
def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

parser = argparse.ArgumentParser(description="Submit a CSV file to the server.")
args = parser.parse_args()

submit_path = OUTPUT_CSV

if not submit_path.exists():
    die(f"File not found: {submit_path}")

try:
    with open(submit_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (submit_path.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    resp.raise_for_status()

    print("Successfully submitted.")
    print("Server response:", body)
    submission_id = body.get("submission_id")
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)