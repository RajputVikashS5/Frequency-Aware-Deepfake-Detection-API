"""Test RGB data loading on GPU before training."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader


def main():
    data_dir = "external_datasets/ai_generated/ai-vs-human-generated-dataset_extracted/train_data"
    print(f"Data dir exists: {os.path.exists(data_dir)}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ])
    ds = ImageFolder(data_dir, transform=transform)
    print(f"Dataset size: {len(ds)}")
    print(f"Classes: {ds.classes}")

    dl = DataLoader(ds, batch_size=4, num_workers=0)
    for i, (images, labels) in enumerate(dl):
        images = images.to("cuda")
        labels = labels.to("cuda")
        print(
            f"Batch {i}: images shape={images.shape}, labels={labels}, device={images.device}"
        )
        if i >= 1:
            break
    print("RGB data loader works!")


if __name__ == "__main__":
    main()
