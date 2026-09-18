"""Convert JSON datasets to compressed NPZ files for ultra-fast loading."""
import json
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"

for split in ["train", "val", "test"]:
    json_path = DATA_DIR / f"{split}.json"
    npz_path = DATA_DIR / f"{split}.npz"
    print(f"Converting {split}.json to {split}.npz...")
    
    with open(json_path, "r") as f:
        records = json.load(f)

    sample_ids = np.array([r["sample_id"] for r in records], dtype=np.int32)
    labels = np.array([1 if r["label"] == "FALL" else 0 for r in records], dtype=np.int32)
    activities = np.array([r["activity"] for r in records])
    subjects = np.array([r["subject_id"] for r in records])
    distances = np.array([r["distance_m"] for r in records], dtype=np.float32)
    orientations = np.array([r["orientation_deg"] for r in records], dtype=np.float32)
    rssis = np.array([r["rssi"] for r in records], dtype=np.int32)

    i_data = np.array([r["i_data"] for r in records], dtype=np.float32)
    q_data = np.array([r["q_data"] for r in records], dtype=np.float32)

    np.savez_compressed(
        npz_path,
        sample_ids=sample_ids,
        labels=labels,
        activities=activities,
        subjects=subjects,
        distances=distances,
        orientations=orientations,
        rssis=rssis,
        i_data=i_data,
        q_data=q_data,
    )
    print(f"Saved {npz_path.name} (shape: {i_data.shape}, size: {npz_path.stat().st_size / (1024*1024):.2f} MB)")

print("Conversion complete!")
