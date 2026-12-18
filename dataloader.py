from torch.utils.data import DataLoader

from feature_dataset import FeatureDataset
from config import BATCH_SIZE, NUM_WORKERS, SPLITS_CSV


def get_dataloaders(backbone, fold, splits_csv=SPLITS_CSV):
    """Train / val / test loaders for one fold (video-disjoint by default)."""

    train_ds = FeatureDataset(backbone, "train", fold, splits_csv)
    val_ds = FeatureDataset(backbone, "val", fold, splits_csv)
    test_ds = FeatureDataset(backbone, "test", fold, splits_csv)

    def make(ds, shuffle):
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          num_workers=NUM_WORKERS, drop_last=False)

    return make(train_ds, True), make(val_ds, False), make(test_ds, False)
