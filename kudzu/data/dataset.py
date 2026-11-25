"""Image transforms and the Dataset the DataLoader reads from."""
from torchvision import transforms as T

from kudzu.data.images import load_image


def build_transforms(image_size, mean, std, train):
    if train:
        return T.Compose([
            T.RandomRotation(15),
            # scale down to 0.25 so training crops look like the partial
            # views the tile detector sees at inference time
            T.RandomResizedCrop(image_size, scale=(0.25, 1.0)),
            T.RandomHorizontalFlip(),
            # small hue shift only: leaf color is a real signal
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),  # shake / missed focus
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    # Resize the short side, then center crop. Squashing to a square (what the
    # old script did) distorts leaf shape differently for every photo.
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class ImageDataset:
    # DataLoader only needs __len__ and __getitem__, so this doesn't subclass
    # torch's Dataset. It has to live at module level: Windows starts
    # DataLoader workers by pickling the dataset.
    def __init__(self, df, classes, transform):
        self.paths = df["path"].tolist()
        self.labels = [classes.index(label) for label in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # A broken image should crash loudly, not quietly become a
        # "not kudzu" prediction like it did in the old script.
        return self.transform(load_image(self.paths[i])), self.labels[i]
