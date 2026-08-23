import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticDetectionDataset(Dataset):
    def __init__(self, num_samples=200, img_size=64, num_classes=2):
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.data = []
        self.labels = []
        self.bboxes = []
        self._generate()

    def _generate(self):
        for _ in range(self.num_samples):
            img = torch.zeros(3, self.img_size, self.img_size)
            num_objs = torch.randint(1, 3, (1,)).item()
            bboxes = []
            labels = []
            for _ in range(num_objs):
                cls = torch.randint(0, self.num_classes, (1,)).item()
                x1 = torch.randint(5, self.img_size - 15, (1,)).item()
                y1 = torch.randint(5, self.img_size - 15, (1,)).item()
                w = torch.randint(10, 20, (1,)).item()
                h = torch.randint(10, 20, (1,)).item()
                x2 = min(x1 + w, self.img_size - 1)
                y2 = min(y1 + h, self.img_size - 1)
                color = (cls + 1) * 0.3
                img[cls, y1:y2, x1:x2] = color
                bboxes.append([x1, y1, x2, y2])
                labels.append(cls)
            self.data.append(img)
            self.labels.append(labels)
            self.bboxes.append(bboxes)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx], self.bboxes[idx]


def create_dataloader(batch_size=16):
    dataset = SyntheticDetectionDataset(200, img_size=64)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


if __name__ == "__main__":
    print("=== 合成检测数据集演示 ===")
    dataset = SyntheticDetectionDataset(10, img_size=64)
    print(f"数据集大小: {len(dataset)}")
    img, labels, bboxes = dataset[0]
    print(f"图像形状: {img.shape}")
    print(f"标签: {labels}")
    print(f"边界框: {bboxes}")
    dataloader = create_dataloader(4)
    batch = next(iter(dataloader))
    print(f"\n批次大小: {len(batch[0])}")
    print(f"批次图像形状: {batch[0].shape}")