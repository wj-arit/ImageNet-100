from torchvision import datasets,transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder('/home/user/.cache/kagglehub/datasets/ambityga/imagenet100/versions/8/train',transform=train_transform)
val_dataset = datasets.ImageFolder('/home/user/.cache/kagglehub/datasets/ambityga/imagenet100/versions/8/val',transform=val_transform)

batch_size = 32
train_dataloader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
val_dataloader = DataLoader(val_dataset,batch_size=batch_size,shuffle=False)

if __name__ == '__main__':
    print("Train classes:", len(train_dataset.classes))
    print("Val classes:", len(val_dataset.classes))
    print("Train images:", len(train_dataset))
    print("Val images:", len(val_dataset))
    image,label = train_dataloader.dataset[2]
    plt.imshow(image.permute(1,2,0))
    plt.show()

