import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# -------------------------
# 1. Define preprocessing transform
# -------------------------
transform = transforms.Compose([
    transforms.ToTensor(),  # Converts images to [0,1] float tensors, shape [1,28,28]
    transforms.Lambda(lambda x: x.view(-1))  # Flatten to [784]
])

# -------------------------
# 2. Load MNIST dataset
# -------------------------
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# -------------------------
# 3. Inspect dataset
# -------------------------
print(f"Number of training samples: {len(train_dataset)}")
print(f"Number of test samples: {len(test_dataset)}")

# Check a single sample
sample_img, sample_label = train_dataset[0]
print(f"Sample image shape (flattened): {sample_img.shape}")  # Should be [784]
print(f"Sample label: {sample_label}")

# -------------------------
# 4. Check data integrity (missing values)
# -------------------------
# In PyTorch MNIST dataset, there should be no missing values
all_train = torch.stack([img for img, _ in train_dataset])
print(f"Min pixel value in training set: {all_train.min().item()}")
print(f"Max pixel value in training set: {all_train.max().item()}")

sample_img, sample_label = train_dataset[0]
print("Flattened shape:", sample_img.shape)  # 应该是 torch.Size([784])
print("Min pixel:", sample_img.min().item())
print("Max pixel:", sample_img.max().item())
print("Label:", sample_label)

''' print result
Number of training samples: 60000
Number of test samples: 10000
Sample image shape (flattened): torch.Size([784])
Sample label: 5
Min pixel value in training set: 0.0
Max pixel value in training set: 1.0
Flattened shape: torch.Size([784]) # success
Min pixel: 0.0
Max pixel: 1.0
Label: 5
'''
