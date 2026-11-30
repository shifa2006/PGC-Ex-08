import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

def get_data(batch_size=BATCH_SIZE):
    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True,
        transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=0
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    return train_loader, test_loader


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(-1, 64 * 8 * 8)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x


def train_model(model, train_loader, test_loader,
                epochs=EPOCHS, use_amp=False):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {running_loss/len(train_loader):.4f}"
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.time() - start_time

    print(f"Training time: {elapsed_time:.2f} seconds")

    return elapsed_time