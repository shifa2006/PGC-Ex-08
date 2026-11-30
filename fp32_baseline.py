import torch
from lab_common import Net, get_data, train_model, DEVICE, EPOCHS

print("Training mode: FP32")
print("Device:", DEVICE)

train_loader, test_loader = get_data()

model = Net()

training_time = train_model(
    model,
    train_loader,
    test_loader,
    epochs=EPOCHS,
    use_amp=False
)

print("FP32 training completed!")
print(f"Total training time: {training_time:.2f} seconds")