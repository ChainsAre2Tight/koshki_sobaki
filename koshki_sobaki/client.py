import os
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

ANIMAL_TYPE = "cat"
SERVER_IP = "195.209.222.76:8088"
DATA_DIR = "../cats_dogs_light/"

class AnimalDataset(Dataset):
    def __init__(self, root_dir, animal_type):
        self.root_dir = root_dir
        self.files = [f for f in os.listdir(root_dir) if f.startswith(f"{animal_type}.")]
        self.transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root_dir, self.files[idx])).convert("RGB")
        label = 0 if self.files[idx].startswith("cat") else 1
        return self.transform(img), label

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*14*14, 2)
        )
    def forward(self, x): return self.net(x)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, valloader):
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = {k: torch.tensor(v) for k, v in zip(self.model.state_dict().keys(), parameters)}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        for images, labels in self.trainloader:
            optimizer.zero_grad()
            loss = criterion(self.model(images), labels)
            loss.backward()
            optimizer.step()
        return self.get_parameters({}), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loss, correct = 0.0, 0
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for images, labels in self.valloader:
                outputs = self.model(images)
                loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()
        return loss / len(self.valloader), len(self.valloader.dataset), {"accuracy": correct / len(self.valloader.dataset)}

if __name__ == "__main__":
    train_dataset = AnimalDataset(os.path.join(DATA_DIR, "train"), ANIMAL_TYPE)
    test_dataset = AnimalDataset(os.path.join(DATA_DIR, "test"), ANIMAL_TYPE)
    
    trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valloader = DataLoader(test_dataset, batch_size=32)
    
    fl.client.start_client(
        server_address=SERVER_IP,
        client=FlowerClient(Net(), trainloader, valloader).to_client()
    )