

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])



train_data = datasets.MNIST(root='data', train=True,
                             download=True, transform=transform)
test_data  = datasets.MNIST(root='data', train=False,
                             download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=64, shuffle=False)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.fc1 = nn.Linear(784, 128)
       
        self.fc2 = nn.Linear(128, 64)
       
        self.fc3 = nn.Linear(64, 10)
       
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)         
        x = self.relu(self.fc1(x))  
        x = self.relu(self.fc2(x))   
        x = self.fc3(x)              
        return x


model     = NeuralNetwork()
loss_fn   = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


print("Training started...\n")

for epoch in range(5):
    total_loss = 0

    for images, labels in train_loader:
        predictions = model(images)           
        loss        = loss_fn(predictions, labels)  

        optimizer.zero_grad()   
        loss.backward()         
        optimizer.step()       

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/5 | Average Loss: {avg_loss:.4f}")

print("\nTraining complete!")


print("\nTesting...\n")
correct = 0
total   = 0

with torch.no_grad():            
    for images, labels in test_loader:
        predictions    = model(images)
        predicted_labels = predictions.argmax(dim=1)  
        correct += (predicted_labels == labels).sum().item()
        total   += labels.size(0)

accuracy = 100 * correct / total
print(f"Accuracy on 10,000 test images: {accuracy:.2f}%")


torch.save(model.state_dict(), 'mnist_model.pth')
print("\nModel saved as mnist_model.pth")