import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset, random_split
from torch import nn
from torch import save
import matplotlib.pyplot as plt



class CSVDataset(Dataset):
    def __init__(self, csv_file, is_test=False):
        df = pd.read_csv(csv_file)

        # 1. Fill missing values
        df['Age'] = df['Age'].fillna(df['Age'].mean())

        df['Cabin'] = df['Cabin'].fillna('U')
        df['Deck'] = df['Cabin'].str[0] # Get the first letter
        all_decks = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'U']

        for deck in all_decks:
            df[f'Deck_{deck}'] = (df['Deck'] == deck).astype(float)

        # 2. Convert Gender (String -> Int)
        # female = 1, male = 0
        df['Sex'] = df['Sex'].map({'female': 1, 'male': 0})

        # Save PassengerId separately
        self.passenger_ids = df['PassengerId'].values

        # 3. Select Features (Now including 'Sex')
        # Original 6 + 8 new Deck columns = 14 total features
        feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare'] + \
                        [f'Deck_{d}' for d in all_decks]
        features = df[feature_cols].values

        # Convert to tensors
        # # Handle labels based on whether this is training or production data
        self.is_test = is_test
        if not is_test:
            self.labels = torch.tensor(df['Survived'].values, dtype=torch.long)
        self.features = torch.tensor(features, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if self.is_test:
            return self.passenger_ids[idx], self.features[idx] # Only return features
        return self.features[idx], self.labels[idx]

titanic_data = CSVDataset("train.csv")


# Now let's split this into testing and training
trainingSize = int(0.8*len(titanic_data))
testingSize = len(titanic_data) - trainingSize

trainDataset, testDataset = random_split(titanic_data, [trainingSize, testingSize])
# Create separate DataLoaders
trainLoader = DataLoader(trainDataset, batch_size=32, shuffle=True)
testLoader = DataLoader(testDataset, batch_size=32, shuffle=False)

class TitanicClassifier(nn.Module):
    def __init__(self, input_size) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),

            nn.Linear(32,32),
            nn.ReLU(),
            nn.Linear(32,32),
            nn.ReLU(),
            nn.Linear(32,32),
            nn.ReLU(),
            nn.Linear(32,16),
            nn.ReLU(),

            #Final layer, 2 outputs, dead or alive
            nn.Linear(16, 2)
        )
    def forward(self, x):
        return self.model(x)

from torch.optim import Adam
device = 'cuda'
model = TitanicClassifier(input_size=14).to(device)
# Now let's do some training....
def train_model(epochs=100, lr=1e-3, device="cuda"):
    # Initialize trackers
    train_loss_history = []
    test_loss_history = []


    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        # --- TRAINING PHASE ---
        model.train()
        total_train_loss = 0
        for features, labels in trainLoader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        # Calculate average training loss for this epoch
        avg_train_loss = total_train_loss / len(trainLoader)
        train_loss_history.append(avg_train_loss)

        # --- TEST/VALIDATION PHASE ---
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for features, labels in testLoader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = loss_fn(outputs, labels)
                total_test_loss += loss.item()

        # Calculate average test loss for this epoch
        avg_test_loss = total_test_loss / len(testLoader)
        test_loss_history.append(avg_test_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_loss_history, label="Training Loss", color="blue")
    plt.plot(range(1, epochs + 1), test_loss_history, label="Test Loss", color="red")
    plt.title("Training vs Test Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_comparison.png")
    # plt.show()

    # Save the final state
    with open('model_state.pt', 'wb') as f:
        save(model.state_dict(), f)
train_model(epochs=500,device='cuda')
model.load_state_dict(torch.load("model_state.pt"))
test_data = CSVDataset("test.csv", is_test=True)
testLoader = DataLoader(test_data, batch_size=1, shuffle=False)
loss_fn = nn.CrossEntropyLoss()
trainResults = ["PassengerId,Survived"]
device='cuda'
model.eval()
with torch.no_grad():
    for pId, features in testLoader:
        features = features.to(device)
        outputs = model(features)
        # breakpoint()
        _, predicted = torch.max(outputs, 1)
        trainResults.append(f"{pId.item()},{predicted.item()}")
        # loss = loss_fn(outputs, labels)
        # total_test_loss += loss.item()
        #
import csv

file_path = 'preds.csv'

# Open the file in write mode ('w')
with open(file_path, mode='w', newline='') as file:
    for line in trainResults:
        # Write all rows at once
        file.write(line + '\n')
