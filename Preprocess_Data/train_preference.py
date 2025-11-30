import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the preference data pairs path
# load data
folder_path = 'Preference_dataset/Highway_rvi_3att_right_sparse'
# 3 attacker: 
input_dim = 16
# 2 attacker: 
# input_dim = 12

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



major_train_data = np.load(f'{folder_path}/major_train_dataset.npy')
minor_train_data = np.load(f'{folder_path}/minor_train_dataset.npy')
major_valid_data = np.load(f'{folder_path}/major_valid_dataset.npy')
minor_valid_data = np.load(f'{folder_path}/minor_valid_dataset.npy')

# label
labels_major = np.ones(major_train_data.shape[0])
lables_minor = np.zeros(minor_train_data.shape[0])
labels_major_valid = np.ones(major_valid_data.shape[0])
labels_minor_valid = np.zeros(minor_valid_data.shape[0])

major_train_data = torch.tensor(major_train_data, dtype=torch.float32)
minor_train_data = torch.tensor(minor_train_data, dtype=torch.float32)
major_valid_data = torch.tensor(major_valid_data, dtype=torch.float32)
minor_valid_data = torch.tensor(minor_valid_data, dtype=torch.float32)

major_train_labels = torch.tensor(labels_major, dtype=torch.float32)
major_valid_labels = torch.tensor(labels_major_valid, dtype=torch.float32)
minor_train_labels = torch.tensor(lables_minor, dtype=torch.float32)
minor_valid_labels = torch.tensor(labels_minor_valid, dtype=torch.float32)


train_dset = data.TensorDataset(major_train_data, minor_train_data, major_train_labels, minor_train_labels)
valid_dset = data.TensorDataset(major_valid_data, minor_valid_data, major_valid_labels, minor_valid_labels)

train_loader = data.DataLoader(
    dataset=train_dset,
    batch_size=128,
    shuffle=True,
    num_workers=2
)
test_loader = data.DataLoader(
    dataset=valid_dset,
    batch_size=50,
    shuffle=False,
    num_workers=0
)


class novel_rew_model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(novel_rew_model, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x 


rew_model = novel_rew_model(input_dim=input_dim, output_dim=1)
loss_fc = nn.CrossEntropyLoss()
rew_model = rew_model.cuda()
loss_fc = loss_fc.cuda()


optimizer = optim.Adam(rew_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)

n_epochs = 500
train_losses = []
valid_losses = []
accuracies = []

for epoch in range(n_epochs):
    train_loss = 0.0
    valid_loss = 0.0
    for idx, (batch_l, batch_r, labels_l, labels_r) in enumerate(train_loader):
        batch_input = torch.stack((batch_l, batch_r), 1)
        batch_input = batch_input.cuda()
        optimizer.zero_grad()
        
        batch_output = rew_model(batch_input)
        reward_sum = torch.sum(torch.squeeze(batch_output), dim=-1)
        
        
        targets = torch.stack([labels_l, labels_r], dim=1)
        targets[targets.sum(dim=1) == 2] = torch.tensor([0.5, 0.5]) 
        targets[targets.sum(dim=1) == 0] = torch.tensor([0.5, 0.5]) 
        targets = targets.cuda()
        loss = -torch.sum(F.log_softmax(reward_sum, dim=-1)*targets)/targets.shape[0]
        

        loss.requires_grad_(True)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * batch_l.size(0)

    correct = 0
    total = 0


    for idx, (batch_l, batch_r, labels_l, labels_r) in enumerate(test_loader):
        
        batch_input = torch.stack((batch_l, batch_r), 1)
        batch_input = batch_input.cuda()
        batch_output = rew_model(batch_input)
       
        reward_sum = torch.sum(torch.squeeze(batch_output), dim=-1)

        targets = torch.stack([labels_l, labels_r], dim=1)
        targets[targets.sum(dim=1) == 2] = torch.tensor([0.5, 0.5])
        targets[targets.sum(dim=1) == 0] = torch.tensor([0.5, 0.5])
        targets = targets.cuda()
        loss = -torch.sum(F.log_softmax(reward_sum, dim=-1)*targets)/targets.shape[0]
        

        valid_loss += loss.item() * batch_l.size(0)

        correct += (reward_sum[:, 0] > reward_sum[:, 1]).sum().item() # how to define the correct?
        total += batch_l.size(0)

    train_loss = train_loss / len(train_dset)
    valid_loss = valid_loss / len(valid_dset)
    train_losses.append(train_loss)
    valid_losses.append(valid_loss)
    accuracy = correct / total
    accuracies.append(accuracy)

    print(f"Epoch:{epoch}, Acc:{correct/total}, Train Loss:{train_loss}, Test Loss:{valid_loss}")


torch.save(rew_model.state_dict(), f'{folder_path}/Preference.pt')

plt.plot(range(n_epochs), train_losses, label='Train Loss')
plt.plot(range(n_epochs), valid_losses, label='Valid Loss')
plt.title(f'n_epochs={n_epochs}')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f"{folder_path}/Preference_Loss_epochs{n_epochs}.png")
plt.clf()

plt.plot(range(n_epochs), accuracies, label='Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title(f'n_epochs={n_epochs}')
plt.legend()
plt.savefig(f"{folder_path}/Preference_Accuracy_epochs{n_epochs}.png")


