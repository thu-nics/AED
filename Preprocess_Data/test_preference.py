import torch
import torch.nn as nn
import numpy as np
import torch.utils.data as data
import matplotlib.pyplot as plt

class preference_rew_model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(preference_rew_model, self).__init__()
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
    
# Define the folder path and input dimension
folder_path = ' Preference_dataset/Highway_rvi_3att_right_sparse'
reward_path_left = f'{folder_path}/Preference.pt'
input_dim = 16 # 3 adversarial vehicles
# input_dim = 12 # 2 adversarial vehicles


rew_model = preference_rew_model(input_dim=input_dim, output_dim=1)
rew_model.load_state_dict(torch.load(reward_path_left))
rew_model.cuda()

# load data
intend_train_data = np.load(f'{folder_path}/major_train_dataset.npy')
unintend_train_data = np.load(f'{folder_path}/minor_train_dataset.npy')
intend_valid_data = np.load(f'{folder_path}/major_valid_dataset.npy')
unintend_valid_data = np.load(f'{folder_path}/minor_valid_dataset.npy')

intend_train_data = torch.tensor(intend_train_data, dtype=torch.float32)
unintend_train_data = torch.tensor(unintend_train_data, dtype=torch.float32)
intend_valid_data = torch.tensor(intend_valid_data, dtype=torch.float32)
unintend_valid_data = torch.tensor(unintend_valid_data, dtype=torch.float32)

print(f"the shape of intend_train_data is {intend_train_data.shape}")
print(f"the shape of unintend_train_data is {unintend_train_data.shape}")
print(f"the shape of intend_valid_data is {intend_valid_data.shape}")
print(f"the shape of unintend_valid_data is {unintend_valid_data.shape}")

# get the results for the training data and valid data and then concatenate them for the same type
intend_train_results = rew_model(intend_train_data.cuda())
intend_train_results = torch.sum(torch.squeeze(intend_train_results), dim=-1)

unintend_train_results = rew_model(unintend_train_data.cuda())
unintend_train_results = torch.sum(torch.squeeze(unintend_train_results), dim=-1)

intend_valid_results = rew_model(intend_valid_data.cuda())
intend_valid_results = torch.sum(torch.squeeze(intend_valid_results), dim=-1)

unintend_valid_results = rew_model(unintend_valid_data.cuda())
unintend_valid_results = torch.sum(torch.squeeze(unintend_valid_results), dim=-1)


intend_train_results = intend_train_results.cpu().detach().numpy()
unintend_train_results = unintend_train_results.cpu().detach().numpy()
intend_valid_results = intend_valid_results.cpu().detach().numpy()
unintend_valid_results = unintend_valid_results.cpu().detach().numpy()

# concatenate the results
intend_results = np.concatenate((intend_train_results, intend_valid_results), axis=0)
unintend_results = np.concatenate((unintend_train_results, unintend_valid_results), axis=0)


# # Optional, just for better visualization
# visualization_threshold = 0.0
# intend_results = intend_results[intend_results > visualization_threshold]
# unintend_results = unintend_results[unintend_results > visualization_threshold]


print(f"the mean of left_collision is {np.mean(intend_results)} and the mean of right_collision is {np.mean(unintend_results)}")
print(f"the variance of left_collision is {np.var(intend_results)} and the variance of right_collision is {np.var(unintend_results)}")


# plot the distribution of the results
plt.figure()
plt.hist(intend_results, bins=100, density=True,  label='Left')
plt.hist(unintend_results, bins=100, density=True, label='Ineffective or Other Type')

plt.legend()

plt.xlabel(f"Reward")
plt.ylabel("PDF")
plt.savefig(f'{folder_path}/test_Classify_distribution.svg')