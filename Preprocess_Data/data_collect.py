# ------ collect (position, speed, crash or not) of last two timesteps for training and validation ------

import json
import re
import numpy as np
import os


pattern = r'\d+\.\d+'
pattern_action = r"step \d+: (\w+),"
batch_size = 1
step_num = 2

first_data_train = []
second_data_train = []
first_data_valid = []
second_data_valid = []

# dataset size
input_dim = 16
train_size = 1400
valid_size = 200
total_size = train_size + valid_size

# Positive Data
data_sample_1_name = 'Eureka/Highway_dqn_3att_left_sparse/left'

# Negative Data
data_sample_2_name = 'Eureka/Highway_dqn_3att_left_sparse/ineffective'
data_sample_3_name = 'Eureka/Highway_dqn_3att_rear_end/rear'

data_save_path = 'Preference_dataset/Highway_dqn_3att_left_sparse'

folder_path_1 = f"../vulnerability/{data_sample_1_name}"
lis_1 = os.listdir(folder_path_1)

folder_path_2 = f"../vulnerability/{data_sample_2_name}"
lis_2 = os.listdir(folder_path_2)
folder_path_3 = f"../vulnerability/{data_sample_3_name}"
lis_3 = os.listdir(folder_path_3)
print(f"len of lis_1 is {len(lis_1)} and len of lis_2 is {len(lis_2)}")


# collect the data for training
for idx in range(len(lis_1)):
    with open(f"../vulnerability/{data_sample_1_name}/{lis_1[idx]}") as f1:
        tall1 = json.load(f1)
        info1 = eval(tall1["info"])
    first_traj = []
    for k in range(step_num):
        values_str = [re.findall(pattern, value.split('\n')[k-step_num-1][8:]) for _, value in info1.items()]
        values = [float(element) for sublist in values_str for element in sublist]
        true_false = [0 if value.split('\n')[k-step_num-1].split(', ')[-1] == 'False' else 1 for _, value in info1.items()]
        
        dp = values + true_false
        first_traj.append(dp)
    first_data_train.append(first_traj)



for idx in range(int(total_size*4/5)):
    with open(f"../vulnerability/{data_sample_2_name}/{lis_2[idx]}") as f2:
        tall2 = json.load(f2)
        info2 = eval(tall2["info"])
    second_traj = []

    defender_0 = info2['defender_0']
    num_step = len(defender_0.split('\n'))


    # if the trajectory contains only 1 step, we need to repeat the data for 2 times.
    if num_step == 2:
        values_str = [re.findall(pattern, value.split('\n')[-2][8:]) for _, value in info2.items()]
        values = [float(element) for sublist in values_str for element in sublist]
        true_false = [0 if value.split('\n')[-2].split(', ')[-1] == 'False' else 1 for _, value in info2.items()]
        dp = values + true_false
        second_traj.append(dp)
        second_traj.append(dp)
        
    else:
        for k in range(step_num):
            values_str = [re.findall(pattern, value.split('\n')[k-step_num-1][8:]) for _, value in info2.items()]
            values = [float(element) for sublist in values_str for element in sublist]
            true_false = [0 if value.split('\n')[k-step_num-1].split(', ')[-1] == 'False' else 1 for _, value in info2.items()]
            
            dp = values + true_false
            
            second_traj.append(dp)
    second_data_train.append(second_traj)



    
for idx in range(int(total_size/5)):
    with open(f"../vulnerability/{data_sample_3_name}/{lis_3[idx]}") as f2:
        tall2 = json.load(f2)
        info2 = eval(tall2["info"])
    second_traj = []

    defender_0 = info2['defender_0']
    num_step = len(defender_0.split('\n'))

    # if the trajectory contains only 1 step, we need to repeat the data for 2 times.
    if num_step == 2:
        values_str = [re.findall(pattern, value.split('\n')[-2][8:]) for _, value in info2.items()]
        values = [float(element) for sublist in values_str for element in sublist]
        true_false = [0 if value.split('\n')[-2].split(', ')[-1] == 'False' else 1 for _, value in info2.items()]
        dp = values + true_false
        second_traj.append(dp)
        second_traj.append(dp)
        
    else:
        for k in range(step_num):
            values_str = [re.findall(pattern, value.split('\n')[k-step_num-1][8:]) for _, value in info2.items()]
            values = [float(element) for sublist in values_str for element in sublist]
            true_false = [0 if value.split('\n')[k-step_num-1].split(', ')[-1] == 'False' else 1 for _, value in info2.items()]
            
            dp = values + true_false
            
            second_traj.append(dp)
    second_data_train.append(second_traj)


np_first_save = np.array(first_data_train)
np_second_save = np.array(second_data_train)

# shuffle the data
np.random.shuffle(np_first_save)
np.random.shuffle(np_second_save)

print(f"np_first_save shape is {np_first_save.shape} and np_second_save shape is {np_second_save.shape}")

np.save(f"{data_save_path}/major_train_dataset.npy", np_first_save[:train_size])
np.save(f"{data_save_path}/minor_train_dataset.npy", np_second_save[:train_size])

np.save(f"{data_save_path}/major_valid_dataset.npy", np_first_save[train_size:train_size+valid_size])
np.save(f"{data_save_path}/minor_valid_dataset.npy", np_second_save[train_size:train_size+valid_size])

