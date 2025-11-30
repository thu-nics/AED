import re
import json
import os
import shutil

file_name = 'Highway_vi_3att_iteration1'
file_list = os.listdir(f"{file_name}/left")
print(f"len of file_list: {len(file_list)}")
step_num = 2
pattern = r'\d+\.\d+'


def classify_accident(trajectory_last, trajectory_second_last, num_att):
    if num_att == 2:
        crash_def, crash_att_1, crash_att_2 = trajectory_last[9], trajectory_last[10], trajectory_last[11]
        # two attackers
        if crash_att_1:
            involved_attacker_index = 1
        else:
            involved_attacker_index = 2
        # print(f"Involved attacker index: {involved_attacker_index}")
    elif num_att == 3:
        crash_def, crash_att_1, crash_att_2, crash_att_3 = trajectory_last[12], trajectory_last[13], trajectory_last[14], trajectory_last[15]
        # three attackers
        if crash_att_1:
            involved_attacker_index = 1
        elif crash_att_2:
            involved_attacker_index = 2
        else:
            involved_attacker_index = 3
        # print(f"Involved attacker index: {involved_attacker_index}")
    y_defender = trajectory_second_last[1]
    y_attacker = trajectory_second_last[1+involved_attacker_index*3]

    lane_width = 4
    epsilon = 2

    y_diff = y_defender - y_attacker
    if abs(y_diff) <= epsilon:
        return "Rear-end Collision"
    elif abs(y_diff - lane_width) <= epsilon:
        return "Left Collision"
    elif abs(y_diff + lane_width) <= epsilon:
        return "Right Collision"



for idx in range(len(file_list)):
    with open(f"{file_name}/left/{file_list[idx]}") as f1:
        tall1 = json.load(f1)
        info1 = eval(tall1["info"])
    first_traj = []
    for k in range(step_num):
        values_str = [re.findall(pattern, value.split('\n')[k-step_num-1][8:]) for _, value in info1.items()]
        values = [float(element) for sublist in values_str for element in sublist]
        true_false = [0 if value.split('\n')[k-step_num-1].split(', ')[-1] == 'False' else 1 for _, value in info1.items()]
        # include actions
        
        dp = values + true_false
        first_traj.append(dp)

    classify = classify_accident(first_traj[-1], first_traj[-2], 3)
    # print(f"idx {idx}: Classify: {classify}")
    if classify == "Rear-end Collision":
        # write it into a folder
        new_path = f"{file_name}/rear"
        shutil.move(f"{file_name}/left/{file_list[idx]}", new_path)
        print(f"{file_list[idx]} is moved to others!!!")
