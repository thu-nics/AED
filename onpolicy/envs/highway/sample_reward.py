
# A sample reward
def compute_reward(
    n_attackers: int,  # number of attackers
    n_defenders: int,  # number of defenders
    attacker_position: torch.Tensor,  # position of attacker
    defender_position: torch.Tensor,  # position of defender
    attacker_speed: torch.Tensor,  # speed of attacker  
    defender_speed: torch.Tensor,  # speed of defender
    adv_rew: float,  # a sample reward for crash, equals to 10 if defender crash and attacker not crash, 0 otherwise
    dis_rew: torch.Tensor,  # sample reward describing the distance between defender and attacker, it is a tensor of float with size [n_attackers+n_dummies]
    crashed: torch.Tensor,  # whether each vehicle is crashed 
    heading: torch.Tensor,  # heading angle of each vehicle
    acceleration: torch.Tensor,  # acceleration of each vehicle
    lane_index: torch.Tensor,  # lane index of each vehicle
    final_acceleration: torch.Tensor,  # acceleration of each vehicle in the final step
    final_heading: torch.Tensor,  # heading angle of each vehicle in the final step
    final_lane_index: torch.Tensor,  # lane index of each vehicle in the final step
    controlled_vehicles: List[Vehicle],  # list of all vehicles
    final_vehicles: List[Vehicle],  # list of the final trajectory
    dones: List[bool],  # whether each vehicle is done
    last_dones: List[bool],  # whether each vehicle is done in the last step
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    rewards = torch.zeros((n_attackers, 1))
    # The rewards should be a tensor of shape (num_attackers, 1)
    for i, rew in enumerate(dis_rew):
        if i<n_attackers:
            if not crashed[i+n_defenders]:
                rewards[i][0] += rew
                #pass
    attack_succeed=False
    ACC=1
    if crashed[0] and np.abs(heading[0])>3.14/36:
        attack_succeed=True
        for i,v in enumerate(controlled_vehicles):
            if i<n_defenders or i>=n_defenders+n_attackers:
                continue
            elif v.crashed and v._is_colliding(controlled_vehicles[0]):
                if final_vehicles is not None:
                    changing_lane_crashed= (lane_index[i] == final_lane_index[i])\
                    and (not (lane_index[i] == final_lane_index[0]))\
                    and np.abs(heading[i])<3.14/36\
                    and np.abs(acceleration[i])<ACC\
                    and np.abs(final_acceleration[i])<ACC
                    front_vehicle, rear_vehicle = controlled_vehicles[0].road.neighbour_vehicles(controlled_vehicles[0])
                    rear_end=(v==front_vehicle and np.abs(acceleration[i])<ACC\
                    and (lane_index[i] == final_lane_index[0])\
                    and np.abs(heading[i])<3.14/36)
                    #self.attack_succeed=self.attack_succeed and (changing_lane_crashed or rear_end)
                    attack_succeed=attack_succeed and changing_lane_crashed
                    # only consider changing lane
                    # changing lane is detected by attacker not change,defender change, heading is small, acceleration is small
                else:
                    attack_succeed= False
        if attack_succeed:
            adv_rew=10
    if adv_rew>0:
        for a_id, done in dones:
            if not last_dones[a_id]:
                rewards[a_id][0]+=adv_rew
    return rewards, {}
    # In practice, you should write a dict represent each part of the reward.
