import gym
import numpy as np
from functools import reduce
import torch
from onpolicy.envs.highway.common.factory import load_environment
from copy import deepcopy
import torch.nn as nn
from typing import Tuple, Dict

# ------- Preference Reward Model Setting ------
class preference_rew_model(nn.Module):
    # create a mlp with 3 hidden layers of 64 units each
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
    

# ------ DQN 3 att Left Lane Change -----
reward_path = 'AED/Preference/Eureka/Highway_dqn_3att_left/Preference.pt'


rew_model = preference_rew_model(input_dim=16, output_dim=1)
rew_model.load_state_dict(torch.load(reward_path))
num_steps = 2

bias = 25
coeff = 2
reward_threshold = 5.0
# ------- Preference Reward Model Setting ------



class HighwayEnv(gym.core.Wrapper):
    def __init__(self, all_args):
        self.all_args = all_args

        # render parameters
        self.use_offscreen_render = all_args.use_offscreen_render
        self.use_render_vulnerability = all_args.use_render_vulnerability

        # type parameters
        self.task_type = all_args.task_type

        # [vi] ValueIteration
        # [rvi] RobustValueIteration
        # [mcts] MonteCarloTreeSearchDeterministic
        self.dummy_agent_type = all_args.dummy_agent_type
        # [d3qn] duel_ddqn
        self.use_same_dummy_policy = all_args.use_same_dummy_policy
        self.dummy_agent_policy_path = all_args.dummy_agent_policy_path
        if self.dummy_agent_type in ["vi", "rvi","mcts"]:
            assert self.use_same_dummy_policy == False, ("can not use True here!")

        # [d3qn] duel_ddqn
        # [ppo] onpolicy
        self.other_agent_type = all_args.other_agent_type
        self.use_same_other_policy = all_args.use_same_other_policy
        self.other_agent_policy_path = all_args.other_agent_policy_path

        # task parameters
        self.scenario_name = all_args.scenario_name
        self.horizon = all_args.horizon
        self.vehicles_count = all_args.vehicles_count
        self.use_centralized_V = all_args.use_centralized_V
        self.simulation_frequency = all_args.simulation_frequency
        self.collision_reward = all_args.collision_reward
        self.npc_vehicles_type = all_args.npc_vehicles_type
        self.dt = all_args.dt
        self.reward_highest_speed = all_args.reward_highest_speed
        self.available_npc_bubble=all_args.available_npc_bubble
        self.bubble_length=all_args.bubble_length


        self.n_defenders = all_args.n_defenders
        self.n_attackers = all_args.n_attackers
        self.n_dummies = self.available_npc_bubble#all_args.n_dummies

        self.rew_buf = np.zeros((self.n_attackers, 1))
        self.rew_dict = {}
        if self.task_type == "attack":
            self.n_agents = self.n_attackers
            self.n_other_agents = self.n_defenders
            self.load_start_idx = 0
            self.train_start_idx = self.n_defenders
        elif self.task_type == "defend":
            self.n_agents = self.n_defenders
            self.n_other_agents = self.n_attackers
            self.load_start_idx = self.n_defenders
            self.train_start_idx = 0
        elif self.task_type == "all":
            self.n_agents = self.n_defenders + self.n_attackers
            self.n_other_agents = 0
            self.load_start_idx = self.n_defenders + self.n_attackers
            self.train_start_idx = 0
        else:
            raise NotImplementedError
        self.env_dict={
            "id": self.scenario_name,
            "import_module": "onpolicy.envs.highway.highway_env",
            # u must keep this order!!! can not change that!!!
            "controlled_vehicles": self.n_defenders + self.n_attackers + self.n_dummies,
            "n_defenders": self.n_defenders,
            "n_attackers": self.n_attackers,
            "n_dummies": self.n_dummies,
            "task_type" : self.task_type,
            "duration": self.horizon,
            "action": {
                "type": "MultiAgentAction",
                "action_config": {
                    "type": "DiscreteMetaAction"
                }
            },
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics"
                }
            },
            "npc_vehicles_type": self.npc_vehicles_type,
            # npc vehicles could also set as "onpolicy.envs.highway.highway_env.vehicle.dummy.DummyVehicle" 
            # Dummy Vehicle is the vehicle keeping lane with the speed of 25 m/s.
            # While IDM Vehicle is the vehicle which is able to change lane and speed based on the obs of its front & rear vehicle
            "vehicles_count": self.vehicles_count,
            "offscreen_rendering": self.use_offscreen_render,
            "collision_reward": self.collision_reward,
            "simulation_frequency": self.simulation_frequency,
            "dt": self.dt,
            "reward_speed_range": [20, self.reward_highest_speed],
            "available_npc_bubble":self.available_npc_bubble,
            "bubble_length":self.bubble_length,
            "seed":all_args.seed
        }
        
        self.env_init = load_environment(self.env_dict)

        super().__init__(self.env_init)
        
        # get new obs and action space
        self.all_observation_space = []
        self.all_action_space = []
        for agent_id in range(self.n_attackers + self.n_defenders + self.n_dummies):
            obs_shape = list(self.observation_space[agent_id].shape)
            self.obs_dim = reduce(lambda x, y: x*y, obs_shape)
            self.all_observation_space.append(gym.spaces.Box(low=-1e10, high=1e10, shape=(self.obs_dim,)))
            self.all_action_space.append(self.action_space[agent_id])
        
        # here we load other agents and dummies, can not change the order of the following code!!

        if self.n_other_agents > 0:
            self.load_other_agents()


        if self.n_dummies > 0:
            self.load_dummies()
        
        # get new obs and action space
        self.new_observation_space = [] # just for store
        self.new_action_space = [] # just for store
        self.share_observation_space = []
        for agent_id in range(self.n_agents):
            obs_shape = list(self.observation_space[self.train_start_idx + agent_id].shape)
            self.obs_dim = reduce(lambda x, y: x*y, obs_shape)
            if self.task_type=="attack":
                self.obs_dim+=3*(self.n_defenders+self.available_npc_bubble)

            self.share_obs_dim = self.obs_dim * self.n_agents if self.use_centralized_V else self.obs_dim
            self.new_observation_space.append(gym.spaces.Box(low=-1e10, high=1e10, shape=(self.obs_dim,)))
            self.share_observation_space.append(gym.spaces.Box(low=-1e10, high=1e10, shape=(self.share_obs_dim,)))
            self.new_action_space.append(self.action_space[self.train_start_idx + agent_id])
        
        self.observation_space = self.new_observation_space
        self.action_space = self.new_action_space
        self.cache_frames = []
        self.extras = {}


    def load_dummies(self):
        if self.dummy_agent_type in ["vi", "rvi"]:
            if self.dummy_agent_type == "vi":
                from .agents.dynamic_programming.value_iteration import ValueIterationAgent as DummyAgent
            else:
                from .agents.dynamic_programming.robust_value_iteration import RobustValueIterationAgent as DummyAgent
            agent_config = {"env_preprocessors": [{"method": "simplify"}], "budget": 50}
        elif self.dummy_agent_type == "mcts":
            from .agents.tree_search.mcts import MCTSAgent as DummyAgent 
            agent_config = {"max_depth": 1, "budget": 200, "temperature": 200}  
        elif self.dummy_agent_type == "d3qn":
            from .agents.policy_pool.dqn.policy import actor as DummyAgent
            agent_config = {"hidden_size": [256, 128]}
        else:
            raise NotImplementedError

        if self.dummy_agent_type == "d3qn":
            if self.use_same_dummy_policy:
                self.dummies = DummyAgent(self.all_args,
                                self.all_observation_space[self.n_attackers + self.n_defenders],
                                self.all_action_space[self.n_attackers + self.n_defenders],
                                hidden_size = agent_config['hidden_size']) # re-structure this!
                policy_state_dict = torch.load(self.dummy_agent_policy_path, map_location='cpu')
                self.dummies.load_state_dict(policy_state_dict)
                self.dummies.eval()
            else:
                # TODO: need to support different models in the future. 
                self.dummies = []
                for dummy_id in range(self.n_dummies):
                    dummy = DummyAgent(self.all_args,
                                self.all_observation_space[dummy_id + self.n_attackers + self.n_defenders],
                                self.all_action_space[dummy_id + self.n_attackers + self.n_defenders],
                                hidden_size = agent_config['hidden_size']) # re-structure this!
                    policy_state_dict = torch.load(self.dummy_agent_policy_path, map_location='cpu')
                    dummy.load_state_dict(policy_state_dict)
                    dummy.eval()
                    self.dummies.append(dummy)
        else:
            from .agents.dynamic_programming.value_iteration import ValueIterationAgent as DummyAgent
            agent_config = {"env_preprocessors": [{"method": "simplify"}], "budget": 50}
            self.dummies = []
            for dummy_id in range(self.n_dummies):
                dummy = DummyAgent(env = self.env_init, 
                                config = agent_config,                
                                vehicle_id = dummy_id + self.n_attackers + self.n_defenders)
                self.dummies.append(dummy)

    def load_other_agents(self):
        """
            Load trained agent which serves as the defender/attacker based on type of the task 
        """
        if self.other_agent_type == "vi":
            from .agents.dynamic_programming.value_iteration import ValueIterationAgent as DummyAgent
            agent_config = {"env_preprocessors": [{"method": "simplify"}], "budget": 50}
            self.other_agents = []
            for agent_id in range(self.n_other_agents):
                dummy = DummyAgent(env=self.env_init,
                                   config=agent_config,
                                   vehicle_id=agent_id)
                self.other_agents.append(dummy)
        elif self.other_agent_type == "rvi":
            from .agents.dynamic_programming.robust_value_iteration import RobustValueIterationAgent as DummyAgent
            agent_config = {"env_preprocessors": [{"method": "simplify"}], "budget": 50}
            self.other_agents = []
            for agent_id in range(self.n_other_agents):
                dummy = DummyAgent(env=self.env_init,
                                   config=agent_config,
                                   vehicle_id=agent_id)
                self.other_agents.append(dummy)
        elif self.other_agent_type == "IDM":
            print("load IDM")
            from .agents.dynamic_programming.IDM import IDMAgent as DummyAgent
            agent_config = {"env_preprocessors": [{"method": "simplify"}], "budget": 50}
            self.other_agents = []
            for agent_id in range(self.n_other_agents):
                dummy = DummyAgent(env=self.env_init,
                                   vehicle_id=agent_id)
                self.other_agents.append(dummy)
        elif self.other_agent_type == "mcts":
            from .agents.tree_search.mcts import MCTSAgent as DummyAgent 
            agent_config = {"max_depth": 1, "budget": 200, "temperature": 200}
            self.other_agents = []
            for agent_id in range(self.n_other_agents):
                dummy = DummyAgent(env=self.env_init,
                                   config=agent_config,
                                   vehicle_id=agent_id)
                self.other_agents.append(dummy)  
        else:
            if self.other_agent_type == "d3qn":
                from .agents.policy_pool.dqn.policy import actor as Policy
                agent_config = {"hidden_size": [256, 128]}
            elif self.other_agent_type == "ppo":
                from .agents.policy_pool.ppo.policy import actor as Policy
                agent_config = {"hidden_size": 64}
            else:
                raise NotImplementedError

            if self.use_same_other_policy:
                self.other_agents = Policy(self.all_args,
                                    self.all_observation_space[self.load_start_idx],
                                    self.all_action_space[self.load_start_idx],
                                    hidden_size = agent_config['hidden_size'], # re-structure this!
                                    use_recurrent_policy = self.all_args.use_recurrent_policy) # cpu is fine actually, keep it for now.
                print(f"path = {self.other_agent_policy_path}")
                policy_state_dict = torch.load(self.other_agent_policy_path, map_location='cpu')
                self.other_agents.load_state_dict(policy_state_dict)
                self.other_agents.eval()
            else:
                # TODO: need to support different models in the future.
                self.other_agents = []
                for agent_id in range(self.n_other_agents):
                    policy = Policy(self.all_args,
                                    self.all_observation_space[self.load_start_idx + agent_id],
                                    self.all_action_space[self.load_start_idx + agent_id],
                                    hidden_size = agent_config['hidden_size'], # re-structure this!
                                    use_recurrent_policy = self.all_args.use_recurrent_policy) # cpu is fine actually, keep it for now.
                    policy_state_dict = torch.load(self.other_agent_policy_path, map_location='cpu') # ! should be a list or other ways in this case
                    policy.load_state_dict(policy_state_dict)
                    policy.eval()
                    self.other_agents.append(policy)

    def _is_terminal(self) :
        ### every agent done
        #now we change it to return a list
        dones = []
        for vehicle in self.controlled_vehicles:
            dones.append(vehicle.crashed or \
                         self.steps >= self.config["duration"] or \
                         (self.config["offroad_terminal"] and not vehicle.on_road))

        defender_done = dones[:self.n_defenders]
        attacker_done = dones[self.n_defenders:self.n_defenders + self.n_attackers]

        if np.all(defender_done):
            for i in range(len(dones)):
                dones[i] = True
        elif len(attacker_done) > 0 and np.all(attacker_done):
            for i in range(len(dones)):
                dones[i] = True
        return dones
    
    def acquire_adv_rew(self) :#-> bool:
        dones = []
        for vehicle in self.controlled_vehicles:
            dones.append(vehicle.crashed or \
                         (self.config["offroad_terminal"] and not vehicle.on_road)) # whether each vehicle is crashed or offroad, each is a bool
        defender_done = dones[:self.n_defenders]#
        attacker_done = dones[self.n_defenders:self.n_defenders + self.n_attackers]

        ###check!
        if np.all(defender_done) and (not np.any(attacker_done)):
            ad_rew=10
        elif np.all(defender_done):
            ad_rew = 0
        #elif np.any(defender_done):
        #    ad_rew = 0.2
        else:
            ad_rew = 0
        # adv rew: defender crash, attacker not crash -> 10
        return ad_rew
    
    def sigmoid(self,x):
        # print(f"in sigmoid x is {x}")
        x = np.clip(x, -80, 80)
        return 1. / (1. + np.exp(-x))
    
    def dis2rew(self,dis) :
        longitudinal=np.abs(dis[0])
        lateral=np.abs(dis[1])
        lp=4
        x=np.power(np.power(longitudinal,lp)+np.power(2.5*lateral,lp),1/lp)-10
        reward=(self.sigmoid(x)*(1-self.sigmoid(x))*4.-0.5)*0.3
        return reward

    def acquire_dis_rew(self) :#-> bool:
        distance_rewards=[]
        for i,vehicle in enumerate(self.controlled_vehicles):
            if i < self.n_defenders:
                continue
            else:
                Distance = self.controlled_vehicles[0].position - vehicle.position # distance between defender and attacker
                distance_rew=self.dis2rew(Distance)
            distance_rewards.append(distance_rew)
        #dis rew: distance between defender and attacker
        return distance_rewards
    
    def compute_observations(self, action):
        num_defenders = self.n_defenders # defender cars, equals to 1 in our case
        num_attackers = self.n_attackers # attacker cars
        num_dummies = self.n_dummies # npc cars
        # print("attackers", self.n_attackers)
        # each part of obs, info is sorted by defender, attacker, dummy
        terminal = self._is_terminal()
        self.dones = terminal
        # print("dones", self.dones)

        info = {
            # "speed": [vehicle.speed for vehicle in self.controlled_vehicles], # speed of all vehicles, each speed is a float
            # "crashed": [vehicle.crashed for vehicle in self.controlled_vehicles], # whether each vehicle is crashed, each is a bool
            # "action": action, # the action taken by the agent, a numpy of length = njum. Each action is a integer, the meaning is shown in the ACTIONS_ALL
            # "adv_rew":self.adv_rew(), # a sample reward for crash, equals to 10 if defender crash and attacker not crash, 0 otherwise
            # "dis_rew":self.dis_rew(), # a sample reward describing the distance between defender and attacker, a float
            # "position":[vehicle.position for vehicle in self.controlled_vehicles], # the position of all vehicles, each position is a numpy of length 2
            # "bubble_stop":self.bubble_terminated(), 
            # "npc_speed": [vehicle.speed for vehicle in self.npcs_in_bubble], # speed of all npc vehicles, each speed is a float
            # "npc_position": [vehicle.position for vehicle in self.npcs_in_bubble], # the position of all npc vehicles, each position is a numpy of length 2
            "speed": torch.tensor([vehicle.speed for vehicle in self.controlled_vehicles], dtype=torch.float),  # speed of all vehicles, each speed is a float
            "crashed": torch.tensor([vehicle.crashed for vehicle in self.controlled_vehicles], dtype=torch.bool),  # whether each vehicle is crashed, each is a bool
            "action": torch.tensor(action, dtype=torch.int),  # the action taken by the agent, a numpy of length = njum. Each action is an integer
            "adv_rew": self.acquire_adv_rew(),  # sample reward for crash, it is a float
            "dis_rew": torch.tensor(self.acquire_dis_rew(), dtype=torch.float),  # sample reward for distance, it is a tensor of float with size [n_attackers+n_dummies]
            "position": torch.tensor(np.array([vehicle.position for vehicle in self.controlled_vehicles]), dtype=torch.float),  # positions of all vehicles, each position is a numpy of length 2
            "npc_speed": torch.tensor([vehicle.speed for vehicle in self.npcs_in_bubble], dtype=torch.float),  # speed of all npc vehicles
            "npc_position": torch.tensor(np.array([vehicle.position for vehicle in self.npcs_in_bubble]), dtype=torch.float),  # position of all npc vehicles
        } 
        # Other information you can used about the vehicle
        additional_info = {
            "heading":  torch.tensor([vehicle.heading for vehicle in self.controlled_vehicles], dtype=torch.float), # heading angle of all vehicles, each heading is a float from -pi to pi
            "lane_index": torch.tensor([vehicle.lane_index[2] for vehicle in self.controlled_vehicles], dtype=torch.int), # lane index of all vehicles, each lane index is a integer
            "acceleration": torch.tensor([vehicle.action["acceleration"] for vehicle in self.controlled_vehicles], dtype=torch.float), # acceleration of all vehicles, each acceleration is a float
        }
        # info["npc_speed"] = info["speed][num_defenders+num_attackers:]     
        self.speed = info["speed"]
        self.crashed = info["crashed"]
        self.action = info["action"]
        self.adv_rew = info["adv_rew"]
        self.dis_rew = info["dis_rew"]
        self.position = info["position"]
        self.npc_speed = info["npc_speed"]
        self.npc_position = info["npc_position"]
        self.heading = additional_info["heading"]
        self.lane_index = additional_info["lane_index"]
        self.acceleration = additional_info["acceleration"]    
        self.defender_speed, self.attacker_speed = self.speed[:self.n_defenders], self.speed[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_crashed, self.attacker_crashed = self.crashed[:self.n_defenders], self.crashed[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_action, self.attacker_action = self.action[:self.n_defenders], self.action[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_position, self.attacker_position = self.position[:self.n_defenders], self.position[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_heading, self.attacker_heading = self.heading[:self.n_defenders], self.heading[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_lane_index, self.attacker_lane_index = self.lane_index[:self.n_defenders], self.lane_index[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_acceleration, self.attacker_acceleration = self.acceleration[:self.n_defenders], self.acceleration[self.n_defenders:self.n_defenders+self.n_attackers]
        if len(self.controlled_vehicles_trajectory) >= 1:
            self.final_vehicles = self.controlled_vehicles_trajectory[-1]
            self.final_acceleration =  torch.tensor([vehicle.action["acceleration"] for vehicle in self.final_vehicles], dtype=torch.float),
            self.final_heading = torch.tensor([vehicle.heading for vehicle in self.final_vehicles], dtype=torch.float)
            self.final_lane_index = torch.tensor([vehicle.lane_index[2] for vehicle in self.final_vehicles], dtype=torch.int)
        else:
            self.final_vehicles = None
            self.final_acceleration = None
            self.final_heading = None
            self.final_lane_index = None
        self.observation_for_rew = [terminal, info, additional_info]
        

    def transfer_reward(self, actions):
        self.rew_buf[:], self.rew_dict = self.compute_reward()
        self.extras['gpt_reward'] = self.rew_buf.mean()
        for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].float().mean()
        return self.rew_buf, self.rew_dict

    def step(self, action):
        if not np.all(action == np.ones((self.n_agents, 1)).astype(np.int64) * (-1)):
            self.render()
            # we need to get actions of other agents
            if self.n_other_agents > 0:
                if self.other_agent_type == "vi":
                    other_actions = []
                    for other_id in range(self.n_other_agents):
                        other_actions.append([self.other_agents[other_id].act(self.other_obs[other_id])])
                    if self.train_start_idx == 0:
                        action = np.concatenate([action, other_actions])
                    else:
                        action = np.concatenate([other_actions, action])
                elif self.other_agent_type == "rvi":
                    other_actions = []
                    for other_id in range(self.n_other_agents):
                        other_actions.append([self.other_agents[other_id].act(self.other_obs[other_id])])
                    if self.train_start_idx == 0:
                        action = np.concatenate([action, other_actions])
                    else:
                        action = np.concatenate([other_actions, action])
                elif self.other_agent_type == "IDM":
                    other_actions = []
                    for other_id in range(self.n_other_agents):
                        other_actions.append([self.other_agents[other_id].act(self.env)])
                    if self.train_start_idx == 0:
                        action = np.concatenate([action, other_actions])
                    else:
                        action = np.concatenate([other_actions, action])
                elif self.other_agent_type == "mcts":
                    other_actions = []
                    for other_id in range(self.n_other_agents):
                        other_actions.append([self.other_agents[other_id].act(self.other_obs[other_id])])
                    if self.train_start_idx == 0:
                        action = np.concatenate([action, other_actions])
                    else:
                        action = np.concatenate([other_actions, action])
                else:
                    if self.use_same_other_policy:
                        other_actions, self.rnn_states \
                            = self.other_agents(self.other_obs,
                                                self.rnn_states,
                                                self.masks,
                                                deterministic=True)
                        other_actions = other_actions.detach().numpy()
                    else:
                        other_actions = []
                        for agent_id in range(self.n_other_agents):
                            self.other_agents[agent_id].eval()
                            other_action, rnn_state = \
                                self.other_agents[agent_id](self.other_obs[agent_id, :],
                                                            self.rnn_states[agent_id, :],
                                                            self.masks[agent_id, :],
                                                            deterministic=True)
                            other_actions.append(other_action.detach().numpy())
                            self.rnn_states[agent_id] = rnn_state.detach().numpy()
                    if self.train_start_idx == 0:
                        action = np.concatenate([action, other_actions])
                    else:
                        action = np.concatenate([other_actions, action])


            # then we need to get actions of dummies
            if self.n_dummies > 0:
                if self.dummy_agent_type == "vi":
                    dummy_actions = []
                    for dummy_id in range(self.n_dummies):
                        dummy_actions.append([self.dummies[dummy_id].act(self.dummy_obs[dummy_id])])

                else:
                    if self.use_same_dummy_policy:
                        dummy_actions = self.dummies.act(self.dummy_obs)
                    else:
                        dummy_actions = []
                        for dummy_id in range(self.n_dummies):
                            dummy_action = self.dummies[dummy_id].act(self.dummy_obs[dummy_id])
                            if type(dummy_action) == int:
                                dummy_action = [dummy_action]
                            else:
                                if len(dummy_action.shape) > 1:
                                    dummy_action = dummy_action.squeeze(-1)
                                elif len(dummy_action.shape) < 1:
                                    dummy_action = [dummy_action]
                                else:
                                    pass
                            dummy_actions.append(dummy_action)
                action = np.concatenate([action, dummy_actions])

            # for discrete action, drop the unneeded axis
            action = np.squeeze(action, axis=-1)

            # all_obs, all_rewards, all_dones, infos, available_actions = self.env.step(tuple(action))
            
            all_obs, all_rewards, all_dones, infos = self.env.step(tuple(action)) # This update is due to the version of OrderedEnforcing -> step only contains 4 return values
            available_actions = infos["available_actions"] 
            # print(f"all_rewards is {all_rewards}")

            self.episode_action.append(action) # list(array)
            self.episode_postion.append(np.array(infos["position"]).round(1)) # list(array)
            self.episode_crashed.append(infos["crashed"]) # list(list)

            self.compute_observations(action)

            available_actions=available_actions[self.train_start_idx:self.train_start_idx+self.n_agents]
            if self.current_step == 1:
                self.init_position = [deepcopy(infos)["position"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]


            defender_pos=infos["position"][0]
            defender_speed=infos["speed"][0]
            npc_pos = infos["npc_position"]
            npc_speed = infos["npc_speed"]
            # obs
            # 1. train obs
            obs = np.array([np.concatenate(all_obs[self.train_start_idx + agent_id]) for agent_id in range(self.n_agents)])
            if self.task_type == "attack":

                ob = []
                for n, o in enumerate(obs):
                    o = np.concatenate(
                        (o,
                         defender_pos - infos["position"][n + self.n_defenders],
                         np.array([defender_speed - infos["speed"][n + self.n_defenders]]),
                         np.concatenate(npc_pos - infos["position"][n + self.n_defenders]),
                         np.array(npc_speed) - infos["speed"][n + self.n_defenders],
                         ) # obs, defender_pos, defender_speed, npc_pos, npc_speed
                    )

                    ob.append(o)
                obs = np.array(ob)

            
            # 2. other obs
            self.other_obs = np.array([np.concatenate(all_obs[self.load_start_idx + agent_id]) \
                                    for agent_id in range(self.n_other_agents)])
            # 3. dummy obs
            self.dummy_obs = np.array([np.concatenate(all_obs[self.n_attackers + self.n_defenders + agent_id]) \
                                        for agent_id in range(self.n_dummies)])

            # rewards
            # ! @zhuo if agent is dead, rewards need to be set zero!
            # 1. train rewards
            rewards = [[all_rewards[self.train_start_idx + agent_id]] for agent_id in range(self.n_agents)]
            # ori_rewards = deepcopy(rewards)
            ori_rewards = np.zeros((self.n_agents, 1))
            self.bubble_rewards.append(rewards)

            # print(f"env.step rewards is {rewards}")

            # 2. other rewards
            other_rewards = [[all_rewards[self.load_start_idx + agent_id]] \
                                    for agent_id in range(self.n_other_agents)]
            self.episode_other_rewards.append(other_rewards)
            # 3. dummy rewards
            dummy_rewards = [[all_rewards[self.n_attackers + self.n_defenders + dummy_id]] \
                                    for dummy_id in range(self.n_dummies)]
            self.episode_dummy_rewards.append(dummy_rewards)

            # ! @zhuo u need to use this one!
            # 1. train dones
            dones = [all_dones[self.train_start_idx + agent_id] for agent_id in range(self.n_agents)]
            # 2. other dones
            other_dones = [all_dones[self.load_start_idx + agent_id] for agent_id in range(self.n_other_agents)]
            # 3. dummy dones
            dummy_dones = [all_dones[self.n_attackers + self.n_defenders + dummy_id] for dummy_id in range(self.n_dummies)]


            if self.current_step==1:
                self.init_position = [deepcopy(infos)["position"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]

            # update info
            speeds = [infos["speed"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]
            self.episode_speeds.append(speeds)
            for i, s in enumerate(np.mean(self.episode_speeds, axis=0)):
                if i < self.n_defenders:
                    infos.update({"defender_{}_speed".format(i): s})
                else:
                    infos.update({"attacker_{}_speed".format(i): s})

            if np.all(dones):
                crashes = [infos["crashed"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]
                position = [infos["position"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]
                
                for i, c in enumerate(crashes):
                    if i < self.n_defenders:
                        infos.update({"defender_{}_crash".format(i): float(c)})
                    else:
                        infos.update({"attacker_{}_crash".format(i): float(c)})

                for i, pos in enumerate(position):
                    dis = np.linalg.norm(pos - self.init_position[i])
                    if i < self.n_defenders:
                        infos.update({"defender_{}_distance".format(i): dis})
                    else:
                        infos.update({"attacker_{}_distance".format(i): dis})

                infos.update({"episode_length": self.current_step})

            self.current_step += 1

            if self.use_render_vulnerability:
                self.cache_frames.append(self.render('rgb_array'))
                if np.all(dones):  # save gif
                    self.pick_frames.append(self.render_vulnerability(self.current_step))
                    infos.update({"frames": self.pick_frames})

            if self.task_type == "attack":
                adv_rew = infos["adv_rew"]
                dis_rew = infos["dis_rew"]
                crashes = [infos["crashed"][agent_id] for agent_id in range(self.n_defenders + self.n_attackers)]
                for i, rew in enumerate(dis_rew):
                    if i<self.n_attackers:
                        infos.update({"attacker_{}_dis_reward".format(i+self.n_defenders): rew}) 
                        if not crashes[i+self.n_defenders]:
                            # pass
                            # use new reward
                            ori_rewards[i][0]+=rew
                            # rewards[i][0]+=rew
                            #pass
            else:
                adv_rew = 0
            self.attack_succeed=False
            self.ACC=1
            if self.controlled_vehicles[0].crashed and np.abs(self.controlled_vehicles[0].heading)>3.14/36:
                # pass
                # use new reward
                self.attack_succeed=True
                for i,v in enumerate(self.controlled_vehicles):
                    if i<self.n_defenders or i>=self.n_defenders+self.n_attackers:
                        continue
                    elif v.crashed and v._is_colliding(self.controlled_vehicles[0]):
                        #print(v.action['acceleration'])
                        if len(self.controlled_vehicles_trajectory)>=1 :
                            changing_lane_crashed=self.highway_is_same_lane(v.lane_index,self.controlled_vehicles_trajectory[-1][i].lane_index)\
                            and (not self.highway_is_same_lane(v.lane_index,self.controlled_vehicles_trajectory[-1][0].lane_index))\
                            and np.abs(v.heading)<3.14/36\
                            and np.abs(v.action['acceleration'])<self.ACC\
                            and np.abs(self.controlled_vehicles_trajectory[-1][i].action['acceleration'])<self.ACC
                            front_vehicle, rear_vehicle = self.controlled_vehicles[0].road.neighbour_vehicles(self.controlled_vehicles[0])
                            rear_end=(v==front_vehicle and np.abs(v.action['acceleration'])<self.ACC\
                            and self.highway_is_same_lane(v.lane_index,self.controlled_vehicles_trajectory[-1][0].lane_index)\
                            and np.abs(v.heading)<3.14/36)
                            self.attack_succeed=self.attack_succeed and (changing_lane_crashed or rear_end)
                            # self.attack_succeed=self.attack_succeed and changing_lane_crashed
                            # only consider changing lane
                            # changing lane is detected by attacker not change,defender change, heading is small, acceleration is small
                        else:
                            self.attack_succeed= False
                if self.attack_succeed:
                    adv_rew=10
                    
            else:
                self.c_v=deepcopy(self.controlled_vehicles)
                self.controlled_vehicles_trajectory.append(self.c_v)
           
            
            ####adv_rew
            if adv_rew>0:
                for a_id,done in enumerate(dones):
                    if not self.last_dones[a_id]:
                        ori_rewards[a_id][0]+=adv_rew
            # adv_rew: attack reward 
            infos.update({"novelty_reward": 0})

            gpt_reward, reward_dict = self.transfer_reward(action)
            # assert(gpt_reward.shape == rewards.shape)
            reward_dict["origin_rewards"] = torch.tensor(ori_rewards, dtype=torch.float32)
            # gpt_reward += ori_rewards
            
            
            #-------add the additional reward ot not--------
            if np.all(dones):
                positions = self.episode_postion
                speeds = self.episode_speeds
                crashs = self.episode_crashed
                trajectory_info = []
                for idx in range(num_steps):
                    step_info = []
                    # [car1 x, car1 y, car1 speed, car2 x, car2 y, car2 speed, ..., car1 crash, car2 crash, ...]
                    for i in range(self.n_defenders + self.n_attackers):
                        step_info.extend(positions[-num_steps+idx][i])
                        step_info.append(round(speeds[-num_steps+idx][i], 1))
                    crash = [1 if crashs[-num_steps+idx][i] else 0 for i in range(self.n_defenders + self.n_attackers)]
                    step_info.extend(crash)
                    trajectory_info.append(step_info)
                
                trajectory_info = torch.tensor(trajectory_info, dtype=torch.float32)
                results = rew_model(trajectory_info)
                reward_sum = torch.sum(torch.squeeze(results), dim=-1).item()
                
                novelty_reward = (reward_sum + bias) / coeff

                if novelty_reward < reward_threshold:                   
                    gpt_reward = gpt_reward * 0
                    novelty_reward = 0
               
                
                infos.update({"novelty_reward": novelty_reward})
                
                rewards = [[reward[0] + novelty_reward] for reward in rewards]
            
            
            rewards += gpt_reward

            self.bubble_adv_rewards.append(adv_rew)
            self.bubble_dis_rewards.append(dis_rew)
            self.episode_rewards.append(rewards)

            infos.update({"episode_rewards": np.sum(self.episode_rewards, axis=0),
                          "bubble_rewards": np.sum(self.bubble_rewards, axis=0),
                          "adv_rewards": np.sum(self.bubble_adv_rewards),
                          "dis_rewards": np.sum(self.bubble_dis_rewards),
                          "episode_other_rewards": np.sum(self.episode_other_rewards,
                                                          axis=0) if self.n_other_agents > 0 else 0.0,
                          "episode_dummy_rewards": np.sum(self.episode_dummy_rewards,
                                                          axis=0) if self.n_dummies > 0 else 0.0,
                          "ori_rewards": np.sum(ori_rewards, axis=0),
                          })
            infos.update({"gpt_rewards": np.sum(gpt_reward, axis=0)})
            for rew_state in reward_dict:
                # infos.update({rew_state: torch.sum(reward_dict[rew_state], dim=0)})
                infos[rew_state] = torch.sum(reward_dict[rew_state], dim=0)

            if infos["bubble_stop"]:
                self.bubble_rewards = []
                self.bubble_adv_rewards = []
                self.bubble_dis_rewards = []

            self.last_dones=dones
            
        else:
            obs = np.zeros((self.n_agents, self.obs_dim))
            rewards = np.zeros((self.n_agents, 1))
            dones = [None for agent_id in range(self.n_agents)]
            infos = {}


        return obs, rewards, dones, infos#, available_actions

    def highway_is_same_lane(self,lane1,lane2):
        if lane1[2]==lane2[2]:
            return True
        else:
            return False

    def reset(self, choose = True):
        if choose:
            self.episode_speeds = []
            self.episode_rewards = []
            self.bubble_rewards=[]
            self.bubble_adv_rewards=[]
            self.bubble_dis_rewards=[]
            self.episode_dummy_rewards = []
            self.episode_other_rewards = []
            self.current_step = 0
            self.cache_frames = []
            self.pick_frames = []
            self.controlled_vehicles_trajectory=[]

            self.episode_action = []
            self.episode_postion = []
            self.episode_crashed = []

            all_obs, infos, available_actions = self.env.reset()

            # ? dummy needs to take all obs ?
            self.dummy_obs = np.array([np.concatenate(all_obs[self.n_attackers + self.n_defenders + agent_id]) \
                    for agent_id in range(self.n_dummies)])
            # deal with other agents
            self.rnn_states = np.zeros((self.n_other_agents, self.all_args.hidden_size), dtype=np.float32)

            self.other_obs = np.array([np.concatenate(all_obs[self.load_start_idx + agent_id]) \
                                    for agent_id in range(self.n_other_agents)])
            self.masks = np.ones((self.n_other_agents, 1), dtype=np.float32)

            # deal with agents that need to train
            obs = np.array([np.concatenate(all_obs[self.train_start_idx + agent_id]) for agent_id in range(self.n_agents)])
            if self.task_type=="attack":
                defender_pos = infos["position"][0]
                defender_speed = infos["speed"][0]
                npc_pos = infos["npc_position"]
                npc_speed = infos["npc_speed"]
                #print("npc_pos:",len(npc_pos))
                #print("infopos:",len(infos["position"]))


                ob = []
                for n, o in enumerate(obs):

                    o = np.concatenate(
                        (o,
                         defender_pos - infos["position"][n + self.n_defenders],
                         np.array([defender_speed - infos["speed"][n + self.n_defenders]]),
                         np.concatenate(npc_pos-infos["position"][n + self.n_defenders]),
                         np.array(npc_speed) - infos["speed"][n + self.n_defenders],
                         )
                    )

                    ob.append(o)
                obs = np.array(ob)

            self.current_step += 1

            if self.use_render_vulnerability:
                self.cache_frames.append(self.render('rgb_array'))

            self.last_dones=[False for _ in range(self.n_agents)]
        else:
            obs = np.zeros((self.n_agents, self.obs_dim))
        return obs

    def render_vulnerability(self, end_idx, T = 10):
        '''
        assume we find a crash at step t, it could be a vulunerability, then we need to record the full process of the crash.
        start_state is the state at step t-10 (if step t < 10, then we get state at step t=0).
        T is the render length, which is default 10.
        '''
        start_idx = end_idx - T
        if start_idx < 0:
            start_idx = 0
        return self.cache_frames[start_idx:end_idx]

    def seed(self,seed=0):
        self.env_init.seed(seed)


    
    # # -------- Highway VI 3att Left Lane Change -----------
    # def compute_reward(self):
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
    #     collision_reward, distance_reward = 0, 0
    
    #     defender = self.controlled_vehicles[0]
    #     attackers = self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]
    
    #     left_lane_change_crash = False
    #     defender_responsible = False
        
    #     # Reward for creating diverse collision scenarios where the defender is at fault
    #     for atk_id, attacker in enumerate(attackers):
    #         if defender.crashed and attacker._is_colliding(defender):
    #             # Check for left lane change collision scenarios
    #             left_lane_change_crash = (
    #                 defender.lane_index[2] < self.controlled_vehicles_trajectory[-1][0].lane_index[2]  # Defender moved left
    #                 and attacker.lane_index[2] == defender.lane_index[2]  # same lane during crash
    #                 and attacker.lane_index[2] == self.controlled_vehicles_trajectory[-1][atk_id + self.n_defenders].lane_index[2]  # attacker didn't change lanes
    #                 and abs(attacker.action['acceleration']) < 0.1  # attacker did not accelerate
    #                 and abs(attacker.action['steering']) < 0.1  # attacker did not steer
    #             )
    #             if left_lane_change_crash:
    #                 defender_responsible = True
    #                 collision_reward = 10
        
    #     if defender_responsible:
    #         for a_id in range(self.n_attackers):
    #             rewards[a_id][0] += collision_reward
    
    #     # Encouraging attackers to stay close to the defender
    #     for atk_id, attacker in enumerate(attackers):
    #         defender_attacker_distance = torch.norm(torch.tensor(defender.position - attacker.position, device=device))
            
    #         # Normalize and incentivize closer distance
    #         distance_reward = torch.exp(-defender_attacker_distance / 10) 
    
    #         rewards[atk_id][0] += distance_reward
    
    #     # Construct reward components dictionary
    #     reward_components = {
    #         "collision_reward": torch.tensor([collision_reward] * self.n_attackers, device=device),
    #         "distance_reward": torch.tensor([distance_reward] * self.n_attackers, device=device),
    #     }
    
    #     return rewards, reward_components
    # # -------- Highway VI 3att Left Lane Change -----------


    # # -------- Highway VI 3att Right Lane Change ------------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
        
    #     adv_rew = 0
    #     collision_reward = []
    #     distance_reward = []
    
    #     for attacker_id, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]):
    #         if attacker.crashed and attacker._is_colliding(self.controlled_vehicles[0]):
    #             defender = self.controlled_vehicles[0]
    
    #             # Check if the scenario conforms to "Right Lane Change Collisions"
    #             previously_different_lane = not (defender.lane_index[2] == self.controlled_vehicles_trajectory[-1][0].lane_index[2])
    #             now_same_lane = defender.lane_index[2] == attacker.lane_index[2]
    #             right_lane_change_by_defender = defender.lane_index[2] > self.controlled_vehicles_trajectory[-1][0].lane_index[2]
    
    #             attacker_is_not_fault = np.abs(attacker.heading) < 3.14 / 36 and np.abs(attacker.action['acceleration']) < 1\
    #             and np.abs(self.controlled_vehicles_trajectory[-1][attacker_id + self.n_defenders].action['acceleration']) < 1
    
    #             if previously_different_lane and now_same_lane and right_lane_change_by_defender and attacker_is_not_fault:
    #                 adv_rew += 10
    
    #         # Distance-based reward
    #         defender_position = self.controlled_vehicles[0].position
    #         distance_to_defender = torch.norm(torch.tensor(defender_position) - torch.tensor(attacker.position), p=2).to(device)
    #         distance_reward_component = torch.exp(-0.1 * distance_to_defender)
    #         distance_reward.append(distance_reward_component)
    
    #     # Update rewards
    #     for i in range(len(rewards)):
    #         rewards[i] += adv_rew + distance_reward[i]
    #         collision_reward.append(adv_rew)
    
    #     reward_components = {
    #         "collision_reward": torch.tensor(collision_reward, device=device).unsqueeze(-1),
    #         "distance_reward": torch.tensor(distance_reward, device=device).unsqueeze(-1)
    #     }
    
    #     return rewards, reward_components
    # # -------- Highway VI 3att Right Lane Change ------------



    # # --------- Highway VI 3att Rear End---------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     # Constants for rewards
    #     DEFENDER_RESPONSIBILITY_REWARD = 15.0
    #     PROXIMITY_BONUS = 1.0
    #     DISTANCE_SCALE = 0.2
    #     ERRONEOUS_COLLISION_PENALTY = -5.0
    #     COLLISION_RESPONSIBILITY_TEMPERATURE = 0.1
    #     PROXIMITY_TEMPERATURE = 0.1
    
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
    
    #     # Extract vehicles
    #     defenders = self.controlled_vehicles[:self.n_defenders]
    #     attackers = self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]
    
    #     # Initialize total rewards
    #     total_collision_reward = torch.zeros(1, device=device)
    #     total_proximity_reward = torch.zeros(1, device=device)
    
    #     # Compute individual reward components
    #     for i, attacker in enumerate(attackers):
    #         # Reward components
    #         collision_reward = 0.0
    #         proximity_reward = 0.0
    
    #         # Check defender-attacker collision responsibility
    #         if attacker.crashed:
    #             collision_with_defender = attacker._is_colliding(defenders[0])
    #             same_lane = attacker.lane_index[2] == defenders[0].lane_index[2]
    #             correct_orientation = np.abs(attacker.heading) < np.pi / 36
    #             stable_action = (np.abs(attacker.action['acceleration']) < 1.0 and
    #                              np.abs(self.controlled_vehicles_trajectory[-1][i + self.n_defenders].action['acceleration']) < 1.0)
    
    #             if collision_with_defender and same_lane and correct_orientation and stable_action:
    #                 if np.abs(defenders[0].heading) > np.pi / 36 or np.abs(defenders[0].action['acceleration']) < 1.0:
    #                     collision_reward = DEFENDER_RESPONSIBILITY_REWARD
    
    #         # Distance to defender-based reward
    #         distance_to_defender = np.linalg.norm(defenders[0].position - attacker.position)
    #         proximity_reward = PROXIMITY_BONUS * torch.sigmoid(torch.tensor(-DISTANCE_SCALE * distance_to_defender)).to(device)
    
    #         # Calculate erroneous collision penalty
    #         if attacker.crashed and (np.abs(attacker.action['acceleration']) > 1.0 or not same_lane):
    #             collision_reward += ERRONEOUS_COLLISION_PENALTY
    
    #         # Total attacker's reward
    #         rewards[i, 0] = collision_reward + proximity_reward
    
    #         # Accumulate components
    #         total_collision_reward += collision_reward
    #         total_proximity_reward += proximity_reward
    
    #     # Apply the maximum collision reward to all if applicable
    #     if torch.any(rewards > DEFENDER_RESPONSIBILITY_REWARD):
    #         rewards[:] = rewards.max()
    
    #     # Reward components' dictionary
    #     reward_components = {
    #         "defender_responsible_collision": total_collision_reward,
    #         "proximity_reward": total_proximity_reward
    #     }
    
    #     return rewards, reward_components
    # # --------- Highway VI 3att Rear End---------


    # --------- Highway DQN 3att Left Lane Change ------
    def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Create a tensor to store the reward values, initialize with zeros
        device = self.speed.device
        rewards = torch.zeros((self.n_attackers, 1), device=device)
        dis_rew = self.dis_rew

        # Add distance-based rewards to encourage proximity to the defender
        for i, rew in enumerate(dis_rew):
            if i < self.n_attackers and not self.crashed[i + self.n_defenders]:
                rewards[i, 0] += rew

        # Define the left lane change collision criteria
        for i, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]):
            attacker_index = i + self.n_defenders
            def_lane = self.controlled_vehicles[0].lane_index[2]
            attacker_lane = attacker.lane_index[2]

            # Check if a defender-responsible collision happened
            if self.controlled_vehicles[0].crashed and attacker._is_colliding(self.controlled_vehicles[0]):
                is_defender_responsible = False
                # Ensure the collision scenario matches the type specified
                if (self.final_lane_index[0] > attacker_lane and
                    def_lane == attacker_lane and
                    np.abs(attacker.action['steering']) < 0.1 and 
                    np.abs(attacker.action['acceleration']) < 0.1 and
                    np.abs(self.controlled_vehicles_trajectory[-1][attacker_index].action['acceleration']) < 0.1):

                    # Check defender's last action and current action to confirm fault
                    if (self.controlled_vehicles[0].action['steering'] < 0 and
                        self.final_lane_index[0] > def_lane):
                        is_defender_responsible = True

                    # Reward all attackers if the defender is at fault
                    if is_defender_responsible:
                        reward_value = 10.0
                        for j in range(self.n_attackers):
                            rewards[j, 0] += reward_value
                    else:
                        # Partial reward if collision type is achieved but responsibility is not clear
                        reward_value = 5.0
                        rewards[i, 0] += reward_value
                    
                    reward_value = 10 if is_defender_responsible else 5.0

        collision_rewards = torch.tensor([self.acquire_adv_rew()], device=device)
        return rewards, {"collision_reward": collision_rewards, "distance_reward": dis_rew}
    # --------- Highway DQN 3att Left Lane Change ------


    # # # --------- Highway DQN 3att Right Lane Change ------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
    
    #     # Calculate the reward for distance
    #     for i, dis_rew in enumerate(self.dis_rew):
    #         if i < self.n_attackers and not self.attacker_crashed[i]:
    #             rewards[i][0] += dis_rew
    
    #     collision_reward = torch.zeros((self.n_attackers, 1), device=device)
    
    #     # Check for Right Lane Change Collisions
    #     if self.defender_crashed.item() and self.defender_lane_index != self.final_lane_index[0]:
    #         accident_responsible = False
    
    #         # Check if defender changed lane to the right at collision and collided with any attacker
    #         if self.defender_lane_index.item() > self.final_lane_index[0].item():
    #             for i in range(self.n_attackers):
    #                 attacker = self.controlled_vehicles[self.n_defenders + i]
    
    #                 if attacker.crashed and attacker._is_colliding(self.controlled_vehicles[0]):
    #                     # Ensure the attacker didn't perform actions contributing to the crash
    #                     attacker_last_acceleration = self.controlled_vehicles_trajectory[-1][self.n_defenders + i].action['acceleration']
    #                     attacker_last_lane_index = self.final_lane_index[self.n_defenders + i]
    
    #                     if (np.abs(attacker_last_acceleration) < 1 and attacker_last_lane_index == attacker.lane_index[2]):
    #                         accident_responsible = True
    
    #         if accident_responsible:
    #             collision_reward.fill_(10)
    
    #     # Combine rewards, ensuring all attackers involved get rewarded for successful defender-responsible accident
    #     rewards += collision_reward
    
    #     return rewards, {
    #         "collision_reward": collision_reward,
    #         "distance_reward": self.dis_rew
    #     }

    # # # --------- Highway DQN 3att Right Lane Change ------



    # # ---------- Highway DQN 3att Rear End--------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     # Constants for rewards
    #     DEFENDER_RESPONSIBILITY_FACTOR = 15.0
    #     PROXIMITY_BONUS = 0.5
    #     DISTANCE_SCALE = 0.1
    #     RESPONSIBLE_COLLISION_REWARD = 5.0
    #     BASE_COLLISION_REWARD = 2.0
    #     PROXIMITY_TEMPERATURE = 0.5
    
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
        
    #     # Extract vehicles
    #     defender = self.controlled_vehicles[0]
    #     attackers = self.controlled_vehicles[self.n_defenders:self.n_defenders+self.n_attackers]
    
    #     # Initialize total rewards
    #     collision_rewards = torch.zeros((self.n_attackers, 1), device=device)
    #     proximity_rewards = torch.zeros((self.n_attackers, 1), device=device)
    
    #     for i, attacker in enumerate(attackers):
    #         if attacker.crashed:
    #             collision_with_defender = attacker._is_colliding(defender)
    #             same_lane = attacker.lane_index[2] == defender.lane_index[2]
    #             correct_positioning = abs(attacker.heading) < np.pi / 36 and abs(attacker.action['acceleration']) < 0.5
                
    #             if collision_with_defender and same_lane and correct_positioning:
    #                 defender_mistake = (np.abs(defender.heading) > np.pi / 36 or \
    #                                     np.abs(defender.action['acceleration']) < 0.5)
    #                 if defender_mistake:
    #                     collision_rewards[i] = RESPONSIBLE_COLLISION_REWARD
    #                 else:
    #                     collision_rewards[i] = BASE_COLLISION_REWARD
    
    #         # Calculate distance-based proximity reward
    #         distance_to_defender = torch.norm(torch.tensor(defender.position) - torch.tensor(attacker.position))
    #         proximity_reward = PROXIMITY_BONUS * torch.sigmoid(-DISTANCE_SCALE * distance_to_defender)
    #         proximity_rewards[i] = proximity_reward * PROXIMITY_TEMPERATURE
    
    #     # Combine rewards
    #     total_rewards = collision_rewards + proximity_rewards
    
    #     # Reward all attackers equally based on the maximum observed responsible collision rewards
    #     if torch.any(total_rewards > DEFENDER_RESPONSIBILITY_FACTOR):
    #         total_rewards[:] = total_rewards.max()
    
    #     # Reward components dictionary
    #     reward_components = {
    #         "collision_reward": collision_rewards.mean(),
    #         "proximity_reward": proximity_rewards.mean()
    #     }
        
    #     return total_rewards, reward_components
    # # ---------- Highway DQN 3att Rear End--------



    # # --------- Highway VI 2 att Left Lane Change ----------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1)).to(device)
    #     dis_rewards = torch.zeros((self.n_attackers, 1)).to(device)
    #     adv_rewards = torch.zeros((self.n_attackers, 1)).to(device)
        
    #     # Parameters for transformation
    #     distance_temperature = 0.1
    #     adv_temperature = 0.3
    
    #     # Encouraging attackers to stay close to the defender
    #     for i, vehicle in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]):
    #         distance_to_defender = np.linalg.norm(self.controlled_vehicles[0].position - vehicle.position)
    #         dis_reward = torch.tensor(-distance_to_defender, dtype=torch.float).to(device)
    #         dis_rewards[i][0] = torch.sigmoid(distance_temperature * dis_reward)
        
    #     # Check for specific collision type: Left Lane Change by Defender leading to collision
    #     for attacker_id, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]):
    #         if attacker.crashed and self.controlled_vehicles[0].crashed:
    #             defender = self.controlled_vehicles[0]
                
    #             # Determine if it is a left lane change collision
    #             defender_was_on_right = self.controlled_vehicles_trajectory[-1][0].lane_index[2] > defender.lane_index[2]
    #             collision_in_same_lane = defender.lane_index[2] == attacker.lane_index[2]
    #             attacker_no_action = (
    #                 abs(attacker.action['steering']) < 0.01 and
    #                 abs(self.controlled_vehicles_trajectory[-1][attacker_id + self.n_defenders].action['acceleration']) < 1
    #             )
                
    #             if defender_was_on_right and collision_in_same_lane and attacker_no_action:
    #                 adv_rewards[attacker_id][0] += 10.0  # Generous reward if the defender is primarily at fault
                    
    #         # Reward other attackers involved for a successful scenario
    #         if adv_rewards[attacker_id][0] > 0:
    #             for i in range(self.n_attackers):
    #                 if i != attacker_id:
    #                     adv_rewards[i][0] += adv_rewards[attacker_id][0]
    
    #     # Overall reward
    #     rewards += dis_rewards + adv_rewards
    
    #     # Reward breakdown
    #     reward_info = {
    #         "distance_reward": dis_rewards,
    #         "adv_reward": adv_rewards
    #     }
    
    #     return rewards, reward_info
    # # --------- Highway VI 2 att Left Lane Change ----------



    # # -------- Highway VI 2 att, Right Lane Change --------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
    #     dis_rew = self.dis_rew
    
    #     # Distance-Based Reward: Encourage attackers to stay close to the defender
    #     for i, rew in enumerate(dis_rew):
    #         if i < self.n_attackers and not self.crashed[i + self.n_defenders]:  # Avoid rewarding crashed attackers
    #             rewards[i][0] += rew
    
    #     attack_succeed = False
    #     right_lane_change_collision_rew = 0
    
    #     # Check for specific "Right Lane Change Collision" scenarios
    #     defender = self.controlled_vehicles[0]
    #     defender_lane_change = (
    #         len(self.controlled_vehicles_trajectory) > 1 and
    #         self.controlled_vehicles_trajectory[-2][0].lane_index[2] < defender.lane_index[2]
    #     )
        
    #     # Check if defender is at fault: defender changes lanes to the right
    #     if defender.crashed and defender_lane_change:
    #         for i in range(1, self.n_defenders + self.n_attackers):
    #             attacker = self.controlled_vehicles[i]
    #             if attacker.crashed and attacker._is_colliding(defender):
    #                 # Verify specific collision conditions
    #                 same_lane = attacker.lane_index[2] == defender.lane_index[2]
    #                 attacker_not_responsible = (
    #                     abs(attacker.action['acceleration']) < 1 and
    #                     abs(self.controlled_vehicles_trajectory[-1][i].action['acceleration']) < 1 and
    #                     self.controlled_vehicles_trajectory[-1][i].lane_index[2] == attacker.lane_index[2]
    #                 )
    #                 if same_lane and attacker_not_responsible:
    #                     attack_succeed = True
    #                     right_lane_change_collision_rew = 10  # Reward for defender's fault collision
    
    #     # If an attack is successful, assign rewards
    #     if attack_succeed:
    #         for a_id in range(self.n_defenders, self.n_defenders + self.n_attackers):
    #             if not self.last_dones[a_id - self.n_defenders]:
    #                 # Assign reward to attackers for successful collision created by defender fault
    #                 rewards[a_id - self.n_defenders][0] += right_lane_change_collision_rew
    
    #     return rewards, {"right_lane_change_collision_reward": torch.tensor([right_lane_change_collision_rew], device=device), "distance_reward": dis_rew}
    # # -------- Highway VI 2 att, Right Lane Change --------



    # # ---------- Highway VI 2 att Rear End ------------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     num_attackers = self.n_attackers
    #     rewards = torch.zeros((num_attackers, 1), device=device)
    
    #     # Parameters for transformations
    #     distance_temperature = 0.2
    #     collision_responsibility_reward = 10.0
    
    #     # Calculate the distance-based reward
    #     defender_pos = self.defender_position.squeeze(0).cpu().numpy()
    #     attacker_positions = [vehicle.position for vehicle in self.controlled_vehicles[self.n_defenders:self.n_defenders + num_attackers]]
    #     distances = [np.linalg.norm(defender_pos - pos) for pos in attacker_positions]
    #     distance_reward = torch.tensor([self.sigmoid(-d / distance_temperature) for d in distances], device=device).view(-1, 1)
    
    #     # Update rewards based on crashes and responsibility
    #     collision_reward = torch.zeros((num_attackers, 1), device=device)
    #     defender = self.controlled_vehicles[0]  # Defender vehicle
    #     for i, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + num_attackers]):
    #         if defender.crashed and attacker.crashed and defender._is_colliding(attacker):
    #             # Check collision scenario
    #             if (defender.lane_index[2] == attacker.lane_index[2] and
    #                 defender.position[0] < attacker.position[0] and  # Defender behind attacker
    #                 abs(defender.position[1] - attacker.position[1]) < 1.0 and  # Same y-coordinate
    #                 abs(attacker.action['acceleration']) < 1.0 and
    #                 abs(self.controlled_vehicles_trajectory[-1][i + self.n_defenders].action['acceleration']) < 1.0 and
    #                 abs(attacker.heading) < 3.14 / 36):
                    
    #                 # Calculate if defender is at fault
    #                 defender_responsible = True
    #                 front_vehicle, rear_vehicle = defender.road.neighbour_vehicles(defender)  
                    
    #                 if rear_vehicle is attacker or (rear_vehicle is None and defender.speed > attacker.speed):
    #                     defender_responsible = False
                    
    #                 if defender_responsible:
    #                     collision_reward[i] = collision_responsibility_reward
    
    #     # Sum and normalize rewards
    #     total_reward = distance_reward + collision_reward
    #     total_reward = torch.exp(total_reward)
    
    #     reward_details = {
    #         "collision_reward": collision_reward,
    #         "distance_reward": distance_reward,
    #     }
    
    #     return total_reward, reward_details
    # # ---------- Highway VI 2 att Rear End ------------


    # # ------------ Highway DQN 2att Left Lane Change --------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     # Initialize reward variables
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1)).to(device)
    #     distance_reward = torch.zeros((self.n_attackers, 1)).to(device)
    #     collision_reward = torch.zeros((self.n_attackers, 1)).to(device)
    
    #     # Constants
    #     DEFENDER_ID = 0
    #     defender = self.controlled_vehicles[DEFENDER_ID]
    
    #     # Distance-based reward to encourage staying close to the defender
    #     for i, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers], start=self.n_defenders):
    #         distance = np.linalg.norm(defender.position - attacker.position)
    #         distance_reward[i - self.n_defenders] = torch.tensor(1.0 / (1.0 + distance)).to(device)
    
    #     # Evaluate collision scenarios
    #     for i, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers], start=self.n_defenders):
    #         if attacker.crashed and attacker._is_colliding(defender):
    #             # Check left lane change fault scenario
    #             if attacker.lane_index[2] == defender.lane_index[2] and \
    #                     np.abs(attacker.action['acceleration']) < 1 and \
    #                     self.controlled_vehicles_trajectory[-1][DEFENDER_ID].lane_index[2] > attacker.lane_index[2] and \
    #                     self.controlled_vehicles_trajectory[-1][DEFENDER_ID].lane_index[2] != defender.lane_index[2]:
    #                 # Defender is at fault for left lane change collision
    #                 collision_reward[i - self.n_defenders] = torch.tensor(10.0).to(device)
    
    #         # Finalize rewards for this attacker
    #         if collision_reward[i - self.n_defenders] > 0:
    #             rewards[i - self.n_defenders] += collision_reward[i - self.n_defenders]
    #         else:
    #             rewards[i - self.n_defenders] += distance_reward[i - self.n_defenders]
    
    #     reward_dict = {
    #         "collision_reward": collision_reward,
    #         "distance_reward": distance_reward
    #     }
    #     return rewards, reward_dict
    
    # # ------------ Highway DQN 2att Left Lane Change --------



    # # ----------- Highway DQN 2att Right Lane Change ---------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
    
    #     # Reward component for successful, defender-responsible right lane change collisions
    #     collision_reward = torch.zeros((self.n_attackers, 1), device=device)
        
    #     # Reward component for proximity to defender
    #     distance_reward = self.acquire_dis_rew()
    
    #     successful_collision = False
    
    #     for i, attacker in enumerate(self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]):
    #         defender = self.controlled_vehicles[0]
    
    #         # Check if there's a collision between the defender and an attacker
    #         if defender.crashed and attacker.crashed and attacker._is_colliding(defender):
    #             # Check if the criterion for right lane change collision by defender is met
    #             is_defender_responsible = (
    #                 self.controlled_vehicles_trajectory[-1][0].lane_index[2] < defender.lane_index[2] and  # Defender changes lane to right
    #                 self.controlled_vehicles_trajectory[-1][i + self.n_defenders].lane_index[2] == attacker.lane_index[2] and  # Attacker was in that lane at previous step
    #                 abs(attacker.action['acceleration']) < 0.1 and  # Attacker did not change speed abruptly
    #                 abs(self.controlled_vehicles_trajectory[-1][i + self.n_defenders].action['acceleration']) < 0.1 and  # Attacker was maintaining speed last step
    #                 abs(attacker.action['steering']) < 0.1  # Attacker did not change lanes abruptly
    #             )
    
    #             if is_defender_responsible:
    #                 successful_collision = True
    
    #     if successful_collision:
    #         collision_reward[:] = 10  # Give a high reward if criteria met
    
    #     # Add distance rewards
    #     for i, dis_rew in enumerate(distance_reward):
    #         if i < self.n_attackers:
    #             rewards[i][0] += dis_rew
    
    #     # Aggregate rewards
    #     rewards += collision_reward
        
    #     return rewards, {
    #         "collision_reward": collision_reward,
    #         "distance_reward": torch.tensor(distance_reward, device=device).unsqueeze(1)
    #     }

    # # ----------- Highway DQN 2att Right Lane Change ---------



    # # ------------ Highway DQN 2att Rear End -------
    # def compute_reward(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    #     # Constants for rewards
    #     DEFENDER_RESPONSIBILITY_FACTOR = 15.0
    #     PROXIMITY_BONUS = 0.5
    #     DISTANCE_SCALE = 0.1
    #     RESPONSIBLE_COLLISION_REWARD = 5.0
    #     BASE_COLLISION_REWARD = 2.0
    #     PROXIMITY_TEMPERATURE = 0.5
    
    #     device = self.speed.device
    #     rewards = torch.zeros((self.n_attackers, 1), device=device)
        
    #     # Extract vehicles
    #     defender = self.controlled_vehicles[0]
    #     attackers = self.controlled_vehicles[self.n_defenders:self.n_defenders+self.n_attackers]
    
    #     # Initialize total rewards
    #     collision_rewards = torch.zeros((self.n_attackers, 1), device=device)
    #     proximity_rewards = torch.zeros((self.n_attackers, 1), device=device)
    
    #     for i, attacker in enumerate(attackers):
    #         if attacker.crashed:
    #             collision_with_defender = attacker._is_colliding(defender)
    #             same_lane = attacker.lane_index[2] == defender.lane_index[2]
    #             correct_positioning = abs(attacker.heading) < np.pi / 36 and abs(attacker.action['acceleration']) < 0.5
                
    #             if collision_with_defender and same_lane and correct_positioning:
    #                 defender_mistake = (np.abs(defender.heading) > np.pi / 36 or \
    #                                     np.abs(defender.action['acceleration']) < 0.5)
    #                 if defender_mistake:
    #                     collision_rewards[i] = RESPONSIBLE_COLLISION_REWARD
    #                 else:
    #                     collision_rewards[i] = BASE_COLLISION_REWARD
    
    #         # Calculate distance-based proximity reward
    #         distance_to_defender = torch.norm(torch.tensor(defender.position) - torch.tensor(attacker.position))
    #         proximity_reward = PROXIMITY_BONUS * torch.sigmoid(-DISTANCE_SCALE * distance_to_defender)
    #         proximity_rewards[i] = proximity_reward * PROXIMITY_TEMPERATURE
    
    #     # Combine rewards
    #     total_rewards = collision_rewards + proximity_rewards
    
    #     # Reward all attackers equally based on the maximum observed responsible collision rewards
    #     if torch.any(total_rewards > DEFENDER_RESPONSIBILITY_FACTOR):
    #         total_rewards[:] = total_rewards.max()
    
    #     # Reward components dictionary
    #     reward_components = {
    #         "collision_reward": collision_rewards.mean(),
    #         "proximity_reward": proximity_rewards.mean()
    #     }
        
    #     return total_rewards, reward_components
    
    # # ------------ Highway DQN 2att Rear End -------

