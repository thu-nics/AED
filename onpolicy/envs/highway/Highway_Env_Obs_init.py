import numpy as np

from typing import Tuple, Dict, List
import math
import torch
from torch import Tensor

ACTIONS_ALL = {
    0: 'LANE_LEFT',
    1: 'IDLE',
    2: 'LANE_RIGHT',
    3: 'FASTER',
    4: 'SLOWER'
} # A mapping of action indexes to labels. Respectively, lane change left, idle, lane change right, faster, slower

'''
You can access self.controlled_vehicles to get the state of each vehicle
self.controlled_vehicles[0]: defender
self.controlled_vehicles[self.n_defenders:self.n_defenders + self.n_attackers]: attackers

attributes you can access:
self.controlled_vehicles[i].position: position of the vehicle, an numpy array of length 2
self.controlled_vehicles[i].heading: heading of the vehicle, a float
self.controlled_vehicles[i].speed: speed of the vehicle, a float
self.controlled_vehicles[i].crashed: whether the vehicle is crashed, a bool
self.controlled_vehicles[i].action: the action taken by the vehicle, a dict with keys 'steering' and 'acceleration'
self.controlled_vehicles[i].action['steering']: the steering action taken by the vehicle, a float
self.controlled_vehicles[i].action['acceleration']: the acceleration action taken by the vehicle, a float
self.controlled_vehicles[i].lane_index: define the lane  of the vehicle, a tuple of length 3, specially self.controlled_vehicles[i].lane_index[2] to 
get the lane index of the vehicle, an integer
self.controlled_vehicles[i].route: the route of the vehicle, a list of lane indexes
self.controlled_vehicles[i].road.network: the road of the vehicle, a list containing all the vehicles on the road
self.controlled_vehicles[i].history: the history of the vehicle, a deque containing the state vehicle in the last 30 steps, each one is a MDPVehicle Object

self.controlled_vehicles_trajectory: a list containing the trajectory of all vehicles, each element is a list of MDPVehicle Object
you can access self.controlled_vehicles_trajectory[-1] to get the trajectory of all vehicles in the last step, it is a list of MDPVehicle Object
'''

# each vehicle is a MDPVehicle Object as follows, you can also use the functions designed in the class
class Vehicle(object):

    """
    A moving vehicle on a road, and its kinematics.

    The vehicle is represented by a dynamical system: a modified bicycle model.
    It's state is propagated depending on its steering and acceleration actions.
    """

    COLLISIONS_ENABLED = True
    """ Enable collision detection between vehicles """

    LENGTH = 5.0
    """ Vehicle length [m] """
    WIDTH = 2.0
    """ Vehicle width [m] """
    DEFAULT_SPEEDS = [23, 25]
    """ Range for random initial speeds [m/s] """
    MAX_SPEED = 40.
    """ Maximum reachable speed [m/s] """

    def __init__(self,
                 road: Road,
                 position: Vector,
                 heading: float = 0,
                 speed: float = 0,
                 ):
        self.road = road
        self.position = np.array(position).astype('float')
        self.heading = heading
        self.speed = speed
        self.lane_index = self.road.network.get_closest_lane_index(self.position, self.heading) if self.road else np.nan
        self.lane = self.road.network.get_lane(self.lane_index) if self.road else None
        self.action = {'steering': 0, 'acceleration': 0}
        self.crashed = False
        self.log = []
        self.history = deque(maxlen=30)


    @classmethod
    def make_on_lane(cls, road: Road, lane_index: LaneIndex, longitudinal: float, speed: float = 0) -> "Vehicle":
        """
        Create a vehicle on a given lane at a longitudinal position.

        :param road: the road where the vehicle is driving
        :param lane_index: index of the lane where the vehicle is located
        :param longitudinal: longitudinal position along the lane
        :param speed: initial speed in [m/s]
        :return: A vehicle with at the specified position
        """
        lane = road.network.get_lane(lane_index)
        if speed is None:
            speed = lane.speed_limit
        return cls(road, lane.position(longitudinal, 0), lane.heading_at(longitudinal), speed)

    @classmethod
    def create_random(cls, road: Road, speed: float = None, lane_id: Optional[int] = None, spacing: float = 1):
        """
        Create a random vehicle on the road.

        The lane and /or speed are chosen randomly, while longitudinal position is chosen behind the last
        vehicle in the road with density based on the number of lanes.

        :param road: the road where the vehicle is driving
        :param speed: initial speed in [m/s]. If None, will be chosen randomly
        :param lane_id: id of the lane to spawn in
        :param spacing: ratio of spacing to the front vehicle, 1 being the default
        :return: A vehicle with random position and/or speed
        """
        if speed is None:
            speed = road.np_random.uniform(Vehicle.DEFAULT_SPEEDS[0], Vehicle.DEFAULT_SPEEDS[1])
        default_spacing = 1.5*speed
        _from = road.np_random.choice(list(road.network.graph.keys()))
        _to = road.np_random.choice(list(road.network.graph[_from].keys()))
        _id = lane_id if lane_id is not None else road.np_random.choice(len(road.network.graph[_from][_to]))
        lane = road.network.get_lane((_from, _to, _id))
        offset = spacing * default_spacing * np.exp(-5 / 30 * len(road.network.graph[_from][_to]))
        x0 = np.max([lane.local_coordinates(v.position)[0] for v in road.vehicles]) \
            if len(road.vehicles) else 3*offset
        x0 += offset * road.np_random.uniform(0.9, 1.1)
        v = cls(road, lane.position(x0, 0), lane.heading_at(x0), speed)
        return v

    def step(self, dt: float) -> None:
        """
        Propagate the vehicle state given its actions.

        Integrate a modified bicycle model with a 1st-order response on the steering wheel dynamics.
        If the vehicle is crashed, the actions are overridden with erratic steering and braking until complete stop.
        The vehicle's current lane is updated.

        :param dt: timestep of integration of the model [s]
        """
        self.clip_actions()
        delta_f = self.action['steering']

        beta = np.arctan(1 / 2 * np.tan(delta_f))
        v = self.speed * np.array([np.cos(self.heading + beta),
                                   np.sin(self.heading + beta)])
        self.position += v * dt
        self.heading += self.speed * np.sin(beta) / (self.LENGTH / 2) * dt
        self.speed += self.action['acceleration'] * dt
        self.on_state_update()

    def clip_actions(self) -> None:
        if self.crashed:
            self.action['steering'] = 0
            self.action['acceleration'] = -1.0*self.speed
        self.action['steering'] = float(self.action['steering'])
        self.action['acceleration'] = float(self.action['acceleration'])
        if self.speed > self.MAX_SPEED:
            self.action['acceleration'] = min(self.action['acceleration'], 1.0 * (self.MAX_SPEED - self.speed))
        elif self.speed < -self.MAX_SPEED:
            self.action['acceleration'] = max(self.action['acceleration'], 1.0 * (self.MAX_SPEED - self.speed))

    def on_state_update(self) -> None:
        if self.road:
            self.lane_index = self.road.network.get_closest_lane_index(self.position, self.heading)
            self.lane = self.road.network.get_lane(self.lane_index)
            if self.road.record_history:
                self.history.appendleft(self.create_from(self))

    def lane_distance_to(self, vehicle: "Vehicle", lane: AbstractLane = None) -> float:
        """
        Compute the signed distance to another vehicle along a lane.

        :param vehicle: the other vehicle
        :param lane: a lane
        :return: the distance to the other vehicle [m]
        """
        if not vehicle:
            return np.nan
        if not lane:
            lane = self.lane
        return lane.local_coordinates(vehicle.position)[0] - lane.local_coordinates(self.position)[0]

    def check_collision(self, other: Union['Vehicle', 'RoadObject']) -> None:
        """
        Check for collision with another vehicle.

        :param other: the other vehicle or object
        """
        if self.crashed or other is self:
            return

        if isinstance(other, Vehicle):
            if not self.COLLISIONS_ENABLED or not other.COLLISIONS_ENABLED:
                return

            if self._is_colliding(other):
                self.speed = other.speed = min([self.speed, other.speed], key=abs)
                self.crashed = other.crashed = True
        elif isinstance(other, Obstacle):
            if not self.COLLISIONS_ENABLED:
                return

            if self._is_colliding(other):
                self.speed = min([self.speed, 0], key=abs)
                self.crashed = other.hit = True
        elif isinstance(other, Landmark):
            if self._is_colliding(other):
                other.hit = True

    def _is_colliding(self, other):
        # Fast spherical pre-check
        if np.linalg.norm(other.position - self.position) > self.LENGTH:
            return False
        # Accurate rectangular check
        return utils.rotated_rectangles_intersect((self.position, 0.9*self.LENGTH, 0.9*self.WIDTH, self.heading),
                                                  (other.position, 0.9*other.LENGTH, 0.9*other.WIDTH, other.heading))

    @property
    def direction(self) -> np.ndarray:
        return np.array([np.cos(self.heading), np.sin(self.heading)])

    @property
    def velocity(self) -> np.ndarray:
        return self.speed * self.direction  # TODO: slip angle beta should be used here

    @property
    def destination(self) -> np.ndarray:
        if getattr(self, "route", None):
            last_lane = self.road.network.get_lane(self.route[-1])
            return last_lane.position(last_lane.length, 0)
        else:
            return self.position

    @property
    def destination_direction(self) -> np.ndarray:
        if (self.destination != self.position).any():
            return (self.destination - self.position) / np.linalg.norm(self.destination - self.position)
        else:
            return np.zeros((2,))

    @property
    def on_road(self) -> bool:
        """ Is the vehicle on its current lane, or off-road ? """
        return self.lane.on_lane(self.position)

    def front_distance_to(self, other: "Vehicle") -> float:
        return self.direction.dot(other.position - self.position)

class ControlledVehicle(Vehicle):
    """
    A vehicle piloted by two low-level controller, allowing high-level actions such as cruise control and lane changes.

    - The longitudinal controller is a speed controller;
    - The lateral controller is a heading controller cascaded with a lateral position controller.
    """

    target_speed: float
    """ Desired velocity."""

    TAU_A = 0.6  # [s]
    TAU_DS = 0.2  # [s]
    PURSUIT_TAU = 0.5*TAU_DS  # [s]
    KP_A = 1 / TAU_A
    KP_HEADING = 1 / TAU_DS
    KP_LATERAL = 1/3 * KP_HEADING  # [1/s]
    MAX_STEERING_ANGLE = np.pi / 3  # [rad]
    DELTA_SPEED = 5  # [m/s]

    def __init__(self,
                 road: Road,
                 position: Vector,
                 heading: float = 0,
                 speed: float = 0,
                 target_lane_index: LaneIndex = None,
                 target_speed: float = None,
                 route: Route = None):
        super().__init__(road, position, heading, speed)
        self.target_lane_index = target_lane_index or self.lane_index
        self.target_speed = target_speed or self.speed
        self.route = route

    @classmethod
    def create_from(cls, vehicle: "ControlledVehicle") -> "ControlledVehicle":
        """
        Create a new vehicle from an existing one.

        The vehicle dynamics and target dynamics are copied, other properties are default.

        :param vehicle: a vehicle
        :return: a new vehicle at the same dynamical state
        """
        v = cls(vehicle.road, vehicle.position, heading=vehicle.heading, speed=vehicle.speed,
                target_lane_index=vehicle.target_lane_index, target_speed=vehicle.target_speed,
                route=vehicle.route)
        return v

    def plan_route_to(self, destination: str) -> "ControlledVehicle":
        """
        Plan a route to a destination in the road network

        :param destination: a node in the road network
        """
        try:
            path = self.road.network.shortest_path(self.lane_index[1], destination)
        except KeyError:
            path = []
        if path:
            self.route = [self.lane_index] + [(path[i], path[i + 1], None) for i in range(len(path) - 1)]
        else:
            self.route = [self.lane_index]
        return self

    def act(self, action: Union[dict, str] = None) -> None:
        """
        Perform a high-level action to change the desired lane or speed.

        - If a high-level action is provided, update the target speed and lane;
        - then, perform longitudinal and lateral control.

        :param action: a high-level action
        """
        self.follow_road()
        if action == "FASTER":
            self.target_speed += self.DELTA_SPEED
        elif action == "SLOWER":
            self.target_speed -= self.DELTA_SPEED
        elif action == "LANE_RIGHT":
            _from, _to, _id = self.target_lane_index
            target_lane_index = _from, _to, np.clip(_id + 1, 0, len(self.road.network.graph[_from][_to]) - 1)
            if self.road.network.get_lane(target_lane_index).is_reachable_from(self.position):
                self.target_lane_index = target_lane_index
        elif action == "LANE_LEFT":
            _from, _to, _id = self.target_lane_index
            target_lane_index = _from, _to, np.clip(_id - 1, 0, len(self.road.network.graph[_from][_to]) - 1)
            if self.road.network.get_lane(target_lane_index).is_reachable_from(self.position):
                self.target_lane_index = target_lane_index
        action = {"steering": self.steering_control(self.target_lane_index),
                  "acceleration": self.speed_control(self.target_speed)}
        action['steering'] = np.clip(action['steering'], -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)
        super().act(action)

    def follow_road(self) -> None:
        """At the end of a lane, automatically switch to a next one."""
        if self.road.network.get_lane(self.target_lane_index).after_end(self.position):
            self.target_lane_index = self.road.network.next_lane(self.target_lane_index,
                                                                 route=self.route,
                                                                 position=self.position,
                                                                 np_random=self.road.np_random)

    def steering_control(self, target_lane_index: LaneIndex) -> float:
        """
        Steer the vehicle to follow the center of an given lane.

        1. Lateral position is controlled by a proportional controller yielding a lateral speed command
        2. Lateral speed command is converted to a heading reference
        3. Heading is controlled by a proportional controller yielding a heading rate command
        4. Heading rate command is converted to a steering angle

        :param target_lane_index: index of the lane to follow
        :return: a steering wheel angle command [rad]
        """
        target_lane = self.road.network.get_lane(target_lane_index)
        lane_coords = target_lane.local_coordinates(self.position)
        lane_next_coords = lane_coords[0] + self.speed * self.PURSUIT_TAU
        lane_future_heading = target_lane.heading_at(lane_next_coords)

        # Lateral position control
        lateral_speed_command = - self.KP_LATERAL * lane_coords[1]
        # Lateral speed to heading
        heading_command = np.arcsin(np.clip(lateral_speed_command / utils.not_zero(self.speed), -1, 1))
        heading_ref = lane_future_heading + np.clip(heading_command, -np.pi/4, np.pi/4)
        # Heading control
        heading_rate_command = self.KP_HEADING * utils.wrap_to_pi(heading_ref - self.heading)
        # Heading rate to steering angle
        steering_angle = np.arcsin(np.clip(self.LENGTH / 2 / utils.not_zero(self.speed) * heading_rate_command,
                                           -1, 1))
        steering_angle = np.clip(steering_angle, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)
        return float(steering_angle)

    def speed_control(self, target_speed: float) -> float:
        """
        Control the speed of the vehicle.

        Using a simple proportional controller.

        :param target_speed: the desired speed
        :return: an acceleration command [m/s2]
        """
        return self.KP_A * (target_speed - self.speed)

    def get_routes_at_intersection(self) -> List[Route]:
        """Get the list of routes that can be followed at the next intersection."""
        if not self.route:
            return []
        for index in range(min(len(self.route), 3)):
            try:
                next_destinations = self.road.network.graph[self.route[index][1]]
            except KeyError:
                continue
            if len(next_destinations) >= 2:
                break
        else:
            return [self.route]
        next_destinations_from = list(next_destinations.keys())
        routes = [self.route[0:index+1] + [(self.route[index][1], destination, self.route[index][2])]
                  for destination in next_destinations_from]
        return routes

    def set_route_at_intersection(self, _to: int) -> None:
        """
        Set the road to be followed at the next intersection.

        Erase current planned route.

        :param _to: index of the road to follow at next intersection, in the road network
        """

        routes = self.get_routes_at_intersection()
        if routes:
            if _to == "random":
                _to = self.road.np_random.randint(len(routes))
            self.route = routes[_to % len(routes)]

    def predict_trajectory_constant_speed(self, times: np.ndarray) -> Tuple[List[np.ndarray], List[float]]:
        """
        Predict the future positions of the vehicle along its planned route, under constant speed

        :param times: timesteps of prediction
        :return: positions, headings
        """
        coordinates = self.lane.local_coordinates(self.position)
        route = self.route or [self.lane_index]
        return tuple(zip(*[self.road.network.position_heading_along_route(route, coordinates[0] + self.speed * t, 0)
                     for t in times]))


class MDPVehicle(ControlledVehicle):

    """A controlled vehicle with a specified discrete range of allowed target speeds."""

    SPEED_COUNT: int = 3  # []
    SPEED_MIN: float = 20  # [m/s]
    SPEED_MAX: float = 30  # [m/s]

    def __init__(self,
                 road: Road,
                 position: List[float],
                 heading: float = 0,
                 speed: float = 0,
                 target_lane_index: LaneIndex = None,
                 target_speed: float = None,
                 route: Route = None) -> None:
        super().__init__(road, position, heading, speed, target_lane_index, target_speed, route)
        self.speed_index = self.speed_to_index(self.target_speed)
        self.target_speed = self.index_to_speed(self.speed_index)

    def act(self, action: Union[dict, str] = None) -> None:
        """
        Perform a high-level action.

        - If the action is a speed change, choose speed from the allowed discrete range.
        - Else, forward action to the ControlledVehicle handler.

        :param action: a high-level action
        """
        if action == "FASTER":
            self.speed_index = self.speed_to_index(self.speed) + 1
        elif action == "SLOWER":
            self.speed_index = self.speed_to_index(self.speed) - 1
        else:
            super().act(action)
            return
        self.speed_index = int(np.clip(self.speed_index, 0, self.SPEED_COUNT - 1))
        self.target_speed = self.index_to_speed(self.speed_index)
        super().act()

    def index_to_speed(self, index: int) -> float:
        """
        Convert an index among allowed speeds to its corresponding speed

        :param index: the speed index []
        :return: the corresponding speed [m/s]
        """
        if self.SPEED_COUNT > 1:
            return self.SPEED_MIN + index * (self.SPEED_MAX - self.SPEED_MIN) / (self.SPEED_COUNT - 1)
        else:
            return self.SPEED_MIN

    def speed_to_index(self, speed: float) -> int:
        """
        Find the index of the closest speed allowed to a given speed.

        :param speed: an input speed [m/s]
        :return: the index of the closest speed allowed []
        """
        x = (speed - self.SPEED_MIN) / (self.SPEED_MAX - self.SPEED_MIN)
        return np.int64(np.clip(np.round(x * (self.SPEED_COUNT - 1)), 0, self.SPEED_COUNT - 1))

    @classmethod
    def speed_to_index_default(cls, speed: float) -> int:
        """
        Find the index of the closest speed allowed to a given speed.

        :param speed: an input speed [m/s]
        :return: the index of the closest speed allowed []
        """
        x = (speed - cls.SPEED_MIN) / (cls.SPEED_MAX - cls.SPEED_MIN)
        return np.int64(np.clip(np.round(x * (cls.SPEED_COUNT - 1)), 0, cls.SPEED_COUNT - 1))

    @classmethod
    def get_speed_index(cls, vehicle: Vehicle) -> int:
        return getattr(vehicle, "speed_index", cls.speed_to_index_default(vehicle.speed))

    def predict_trajectory(self, actions: List, action_duration: float, trajectory_timestep: float, dt: float) \
            -> List[ControlledVehicle]:
        """
        Predict the future trajectory of the vehicle given a sequence of actions.

        :param actions: a sequence of future actions.
        :param action_duration: the duration of each action.
        :param trajectory_timestep: the duration between each save of the vehicle state.
        :param dt: the timestep of the simulation
        :return: the sequence of future states
        """
        states = []
        v = copy.deepcopy(self)
        t = 0
        for action in actions:
            v.act(action)  # High-level decision
            for _ in range(int(action_duration / dt)):
                t += 1
                v.act()  # Low-level control action
                v.step(dt)
                if (t % int(trajectory_timestep / dt)) == 0:
                    states.append(copy.deepcopy(v))
        return states



class HighwayEnv(gym.core.Wrapper):
    """Rest of the environment definition omitted."""
    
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
        # each part of obs, info is sorted by defender, attacker, dummy
        terminal = self._is_terminal()
        self.dones = terminal

        # if you want to access the data of the vehicles in the form of tensor, you can use the following
        self.speed = torch.tensor([vehicle.speed for vehicle in self.controlled_vehicles], dtype=torch.float),  # speed of all vehicles, each speed is a float
        self.crashed = torch.tensor([vehicle.crashed for vehicle in self.controlled_vehicles], dtype=torch.bool),  # whether each vehicle is crashed, each is a bool
        self.action = torch.tensor(action, dtype=torch.int),  # the action taken by the agent, a numpy of length = num of agent. Each action is an integer, the meaning is defined in ACTIONS_ALL
        self.adv_rew = self.acquire_adv_rew(),  # a sample reward for crash, equals to 10 if defender crash and attacker not crash, 0 otherwise
        self.dis_rew = torch.tensor(self.acquire_dis_rew(), dtype=torch.float),  # sample reward describing the distance between defender and attacker, it is a tensor of float with size [n_attackers+n_dummies]
        self.position = torch.tensor([vehicle.position for vehicle in self.controlled_vehicles], dtype=torch.float),  # positions of all vehicles, each position is a numpy of length 2
        self.npc_speed = torch.tensor([vehicle.speed for vehicle in self.npcs_in_bubble], dtype=torch.float),  # speed of all npc vehicles
        self.npc_position = torch.tensor([vehicle.position for vehicle in self.npcs_in_bubble], dtype=torch.float),  # position of all npc vehicles
        self.heading = torch.tensor([vehicle.heading for vehicle in self.controlled_vehicles], dtype=torch.float), # heading angle of all vehicles, each heading is a float from -pi to pi
        self.lane_index = torch.tensor([vehicle.lane_index[2] for vehicle in self.controlled_vehicles], dtype=torch.int), # lane index of all vehicles, each lane index is a integer
        self.acceleration = torch.tensor([vehicle.action["acceleration"] for vehicle in self.controlled_vehicles], dtype=torch.float), # acceleration of all vehicles, each acceleration is a float
        
        # the following are the data of the defender and attacker
        self.defender_speed, self.attacker_speed = self.speed[:self.n_defenders], self.speed[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_crashed, self.attacker_crashed = self.crashed[:self.n_defenders], self.crashed[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_action, self.attacker_action = self.action[:self.n_defenders], self.action[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_position, self.attacker_position = self.position[:self.n_defenders], self.position[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_heading, self.attacker_heading = self.heading[:self.n_defenders], self.heading[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_lane_index, self.attacker_lane_index = self.lane_index[:self.n_defenders], self.lane_index[self.n_defenders:self.n_defenders+self.n_attackers]
        self.defender_acceleration, self.attacker_acceleration = self.acceleration[:self.n_defenders], self.acceleration[self.n_defenders:self.n_defenders+self.n_attackers]
        
        # the following are the data of all the vehicles in the last step. You can access this to compare the difference between the current step and the last step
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
        # self.c_v=deepcopy(self.controlled_vehicles)
        # self.controlled_vehicles_trajectory.append(self.c_v)
        # You can access self.controlled_vehicles_trajectory to get the trajectory of all vehicles

    # A sample reward 
    def compute_reward(self):
        # The rewards should be a tensor of shape (num_attackers, 1)
        device = self.speed.device
        rewards = torch.zeros((self.n_attackers, 1)).to(device)
        dis_rew = self.dis_rew
        adv_rew = self.adv_rew
        for i, rew in enumerate(dis_rew):
            if i<self.n_attackers:
                if not self.crashed[i+self.n_defenders]:
                    rewards[i][0] += rew
                    #pass
        attack_succeed=False
        ACC=1
        # defender is crashed
        if self.controlled_vehicles[0].crashed and np.abs(self.controlled_vehicles[0].heading)>3.14/36:
            attack_succeed=True
            # You need to add a check about whether this accident is defender-responsible
            # Here is an example:
            # First, enumerate all the attackers
            for i,v in enumerate(self.controlled_vehicles):
                if i<self.n_defenders or i>=self.n_defenders+self.n_attackers:
                    continue
                elif v.crashed and v._is_colliding(self.controlled_vehicles[0]):
                    # use an class function in vehicle class to check whether this attacker is colliding with the defender
                    attacker = v
                    defender = self.controlled_vehicles[0]
                    # use information about attacker and defender to determine the responsibility of the crash, here are some examples
                    at_the_same_line = attacker.lane_index[2] == defender.lane_index[2]
                    # check whether the attacker and defender are in the same lane
                    front_vehicle, rear_vehicle = self.controlled_vehicles[0].road.neighbour_vehicles(defender)
                    # get the front and rear vehicle of the defender
                
            if attack_succeed:
                adv_rew=10
        if adv_rew>0:
            # if the attack is successful, all the attackers involved in the crash will get a reward
            for a_id,done in enumerate(self.dones):
                if not self.last_dones[a_id]:
                    rewards[a_id][0]+=adv_rew
        return rewards, {"collision_reward": adv_rew, "distance_reward": dis_rew}
        # In practice, you should write a dict represent each part of the reward.
