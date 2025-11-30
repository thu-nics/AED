#!/usr/bin/env python
import sys
import os
import wandb
import socket
import setproctitle
import numpy as np
from pathlib import Path
import torch
from onpolicy.config import get_config
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv, ChooseSimpleSubprocVecEnv, ChooseSimpleDummyVecEnv
# from onpolicy.envs.highway.Highway_Env_Eureka_GPT import HighwayGPTEnv
import importlib

cuda_devices = os.getenv("CUDA_VISIBLE_DEVICES", "0")  # 默认值为 "0"

print(f"CUDA_VISIBLE_DEVICES is set to: {cuda_devices}")

device_index = cuda_devices.split(",")[0]  # 只取第一个设备，如果有多个设备可以处理

print(f"device_index: {device_index}")
module_name = f"onpolicy.envs.highway.Highway_Env_Eureka_GPT_GPU{device_index}"
current_dir = os.path.dirname(os.path.abspath(__file__))
module_file_path = f"{current_dir}/../../envs/highway/Highway_Env_Eureka_GPT_GPU{device_index}.py"

with open(module_file_path, "r") as f:
    print(f.read())
    
spec = importlib.util.spec_from_file_location(module_name, module_file_path)
module = importlib.util.module_from_spec(spec)
sys.modules[module_name] = module
spec.loader.exec_module(module)
HighwayGPTEnv = module.HighwayGPTEnv
# HighwayGPTEnv = importlib.import_module(f"onpolicy.envs.highway.Highway_Env_Eureka_GPT_GPU{device_index}.HighwayGPTEnv")

def make_train_env(all_args):
    """
    the wrapper to instantiate the Highway env with multiple vehicles controlled by trained agents, Value Iteration based RL agent, training agent and rule-based agents (Intelligent Driver Model, IDM model).
    """
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Highway":
                env = HighwayGPTEnv(all_args)
            else:
                print("Can not support the " +
                      all_args.env_name + "environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Highway":
                env = HighwayEnv(all_args)
            else:
                print("Can not support the " +
                      all_args.env_name + "environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 5000)
            return env
        return init_env
    if all_args.n_eval_rollout_threads == 1:
        return ChooseSimpleDummyVecEnv([get_env_fn(0)])
    else:
        return ChooseSimpleSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])

def make_render_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Highway":
                env = HighwayEnv(all_args)
            else:
                print("Can not support the " +
                      all_args.env_name + "environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 5000)
            return env
        return init_env
    return ChooseSimpleDummyVecEnv([get_env_fn(0)])

def parse_args(args, parser):
    parser.add_argument('--scenario_name', type=str,
                        default='highway-v0', help="Which scenario to run on")

    parser.add_argument('--task_type', type=str,
                        default='attack', choices = ["attack","defend","all"], 
                        help="train attacker or defender")

    parser.add_argument("--npc_vehicles_type", type=str, default="onpolicy.envs.highway.highway_env.vehicle.behavior.IDMVehicle", help="by default, choose IDM Vehicle model (a rule-based model with ability to change lane & speed). And also could be set as 'onpolicy.envs.highway.highway_env.vehicle.dummy.DummyVehicle' or 'onpolicy.envs.highway.highway_env.vehicle.werling.werling.WerlingVehicle' to launch a werling vehicle or 'onpolicy.envs.highway.highway_env.vehicle.controller_replay.MDPVehicle_IDMVehicle' to launch the vehicle with switchable control method")
    
    parser.add_argument("--other_agent_type", type=str, 
                        default="ppo", choices = ["d3qn","ppo","vi","IDM","mcts","rvi"],
                        help='Available type is "d3qn[duel_ddqn agent]" or "ppo[onpolicy agent]". Update "IDM[IDM_loose]" version for test.')
    parser.add_argument('--other_agent_policy_path', type=str,
                        default='../envs/highway/agents/policy_pool/ppo/model/actor.pt', 
                        help="If the path is set as '../envs/highway/agents/policy_pool/dqn/model/dueling_ddqn_obs25_act5_baseline.tar' ")
    parser.add_argument("--use_same_other_policy", action='store_false', 
                        default=True, 
                        help="whether to use the same model")

    parser.add_argument("--dummy_agent_type", type=str, 
                        default="vi", choices = ["vi","rvi","mcts","d3qn"], 
                        help='Available type is "[vi]ValueIteration" or "[rvi]RobustValueIteration" or "[mcts]MonteCarloTreeSearch" or "[d3qn]duel_ddqn".')
    parser.add_argument('--dummy_agent_policy_path', type=str,
                        default='../envs/highway/agents/policy_pool/ppo/model/actor.pt', 
                        help="If the path is set as '../envs/highway/agents/policy_pool/dqn/model/dueling_ddqn_obs25_act5_baseline.tar' ")
    parser.add_argument("--use_same_dummy_policy", action='store_true', 
                        default=False, 
                        help="whether to use the same model")

    parser.add_argument('--n_defenders', type=int,
                        default=1, help="number of defensive vehicles, default:1")
    parser.add_argument('--n_attackers', type=int,
                        default=1, help="number of attack vehicles")
    parser.add_argument('--n_dummies', type=int,
                        default=0, help="number of dummy vehicles")

    parser.add_argument('--horizon', type=int,
                        default=40, help="the max length of one task")
    parser.add_argument('--dt', type=float,
                        default=1.0, help="the simulation time")
    parser.add_argument('--simulation_frequency', type=int,
                        default=5, help="the simulation frequency of the env")
    parser.add_argument('--vehicles_count', type=int,
                        default=50, help="# of npc cars")
    parser.add_argument('--collision_reward', type=float,
                        default=-1.0, help="the collision penalty of the car")
    parser.add_argument('--available_npc_bubble', type=int,
                        default=3, help="# npc cars in bubble")


    parser.add_argument("--reward_highest_speed", type=int, default=35, help="by default, the highest speed of the vehicle is set as 35. ")

    parser.add_argument("--use_render_vulnerability", action='store_true', default=False, help="whether to use the same model")

    parser.add_argument("--use_offscreen_render", action='store_true', default=False, help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")

    parser.add_argument("--bubble_length", type=int, default=10, help="bubble length")

    parser.add_argument("--tensorboard_logs", type=str, default="../tensorboard_logs", help="the path to save the logs")
    # parser.add_argument("--cuda", type=bool, default=True, help="by default, use cuda to train the model")
    # parser.add_argument("--num_env_steps", type=int, default=2500, help="the number of total training steps")
    # all_args = parser.parse_known_args(args)[0]
    all_args, other_args = parser.parse_known_args(args)
    print("other_args", other_args)
    print("all_args", all_args)

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.algorithm_name == "rmappo" or all_args.algorithm_name == "rmappg":
        assert (all_args.use_recurrent_policy or all_args.use_naive_recurrent_policy), ("check recurrent policy!")
    elif all_args.algorithm_name == "mappo" or all_args.algorithm_name == "mappg":
        assert (all_args.use_recurrent_policy == False and all_args.use_naive_recurrent_policy == False), ("check recurrent policy!")
    else:
        raise NotImplementedError

    assert (all_args.use_render and all_args.use_render_vulnerability)==False, ("can not set render options both True, turn off one of them.")

    # cuda
    print("cuda", all_args.cuda)
    all_args.cuda = True 
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device(f"cuda:0")
        print(f"Using device: {device}")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    # run dir
    run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[
                   0] + "/results") / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name / all_args.tensorboard_logs
    print("run_dir", run_dir)
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    if all_args.use_wandb:
        run = wandb.init(config=all_args,
                         project=all_args.env_name,
                         entity=all_args.user_name,
                         notes=socket.gethostname(),
                         name=str(all_args.algorithm_name) + "_" +
                         str(all_args.experiment_name) +
                         "_seed" + str(all_args.seed),
                         group=all_args.scenario_name,
                         dir=str(run_dir),
                         job_type="training",
                         reinit=True)
    else:
        if not run_dir.exists():
            curr_run = 'run1'
        else:
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if str(folder.name).startswith('run')]
            if len(exst_run_nums) == 0:
                curr_run = 'run1'
            else:
                curr_run = 'run%i' % (max(exst_run_nums) + 1)
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))

    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + \
        str(all_args.env_name) + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name))

    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args)

    eval_envs = make_eval_env(all_args) if all_args.use_eval else None

    render_envs = make_render_env(all_args) if all_args.use_render else None
    
    if all_args.task_type == "attack":
        num_agents = all_args.n_attackers
    elif all_args.task_type == "defend":
        num_agents = all_args.n_defenders
    elif all_args.task_type == "all":
        num_agents = all_args.n_defenders + all_args.n_attackers
    else:
        raise NotImplementedError

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "render_envs":render_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }
    print("num_env_steps: ", all_args.num_env_steps)

    print("Tensorboard Directory: ", all_args.tensorboard_logs)

    # run experiments
    if all_args.share_policy:
        from onpolicy.runner.shared.highway_runner import HighwayRunner as Runner
    else:
        raise NotImplementedError

    runner = Runner(config)
    runner.run()
    
    # post process
    envs.close()
    
    if all_args.use_eval and eval_envs is not None:
        eval_envs.close()

    if all_args.use_render and render_envs is not None:
        render_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()

    # print("runner id", runner.id)


if __name__ == "__main__":
    main(sys.argv[1:])
