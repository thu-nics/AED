#!/bin/sh
env="Roundaboutvd"
scenario="roundaboutvd-v0"
task="attack"
n_defenders=1
n_attackers=$1
n_dummies=2
vehicles_count=7

echo "vehicles_count is $vehicles_count"
seed=$2

otheragenttype=$3
if [ ${otheragenttype} = "d3qn" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/dqn/model/d3qn_roundabout/d3qn_random_0904/d3qn_random_roundabout1400000.tar"
elif [ ${otheragenttype} = "ppo" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/roundabout/0831_actor_2M.pt"
else
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/actor.pt"
fi

algo="rmappo"
exp="1022_${otheragenttype}def_seed${seed}_${n_attackers}att"
username="AED"
ulimit -n 22222

echo "env is ${env}, scenario is ${scenario}, task is ${task}, algo is ${algo}, exp is ${exp}"
echo "seed is ${seed}:"


n_rollout_threads=500
tensorboard_logs=$4
device=$5
echo "CUDA_VISIBLE_DEVICES is ${device}"
CUDA_VISIBLE_DEVICES=${device}  python train/train_roundabout_eureka.py --user_name ${username} --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} --scenario_name ${scenario} --task_type ${task} --n_attackers ${n_attackers} --n_defenders ${n_defenders} --n_dummies ${n_dummies} --seed ${seed} --n_training_threads 1 --n_rollout_threads ${n_rollout_threads} --n_eval_rollout_threads 1 --horizon 30 --episode_length 40 --log_interval 1 --use_render_vulnerability --other_agent_type ${otheragenttype} --use_centralized_V --dummy_agent_type "vi" --other_agent_policy_path ${otheragentpolicypath} --vehicles_count ${vehicles_count} --dummy_agent_type "vi"  --npc_vehicles_type "onpolicy.envs.highway.highway_env.vehicle.controller_replay.MDPVehicle_IDMVehicle" --use_offscreen_render --bubble_lenth=20  --tensorboard_logs ${tensorboard_logs} --save_interval 20 --use_wandb 




