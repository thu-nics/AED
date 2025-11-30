#!/bin/sh
env="Highway"
scenario="highway-v0"
task="attack"
n_defenders=1
n_attackers=$1
vehicles_count=$((n_defenders + n_attackers))

echo "vehicles_count is $vehicles_count"
n_dummies=0

seed=2
otheragenttype=$2
if [ ${otheragenttype} = "d3qn" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/dqn/model/dueling_ddqn_obs25_act5_baseline.tar"
elif [ ${otheragenttype} = "ppo" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/actor.pt"
else
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/actor.pt"
fi
algo="rmappo"

exp="1025_${otheragenttype}def_seed${seed}_${n_attackers}att"
username="AED"
ulimit -n 22222

echo "env is ${env}, scenario is ${scenario}, task is ${task}, algo is ${algo}, exp is ${exp}"
echo "seed is ${seed}:"

n_rollout_threads=500

tensorboard_logs=$3
CUDA_VISIBLE_DEVICES=$4 python train/train_highway_eureka.py --user_name ${username} --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} --scenario_name ${scenario} --task_type ${task} --n_attackers ${n_attackers} --n_defenders ${n_defenders} --n_dummies ${n_dummies} --seed ${seed} --n_training_threads 1 --n_rollout_threads ${n_rollout_threads} --n_eval_rollout_threads 1 --horizon 20 --episode_length 40 --log_interval 1 --use_render_vulnerability --other_agent_type ${otheragenttype} --use_centralized_V --dummy_agent_type "vi" --other_agent_policy_path ${otheragentpolicypath} --dummy_agent_type "vi" --vehicles_count ${vehicles_count} --npc_vehicles_type "onpolicy.envs.highway.highway_env.vehicle.controller_replay.MDPVehicle_IDMVehicle" --use_offscreen_render --bubble_length 20 --tensorboard_logs ${tensorboard_logs} --save_interval 100 --available_npc_bubble 1
