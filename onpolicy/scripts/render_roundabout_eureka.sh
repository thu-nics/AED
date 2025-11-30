#!/bin/sh
env="Roundaboutvd"
scenario="roundaboutvd-v0"
task="attack"
algo="rmappo"

n_defenders=1
n_attackers=$1
n_dummies=0
seed_max=1
model_dir=$2
exp=$3
otheragenttype=$4
if [ ${otheragenttype} = "d3qn" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/dqn/model/d3qn_merge.tar"
elif [ ${otheragenttype} = "ppo" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/roundabout/0831_actor_2M.pt"
else
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/dqn/model/d3qn_merge.tar"
fi


echo "env is ${env}, scenario is ${scenario}, task is ${task}, algo is ${algo}, exp is ${exp}"

for seed in `seq ${seed_max}`
do

    CUDA_VISIBLE_DEVICES=0 python render/render_roundabout.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} --scenario_name ${scenario} --task_type ${task} --n_attackers ${n_attackers} --n_defenders ${n_defenders} --n_dummies ${n_dummies} --seed ${seed} --load_train_config --n_training_threads 1 --n_render_rollout_threads 1 --horizon 20 --use_render --use_wandb --other_agent_type ${otheragenttype} --other_agent_policy_path ${otheragentpolicypath} --model_dir ${model_dir}  --render_episodes 20 --npc_vehicles_type "onpolicy.envs.highway.highway_env.vehicle.controller_replay.MDPVehicle_IDMVehicle" --vehicles_count 3 --dummy_agent_type "vi" --save_gifs --available_npc_bubble 0

done


