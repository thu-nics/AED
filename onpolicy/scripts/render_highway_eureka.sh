#!/bin/sh
env="Highway"
scenario="highway-v0"
task="attack"
n_defenders=1
n_attackers=$1
vehicles_count=$((n_defenders + n_attackers))

echo "vehicles_count is $vehicles_count"
n_dummies=0
algo="rmappo"
seed_max=1
model_dir=$2
exp=$3

otheragenttype=$4
if [ ${otheragenttype} = "d3qn" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/dqn/model/dueling_ddqn_obs25_act5_baseline.tar"
elif [ ${otheragenttype} = "ppo" ]; then
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/actor.pt"
else
  otheragentpolicypath="onpolicy/envs/highway/agents/policy_pool/ppo/model/actor.pt"
fi


echo "env is ${env}"
for seed in `seq ${seed_max}`
do

    CUDA_VISIBLE_DEVICES=$4 python render/render_highway.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} --scenario_name ${scenario} --task_type ${task} --n_attackers ${n_attackers} --n_defenders ${n_defenders} --n_dummies ${n_dummies} --seed ${seed} --load_train_config --n_training_threads 1 --n_render_rollout_threads 1 --horizon 40 --use_render --use_wandb --other_agent_type ${otheragenttype} --other_agent_policy_path ${otheragentpolicypath} --model_dir ${model_dir}  --render_episodes 20 --npc_vehicles_type "onpolicy.envs.highway.highway_env.vehicle.controller_replay.MDPVehicle_IDMVehicle" --vehicles_count ${vehicles_count} --dummy_agent_type "vi" --save_gifs --available_npc_bubble 1

done
