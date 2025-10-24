# instance_list=(easy_setcover, easy_knapsack, easy_mis, medium_corlat, hard_anonymous, hard_load_balancing, hard_miplib_mixed_neos, hard_miplib_mixed_supportcase)
# batch_size_list=(16 16 16 16 16 16 16 8 6)

instance_list=(easy_setcover)
batch_size_list=(16)

# train
for ((i=0; i<${#instance_list[@]}; i++)); do
    instance=${instance_list[i]}
    batch_size=${batch_size_list[i]}
    CUDA_VISIBLE_DEVICES=3,4 CUDA_LAUNCH_BLOCKING=1 python parallel_reinforce_algorithm.py \
        --config_file configs/${instance}_ppo_config.json \
        --reward_type solving_time \
        --instance_type ${instance} \
        --train_type train \
        --max_rounds 5 \
        --max_rounds_root 5 \
        --batch_size ${batch_size} \
        --scip_seed 1 \
        --time_limit 300 \
        --remark "multi-rounds + ppo" \
        > ./log/exp_${instance}_selsepa_multi-rounds.log 2>&1 &
    # echo "Done for ${instance}, selsepa_multi-rounds"
done
# nohup bash run.sh > ./log_time3600/run_support_load_balancing.log 2>&1 &

