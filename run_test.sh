# test
instance=easy_setcover
test_model_path=./results/reinforce_rlk_corlat_all_medium_corlat/reinforce_rlk_corlat_all_medium_corlat_2024_12_11_10_30_42_0000--s-2386
itr=98

CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 nohup python parallel_reinforce_algorithm.py \
    --config_file configs/${instance}_config.json \
    --reward_type solving_time \
    --instance_type ${instance} \
    --train_type test \
    --use_cutsel_percent_policy False \
    --policy_type no_token \
    --scip_seed 1 \
    --test_model_itr ${itr} \
    --test_model_path ${test_model_path} \
    > ./log/exp_${instance}_test_s1_itr${itr}.log 2>&1