# /data/HEM_ICLR23_Dataset/easy/setcover/transfer_500r_1000c_0.05d
# /data/HEM_ICLR23_Dataset/easy/mis/transfer_500_4
# /data/HEM_ICLR23_Dataset/easy/knapsack/test_60_12
# /data/HEM_ICLR23_Dataset/medium/corlat/test
# /data/HEM_ICLR23_Dataset/medium/mik/test
# /data/HEM_ICLR23_Dataset/hard/anonymous/test/test_mps
# /data/HEM_ICLR23_Dataset/hard/load_balancing/test/test_mps
# /data/HEM_ICLR23_Dataset/hard/miplib_mixed_neos/test
# /data/HEM_ICLR23_Dataset/hard/miplib_mixed_supportcase/test

instance_list=(easy_mis easy_knapsack medium_mik medium_corlat hard_anonymous hard_load_balancing hard_miplib_mixed_neos hard_miplib_mixed_supportcase) # corlat  easy_setcover
instance_path_list=(/data/HEM_ICLR23_Dataset/easy/mis/transfer_500_4 /data/HEM_ICLR23_Dataset/easy/knapsack/test_60_12 /data/HEM_ICLR23_Dataset/medium/mik/test /data/HEM_ICLR23_Dataset/medium/corlat/test /data/HEM_ICLR23_Dataset/hard/anonymous/test/test_mps /data/HEM_ICLR23_Dataset/hard/load_balancing/test/test_mps /data/HEM_ICLR23_Dataset/hard/miplib_mixed_neos/test /data/HEM_ICLR23_Dataset/hard/miplib_mixed_supportcase/test) # /data/HEM_ICLR23_Dataset/medium/corlat/test, /data/HEM_ICLR23_Dataset/easy/setcover/transfer_500r_1000c_0.05d
seed_list=(1 2 3)
sepasel_rule_list=(default nosepa RandomPriority RandomFreq)


for ((n=0;n<${#instance_list[@]};n++))
do
    for ((i=0;i<${#seed_list[@]};i++))
    do
        for ((j=0;j<${#sepasel_rule_list[@]};j++))
        do
        CUDA_VISIBLE_DEVICES=7 nohup python heuristics_sepa_sel.py \
            --instance_path ${instance_path_list[n]} \
            --instance_type ${instance_list[n]} \
            --sepasel_rule ${sepasel_rule_list[j]} \
            --random_num 50 \
            --n_jobs 8 \
            --seed ${seed_list[i]} \
            > ./log/exp_${instance_list[n]}_${sepasel_rule_list[j]}_s${seed_list[i]}.log 2>&1
        done
    done
done