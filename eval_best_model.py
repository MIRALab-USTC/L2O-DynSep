import argparse
import os
from random import random
from re import L
from unittest import result
from sqlalchemy import all_
from tqdm import tqdm 
import torch
import numpy as np
import pandas as pd
import json 
import copy 
import os.path as osp
import math
import gtimer as gt
from collections import OrderedDict

import torch.optim as optim

import torch.multiprocessing as mp
import multiprocessing as python_mp

from environments import SCIPSepaSelEnv, SEPA_LIST
from sepasel_agent import SepaSelectAgent, RawAgent, GetCutsAgent, GetAddedCutsEvent, NodeFocusedEvent
from logger import logger
from algorithms import ReinforceBaselineAlg, PPOAlg

from actorcritic_net import ActorNetwork, CriticNetwork
from encoder_net import FeatureExtractor

from utils import setup_logger, create_stats_ordered_dict, set_global_seed, get_average_models
from utilss.mean_std import RunningMeanStd

# CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python eval_best_model.py --time_limit 3600 --n_jobs 7 --multi_devices 4 5 6 7 > ./log_time3600/eval_best_model.log 2>&1 &
# CUDA_VISIBLE_DEVICES=0,1,2,3 nohup python eval_best_model.py --time_limit 3600 --n_jobs 8 --multi_devices 0 1 2 3 > ./log_time3600/eval_best_model2.log 2>&1 &

# test_kwargs['n_jobs'] = args.n_jobs
# device_kwargs = ['0','1','6','7']
torch.multiprocessing.set_start_method('spawn', force=True)
_LOCAL_LOG_DIR = 'results'
GENERAIIZATION_DIR = 'eval_best_model'
# ablation_list = ['woMaxrounds', 'woTransformer', 'woDynGraph', 'woDynGraph_woTransformer']
instance_list = ['hard_miplib_mixed_neos', 'hard_anonymous']  # ['easy_setcover', 'easy_mis', 'easy_knapsack', 'medium_mik', 'medium_corlat', 'hard_anonymous', 'hard_load_balancing', 'hard_miplib_mixed_neos', 'hard_miplib_mixed_supportcase']
# instance_list = ['hard_miplib_mixed_supportcase', 'hard_load_balancing']
ablation = 'ourMethod_time3600'
# instance_list = ['easy_setcover', 'easy_mis', 'easy_knapsack', 'medium_mik']

def test(
    return_queue,
    instance_path,
    instance_file_list,
    encoder,
    policy,
    device,
    test_decode_type,
    train_type,
    seed,
    scip_seed,
    **env_kwargs
):
    # os.environ['CUDA_VISIBLE_DEVICES'] = device
    device = 'cuda:{}'.format(device)
    torch.cuda.set_device(device)
    encoder = encoder.to(device)
    policy = policy.to(device)
    _ = set_global_seed(seed)
    print(f"pid: {os.getpid()} debug log random seed {seed}")
    print(f"pid: {os.getpid()}, instance_files: {instance_file_list}")
    neg_solving_time = np.zeros((len(instance_file_list), 1))
    neg_total_nodes = np.zeros((len(instance_file_list), 1))
    primaldualintegral = np.zeros((len(instance_file_list), 1))
    primal_dual_gap = np.zeros((len(instance_file_list), 1))
    config_time = np.zeros((len(instance_file_list), 1))
    separator_priority = np.empty((len(instance_file_list), 1), dtype=object)
    separator_freq = np.empty((len(instance_file_list), 1), dtype=object)
    separator_cutoffs = np.empty((len(instance_file_list), 1), dtype=object)
    separator_domreds = np.empty((len(instance_file_list), 1), dtype=object)
    separator_appliedcuts = np.empty((len(instance_file_list), 1), dtype=object)
    separator_foundcuts = np.empty((len(instance_file_list), 1), dtype=object)
    separator_num = np.zeros((len(instance_file_list), 1))

    f_name_list = []
    for i, f_name in enumerate(instance_file_list):
        env_kwargs['single_instance_file'] = f_name
        env = SCIPSepaSelEnv(
            instance_path,
            scip_seed,
            seed,
            **env_kwargs
        )
        env.reset()
        enternode_event = NodeFocusedEvent(
            env.m,
            env_kwargs['max_rounds']
        )
        getcuts_event = GetAddedCutsEvent(
            env.m,
            train_type
        )
        sepasel_agent = SepaSelectAgent(
                env.m,
                encoder,
                policy,
                device,
                test_decode_type,
                train_type,
                getcuts_event
            )
        env_step_info = env.step(sepasel_agent, Event=[getcuts_event, enternode_event])

        neg_solving_time[i,:] = env_step_info['solving_time']
        neg_total_nodes[i,:] = env_step_info['ntotal_nodes']
        primaldualintegral[i,:] = env_step_info['primaldualintegral']
        primal_dual_gap[i,:] = env_step_info['primal_dual_gap']
        config_time[i,:] = env_step_info['config_time']
        separator_priority[i,:] = env_step_info['separator_priority']
        separator_freq[i,:] = env_step_info['separator_freq']
        separator_cutoffs[i,:] = env_step_info['separator_cutoffs']
        separator_domreds[i,:] = env_step_info['separator_domreds']
        separator_appliedcuts[i,:] = env_step_info['separator_appliedcuts']
        separator_foundcuts[i,:] = env_step_info['separator_foundcuts']
        separator_num[i,:] = env_step_info['separator_num']

        sepasel_agent.free_history_states()
        logger.log(f"pid: {os.getpid()}, instance: {f_name}, done")
        f_name_list.append(f_name)

    return_queue.put(
        (neg_solving_time, neg_total_nodes,primaldualintegral,primal_dual_gap,config_time,separator_priority,separator_freq,
         separator_cutoffs, separator_domreds, separator_appliedcuts, separator_foundcuts, separator_num, f_name_list)
    )

def process_and_log_results(raw_results,out_dir,log_prefix):
    neg_solving_time = np.vstack([result[0] for result in raw_results])
    neg_total_nodes = np.vstack([result[1] for result in raw_results])
    primaldualintegral = np.vstack([result[2] for result in raw_results])
    primal_dual_gap = np.vstack([result[3] for result in raw_results])
    config_time = np.vstack([result[4] for result in raw_results])
    separator_priority = np.vstack([result[5] for result in raw_results])
    separator_freq = np.vstack([result[6] for result in raw_results])
    separator_cutoffs = np.vstack([result[7] for result in raw_results])
    separator_domreds = np.vstack([result[8] for result in raw_results])
    separator_appliedcuts = np.vstack([result[9] for result in raw_results])
    separator_foundcuts = np.vstack([result[10] for result in raw_results])
    separator_num = np.vstack([result[11] for result in raw_results])

    f_name_list = []
    for result in raw_results:
        f_name_list.extend(result[12])
    # for result in raw_results:
    #     sel_cuts_num.extend(result[6]['sel_cuts_num'])
    #     cuts_total_num.extend(result[6]['cuts_total_num'])
    
    new_results = {
        'solving_time': neg_solving_time,
        'neg_total_nodes': neg_total_nodes,
        "primaldualintegral": primaldualintegral,
        "primal_dual_gap": primal_dual_gap,
        "config_time": config_time,
        "separator_priority": separator_priority,
        "separator_freq": separator_freq, 
        "separator_cutoffs": separator_cutoffs,
        "separator_domreds": separator_domreds,
        "separator_appliedcuts": separator_appliedcuts,
        "separator_foundcuts": separator_foundcuts,
        "separator_num": separator_num,
        "f_name_list": f_name_list
    }
    print(f"solving time mean: {np.mean(neg_solving_time)}, and std: {np.std(neg_solving_time)}, and min: {np.min(neg_solving_time)}, and max: {np.max(neg_solving_time)}")
    print(f"total nodes mean: {np.mean(neg_total_nodes)}, and total nodes std: {np.std(neg_total_nodes)}, and min: {np.min(neg_total_nodes)}, and max: {np.max(neg_total_nodes)}")
    print(f"primal dual integral mean: {np.mean(primaldualintegral)}, and std: {np.std(primaldualintegral)}")
    print(f"primal dual gap mean: {np.mean(primal_dual_gap)}, and std: {np.std(primal_dual_gap)}")
    logger.log(f"config time mean: {np.mean(config_time)}, and std: {np.std(config_time)}")
    # print(f"sel_cuts_num mean: {np.mean(sel_cuts_num)}, and std: {np.std(sel_cuts_num)}")
    # print(f"cuts_total_num mean: {np.mean(cuts_total_num)}, and std: {np.std(cuts_total_num)}")
    
    # out_dir = instance_type + '_'+  out_dir
    # if not os.path.exists(out_dir):
    #     os.makedirs(out_dir)
    save_npy = os.path.join(out_dir, '{}.npy'.format(log_prefix))
    np.save(save_npy, new_results)


# Define the columns to be extracted
sub_columns = [
    'solving time', 
    'primaldualintegral', 
    'primal_dual_gap', 
    'neg_total_nodes', 
    'config_time', 
    'Epoch'
]


def main():
    torch.multiprocessing.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description="RL for learning to config separators")
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--scip_seed', type=int, default=1)
    parser.add_argument('--max_rounds', type=int, default=5)
    parser.add_argument('--max_rounds_root', type=int, default=5)
    parser.add_argument('--time_limit', type=int, default=10) # for log file name 
    parser.add_argument('--n_jobs', type=int, default=5)
    parser.add_argument('--multi_devices', nargs='+', type=int, default=['0'])
    args = parser.parse_args()

    for instance in instance_list:

        # Create a list of corresponding Std columns
        columns_to_extract = [f'testing/{col} Mean' for col in sub_columns[:-1]] + ['Epoch']
        columns_to_extract_std = [f'testing/{col} Std' for col in sub_columns[:-1]]
        all_kwargs = json.load(open(f'configs/{instance}_ppo_config.json', 'r'))
        
        experiment_kwargs = all_kwargs['experiment']
        env_kwargs = all_kwargs['env']
        exp_prefix = experiment_kwargs['exp_prefix'] + '_' + env_kwargs['single_instance_file'] + '_' + instance
        log_dir = os.path.join(_LOCAL_LOG_DIR, exp_prefix)
        data_dir = os.path.join(log_dir, exp_prefix + '_' + ablation, 'progress.csv')
        try:
            results = pd.read_csv(data_dir)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            continue

        # Find the row with the maximum 'testing/solving time Mean' value
        if instance.startswith('easy') or instance.startswith('medium'):
            compared_stat = 'testing/solving time Mean'
        elif instance.startswith('hard'):
            compared_stat = 'testing/primaldualintegral Mean'
        best_row = results.loc[results[compared_stat].idxmin()]

        # Extract the desired columns from the row
        try:
            extracted_data = best_row[columns_to_extract]  
        except KeyError as e:
            print(f"Error: {e}")
            columns_to_extract = [s for s in columns_to_extract if not 'config_time' in s]
            columns_to_extract_std = [s for s in columns_to_extract_std if not 'config_time' in s]
            extracted_data = best_row[columns_to_extract]

        extracted_std_data = best_row[columns_to_extract_std]

        # Format the data as 'mean (std)'
        for col, mean_col, std_col in zip(sub_columns, columns_to_extract[:-1], columns_to_extract_std):
            formatted_value = f"{extracted_data[mean_col].round(2)} ({extracted_std_data[std_col].round(2)})"

        test_kwargs = all_kwargs['test_kwargs']
        test_kwargs['test_model_itr'] = str(int(extracted_data['Epoch']) - 1)
        test_kwargs['test_model_path'] = os.path.dirname(data_dir)
        test_kwargs['n_jobs'] = args.n_jobs
        device_kwargs = all_kwargs['devices']
        device_kwargs['multi_devices'] = args.multi_devices
        
        env_kwargs = all_kwargs['env']
        env_kwargs['max_rounds'] = args.max_rounds
        env_kwargs['max_rounds_root'] = args.max_rounds_root
        env_kwargs['scip_time_limit'] = args.time_limit
        env_kwargs.pop('instance_file_path')
        all_kwargs['experiment']['seed'] = args.seed
        seed = set_global_seed(all_kwargs['experiment']['seed'])

        # load policy model
        device = torch.device(device_kwargs['global_device'])
        # multi_devices = [torch.device(d) for d in device_kwargs['multi_devices']]
        multi_devices = device_kwargs['multi_devices']

        net_share_kwargs = all_kwargs['net_share']
        policy_kwargs = all_kwargs['policy']
        value_kwargs = all_kwargs['value']

        # test_model_base_path = test_kwargs['test_model_base_path']
        test_model_file = os.path.join(test_kwargs['test_model_path'], f"itr_{test_kwargs['test_model_itr']}.pkl")
        print(f'Testing model: {test_model_file}')
        state_dict = torch.load(test_model_file)
        # if len(test_model_file) == 1:
        #     state_dict = torch.load(os.path.join(test_model_file[0]))
        # else:
        #     list_state_dict = [torch.load(os.path.join(cur_test_model_file)) for cur_test_model_file in test_model_file]
        #     state_dict = get_average_models(list_state_dict)

        encoder_net = FeatureExtractor(
            embedding_dim=net_share_kwargs['embedding_dim']
        )
        encoder_net.load_state_dict(state_dict['encoder_net'])
        encoder_net.eval()

        #.to(device)
        # load policy
        policy_net = ActorNetwork(
            embedding_dim=net_share_kwargs['embedding_dim'],
            hidden_dim=net_share_kwargs['hidden_dim'],
            actions_dim=len(SEPA_LIST),
            max_rounds=max(env_kwargs['max_rounds'], env_kwargs['max_rounds_root'])
        )
        #.to(device)
        policy_net.load_state_dict(state_dict['policy_net'])
        policy_net.eval()
        # load running mean std
        feature_shape = (policy_net.embedding_dim,)

        if 'mean' in state_dict.keys():
            mean_std = RunningMeanStd(feature_shape)
            mean_std.set_mean_std(state_dict['mean'], state_dict['std'])
        else:
            mean_std = None

        # get instance file path
        test_instance_path = test_kwargs['test_instance_path']
        print(f'Testing for dataset: {test_instance_path}')
        f_name_list = os.listdir(test_instance_path)
        # assert len(f_name_list) % test_kwargs['n_jobs'] == 0
        file_num_each_worker = math.ceil(len(f_name_list) / (test_kwargs['n_jobs'] * len(device_kwargs['multi_devices'])))

        # running multiprocessing
        return_queue = mp.SimpleQueue()
        # cur_f_list = f_name_list
        # test(return_queue,test_instance_path,cur_f_list,encoder_net,policy_net,0,'greedy',args.train_type,seed,args.scip_seed,**env_kwargs)
        # raw_results = [return_queue.get()]
        processes = []
        for i, worker_device in enumerate(multi_devices):
            st_index = i * test_kwargs['n_jobs']
            for num in range(test_kwargs['n_jobs']):
                if i == (len(multi_devices)-1) and num == (test_kwargs['n_jobs']-1):
                    cur_f_list = f_name_list[(st_index+num)*file_num_each_worker:]
                else:
                    cur_f_list = f_name_list[(st_index+num)*file_num_each_worker:(st_index+num+1)*file_num_each_worker]
                p = mp.Process(
                    target=test,
                    args=(return_queue,test_instance_path,cur_f_list,encoder_net,policy_net,i,'greedy','test',seed,args.scip_seed),
                    kwargs=env_kwargs
                )
                # p.daemon = True # daemon subprocess will automatically terminated when the main process ends.
                p.start()
                processes.append(p)
        raw_results = [return_queue.get() for p in processes] # list of tuple
        for p in processes:
            p.join()
        for p in processes:
            p.close()

        # if len(test_model_file) == 1:
        #     log_prefix = f"{os.path.splitext(os.path.basename(test_model_file[0]))[0]}_seed_{args.scip_seed}_model_test"
        # else:
        #     test_model_indes =  "_".join(os.path.splitext(os.path.basename(cur_test_model_file))[0] for cur_test_model_file in test_model_file)
        #     log_prefix = f"{test_model_indes}_seed_{args.scip_seed}_model_test"
        log_prefix = f"ours_{os.path.splitext(os.path.basename(test_model_file))[0]}_seed_{args.scip_seed}_eval_best_model"
        out_dir = os.path.join(GENERAIIZATION_DIR, GENERAIIZATION_DIR + '_' + instance)
        os.makedirs(out_dir, exist_ok=True)
        process_and_log_results(raw_results, out_dir, log_prefix)

        # if df_aggregate is None:
            
        #     multi_index = pd.MultiIndex.from_product(
        #         [[f'{instance}-{entry}'], sub_columns],  # Exclude 'Epoch' as it doesn't need 'Mean (Std)' formatting
        #         names=['Instance', 'Metric']
        #     )
        #     df_aggregate = pd.DataFrame(columns=multi_index)
            
        #     df_aggregate.at['DynSep', (instance, col)] = formatted_values

if __name__ == '__main__':
    main()
