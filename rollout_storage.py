import numpy as np
import random
import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from logger import logger
from data import MyData

class RolloutStorage():
    def __init__(self, raw_results, encoder_net, value_net, policy_net, device, reward_type, reward_scale, data_augmentation=False, aug_times=4):
        self.raw_results = raw_results # list of dict of list of int/array
        self.encoder_net = encoder_net
        self.value_net = value_net
        self.policy_net = policy_net
        self.device = device 
        self.reward_type = reward_type
        self.reward_scale = reward_scale

        # rollout datasets 
        self.states = [] # list of array
        self.actions = [] # list of list
        # self.sel_cuts_percents = [] # list of float
        self.rewards = [] # list of dict
        self.avg_returns = [] # list of array
        self.value_preds = [] # list of float 
        self.adv = [] # list of float 
        self.log_pi_old = [] # list of float 
        self.env_step_infos = {}

        self.data_augmentation = data_augmentation
        self.aug_times = aug_times

        self._process_raw_results()

        # tmp debug
        # print(f"length states: {len(self.states)}")
        # print(f"length actions: {len(self.actions)} ")
        # print(f"length sel cuts percents: {len(self.sel_cuts_percents)}")
        # print(f"length rewards: {len(self.rewards)}")
        # print(f"length avg_returns: {len(self.avg_returns)}")
        # print(f"length value_preds: {len(self.value_preds)}")
        # print(f"length adv: {len(self.adv)}")
        # print(f"length log pi: {len(self.log_pi_old)}")

    def _insert_data(self, rollout_data):
        reward_list = [self.reward_scale * r for r in rollout_data['reward']] # [1:]
        if self.reward_type == 'dual_bound_change':
            self.states.append(rollout_data['state'][:-1])
            self.actions.append(rollout_data['action'][:-1])
            # self.sel_cuts_percents.append(rollout_data['sel_cuts_percent'][:-1])
            self.rewards.append(reward_list)
            
            avg_returns = self._compute_return(reward_list)
            # ADD _compute_state_encodes
            state_encodes = self._compute_state_encodes(rollout_data['state'][:-1])
            value_preds = self._compute_values(state_encodes)
            # value_preds = self._compute_values(rollout_data['state'][:-1])
            adv = [avg_returns[i]-value_preds[i] for i in range(len(avg_returns))]
            self.adv.append(adv)
            self._compute_log_pi_old(state_encodes, rollout_data['action'][:-1])
        
        elif self.reward_type in ['solving_time', 'primaldualintegral']:
            self.states.append(rollout_data['state'])
            self.actions.append(rollout_data['action'])
            # self.sel_cuts_percents.append(rollout_data['sel_cuts_percent'])
            self.rewards.append(reward_list)

            avg_returns = self._compute_return(reward_list)
            state_encodes = self._compute_state_encodes(rollout_data['state'])
            value_preds = self._compute_values(state_encodes)
            # value_preds = self._compute_values(rollout_data['state'])     
            adv = [avg_returns[i]-value_preds[i] for i in range(len(avg_returns))]
            self.adv.append(adv)
            self._compute_log_pi_old(state_encodes, rollout_data['action'])
        
        else:
            raise NotImplementedError

    def _compute_return(self, rewards):
        # print(f"length rewards: {len(rewards)}")
        avg_returns = np.zeros(len(rewards))
        avg_returns[-1] = rewards[-1]
        for step in reversed(range(len(rewards)-1)):
            avg_returns[step] = avg_returns[step+1] + rewards[step]
        self.avg_returns.append(avg_returns.tolist())
        
        return avg_returns.tolist()

    def _compute_state_encodes(self, states):
        # ADD index of episode
        epi_states = [self.encoder_net(MyData.from_numpy_dict(state)) for state in states]
        return torch.cat(epi_states, dim=0)
    
    def _compute_values(self, states):  # ADD epi_states as inputs, replacing the states
        with torch.no_grad():
            value_preds = self.value_net([states])
        value_preds = value_preds[0].cpu().detach().numpy() # should be [(horizon,s)]
        self.value_preds.extend(value_preds)
        return value_preds

    def _compute_log_pi_old(self, states, actions):  # ADD epi_states as inputs, replacing the states
        episode_len = len(states)
        log_pi_old = np.zeros(episode_len)
        
        with torch.no_grad():
            # ADD history state features based on the results of _compute_state_features
            _, _, logprob = self.policy_net.logprobs(
                [states], [[action[0] for action in actions]], [[action[1] for action in actions]]
            )   # logprob: (horizon) / (batch_size, horizon) if batch_size > 1

        for step in range(episode_len):
            if logprob[0][step].cpu().item() < -1e5:
                log_pi_old[step] = -1e5
                logger.log('warning: low level policy logprob old too small, we clip it to -1e5!!!')
            else:
                log_pi_old[step] = logprob[0][step].cpu().item()

        self.log_pi_old.append(log_pi_old.tolist())

    def list_to_numpy(self):
        self.states = np.vstack(self.states)
        self.actions = np.vstack(self.actions)
        # self.sel_cuts_percents = np.vstack(self.sel_cuts_percents)
        self.rewards = np.vstack(self.rewards)
        self.avg_returns = np.vstack(self.avg_returns)
        self.value_preds = np.vstack(self.value_preds) 
        self.adv = np.vstack(self.adv) 
        self.log_pi_old = np.vstack(self.log_pi_old) 

    def random_permute(self, rollout_datasets):
        aug_datasets = {}
        # aug_datasets['sel_cuts_percent'] = rollout_datasets['sel_cuts_percent']
        aug_datasets['reward'] = rollout_datasets['reward']
        aug_datasets['state'] = []
        aug_datasets['action'] = []

        for j, state in enumerate(rollout_datasets['state']):
            tmp_state = np.zeros_like(state)
            tmp_action = []
            indexes = np.arange(state.shape[0])
            random.shuffle(indexes)
            new_indexes = []

            for i, index in enumerate(indexes):
                tmp_state[index,:] = state[i,:]
                new_indexes.append(index)
            
            for idx in rollout_datasets['action'][j]:
                tmp_action.append(new_indexes[idx])
            
            aug_datasets['state'].append(tmp_state)
            aug_datasets['action'].append(tmp_action)
        
        return aug_datasets

    def _aug_datasets(self, training_datasets):
        new_training_datasets = []
        for rollout_datasets in training_datasets:
            new_training_datasets.append(rollout_datasets)
            for i in range(self.aug_times):
                aug_datasets = self.random_permute(rollout_datasets)
                new_training_datasets.append(aug_datasets)

        return new_training_datasets
        
    def _process_raw_results(self):
        env_step_infos = [result[0] for result in self.raw_results]
        for k in env_step_infos[0].keys():
            self.env_step_infos[k] = []
        for step_info in env_step_infos:  # convert list of dicts to dict with list element
            for k in step_info.keys():
                self.env_step_infos[k].extend(step_info[k])
        
        training_datasets = [result[1] for result in self.raw_results]
        if self.data_augmentation:
            training_datasets = self._aug_datasets(training_datasets)

        stacked_training_datasets = [data for sublist in training_datasets for data in sublist]  # outer loop: stacks for multi-processes, inner loop: stacks for episodes
        for rollout_datasets in stacked_training_datasets:
            if len(rollout_datasets['reward']) <= 0:
                print(f"warning!!! cut rollout length <= 0")
                continue
            self._insert_data(rollout_datasets)


    def data_generator(self, mini_batch_size):
        # ADD sampling in the unit of episode
        batch_size = len(self.rewards) # num of episodes
        sampler = BatchSampler(
            SubsetRandomSampler(range(batch_size)),
            mini_batch_size,
            drop_last=False)
        for idxes in sampler: # sampling by episode
            # states_batch = [self.states[i] for i in idxes]
            state_encodes_batch = [self._compute_state_encodes(self.states[i]) for i in idxes] # [(horizon, block_size(23), n_embd) for i in idxes]
            actions_batch = [self.actions[i] for i in idxes]
            # sel_cuts_percents_batch = [self.sel_cuts_percents[i] for i in idxes]
            avg_returns_batch = [self.avg_returns[i] for i in idxes]
            value_preds_batch = [self.value_preds[i] for i in idxes]
            adv_batch = [self.adv[i] for i in idxes]
            log_pi_old_batch = [self.log_pi_old[i] for i in idxes]

            yield state_encodes_batch, actions_batch, \
                  avg_returns_batch, value_preds_batch, adv_batch, log_pi_old_batch


