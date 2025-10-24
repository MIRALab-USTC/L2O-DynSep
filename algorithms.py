import argparse
import os
from sqlalchemy import all_
from tqdm import tqdm 
import torch
import torch.nn as nn
import numpy as np
import json 
import copy 
import os.path as osp
import math

import torch.optim as optim
from torch.optim import lr_scheduler

from sepasel_agent import SepaSelectAgent
from logger import logger
from data import MyData

from utils import setup_logger, create_stats_ordered_dict, set_global_seed
from utilss.mean_std import RunningMeanStd
from rollout_storage import RolloutStorage

class PPOAlg():
    def __init__(
        self,
        env, 
        encoder_net,
        policy_net,
        value_net,
        device,
        # ppo kwargs
        clip_param=0.2,
        ppo_epoch=1,
        max_grad_norm=2.0,
        optimizer_class='Adam',
        actor_net_lr=1e-4,
        critic_net_lr=1e-4,
        reward_scale=1,
        num_epochs=100,
        batch_size=32,
        train_decode_type='stochastic',
        critic_beta=0.9,
        train_steps_per_epoch=1,
        lr_decay=False,
        lr_decay_step=5,
        lr_decay_rate=0.96,
        normalize=False,
        normalize_reward=True,
        reward_type='solving_time',
        data_augmentation=False,
        aug_times=4
    ):
        self.env = env
        self.encoder_net = encoder_net
        self.policy_net = policy_net
        self.value_net = value_net
        self.actor_net_lr = actor_net_lr
        self.critic_net_lr = critic_net_lr
        self.reward_scale = reward_scale
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.device = device
        self.train_steps_per_epoch = train_steps_per_epoch
        self.reward_type = reward_type
        self.data_augmentation = data_augmentation
        self.aug_times = aug_times

        # decode type
        self.train_decode_type = train_decode_type

        # ppo kwargs
        self.ppo_epoch = ppo_epoch
        self.clip_param = clip_param
        
        # optimizer
        if isinstance(optimizer_class, str):
            optimizer_class = eval('optim.'+optimizer_class)
            self.optimizer_class = optimizer_class
        
        self.policy_optimizer = optimizer_class(
            self.policy_net.parameters(),
            lr=self.actor_net_lr
        )

        self.critic_beta = critic_beta
        # using critic net as a baseline function
        self.value_optimizer = optimizer_class([
            {'params': self.encoder_net.parameters(), 'lr': self.critic_net_lr}, 
            {'params': self.value_net.parameters(), 'lr': self.critic_net_lr}     
        ])
        
        # lr scheduler
        self.lr_decay = lr_decay
        self.lr_decay_step = lr_decay_step
        self.lr_decay_rate = lr_decay_rate
        if self.lr_decay:
            self.policy_lr_scheduler = lr_scheduler.StepLR(
                self.policy_optimizer,
                self.lr_decay_step,
                gamma=self.lr_decay_rate
            )

        self.train_highlevel_epoch = 0
    
        # normalizer
        self.normalize = normalize
        if normalize:
            feature_shape = (self.policy_net.embedding_dim,)
            self.mean_std = RunningMeanStd(feature_shape)

        self.normalize_reward = normalize_reward

    def _compute_log_pi(self, states, actions):
        batch_size = len(states)
        # log_pi = torch.zeros(batch_size,1).to(self.device)

        if (torch.cuda.memory_cached(0)/1024**3) > 4.5:
            # empty torch cache
            logger.log("warning!!! torch cuda out of memory policy!")
            logger.log(f"cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
            logger.log(f"cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
            torch.cuda.empty_cache()
        # ADD history state features based on the results of _compute_state_features

        _, _, logprob = self.policy_net.logprobs(
            states, [[action[0] for action in actions_per_epi] for actions_per_epi in actions], [[action[1] for action in actions_per_epi] for actions_per_epi in actions]
        )   # logprob: (horizon) / (batch_size, horizon) if batch_size > 1

        for i in range(batch_size):
            nan_indices = torch.where(logprob[i] < -1e5)
            if nan_indices[0].numel():
                logger.log('warning: low level policy logprob current too small, we clip it to -1e5 and detach it!!!')
                logprob[nan_indices] = torch.tensor(-1e5)
        
        # for step in range(batch_size):
        #     if logprob.item() < -1e5:
        #         log_pi[step] = -1e5
        #         logger.log('warning: low level policy logprob current too small, we clip it to -1e5 and detach it!!!')
        #     else:
        #         log_pi[step] = logprob

        return logprob

    def get_clip_indexes(self, surr1, surr2):
        surr = torch.cat((surr1,surr2), dim=1)
        _, indexes = torch.min(surr, dim=1)
        clip_ratio = torch.sum(indexes).cpu().detach().item() / surr1.shape[0]

        return clip_ratio

    def update_policy(self, sample):
        states_batch, actions_batch,  \
            avg_returns_batch, value_preds_batch, adv_batch, log_pi_old_batch = sample
        
        states_batch = [state.detach() for state in states_batch]
        log_pi = self._compute_log_pi(states_batch, actions_batch)
        log_pi = torch.cat(log_pi, dim=0).reshape(-1,1)
        log_pi_old_batch = [torch.from_numpy(np.array(log_pi)) for log_pi in log_pi_old_batch]
        log_pi_old_batch = torch.cat(log_pi_old_batch, dim=0).reshape(-1,1).float().to(self.device)
        adv_batch = [torch.from_numpy(np.array(adv)) for adv in adv_batch]
        adv_batch = torch.cat(adv_batch, dim=0).reshape(-1,1).float().to(self.device)
        
        ratio = torch.exp(
            log_pi - log_pi_old_batch
        )
        print(f"ratio shape {ratio.shape}")
        print(f"adv shape {adv_batch.shape}")
        surr1 = ratio * adv_batch
        print(f"surr1 shape {surr1.shape}")
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param,
                            1.0 + self.clip_param) * adv_batch
        clip_ratio = self.get_clip_indexes(surr1, surr2)
        print(f"clip_ratio {clip_ratio}")

        actor_loss = -torch.min(surr1, surr2).mean()
        self.policy_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(),
                                            self.max_grad_norm)
        self.policy_optimizer.step()

        return actor_loss

    def update_value(self, sample):
        states_batch, actions_batch, avg_returns_batch, \
            value_preds_batch, adv_batch, log_pi_old_batch = sample
        
        sample_len = len(states_batch)
        # add encoder_net, episode_based replay buffer
        if (torch.cuda.memory_cached(0)/1024**3) > 4.5:
            # empty torch cache
            logger.log("warning!!! torch cuda out of memory value!")
            logger.log(f"cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
            logger.log(f"cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
            torch.cuda.empty_cache()
        
        values = self.value_net(states_batch) # should be (batch_size, horizon)
        values = torch.cat(values, dim=0).reshape(-1,1)

        avg_returns_batch = [torch.from_numpy(np.array(adv_returns)) for adv_returns in avg_returns_batch]
        avg_returns_batch = torch.cat(avg_returns_batch, dim=0).reshape(-1,1).float().to(self.device)

        value_loss = 0.5 * (avg_returns_batch - values).pow(2).mean()
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        return value_loss
    
    def train(self, raw_results, epoch):
        '''
            process raw_results: list of datasets (dict of list/rollouts)
        '''
        rollouts = RolloutStorage(
            raw_results,
            self.encoder_net,
            self.value_net,
            self.policy_net,
            self.device,
            self.reward_type,
            self.reward_scale,
            data_augmentation=self.data_augmentation,
            aug_times=self.aug_times
        )

        '''
            update actor critic
        '''
        value_loss_epoch = 0
        actor_loss_epoch = 0
        cnt = 0
        for train_epoch in range(self.ppo_epoch):  # training repetitions with the same batch of samples
            log_prefix = f"training epoch: {epoch}, training loop: {train_epoch}"
            data_generator = rollouts.data_generator(self.batch_size)
            for sample in data_generator:
                actor_loss = self.update_policy(sample)
                logger.log(f"{log_prefix} step {cnt} update low policy: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {cnt} update low policy: cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
                torch.cuda.empty_cache()

                value_loss = self.update_value(sample)

                value_loss_epoch += value_loss.item()
                actor_loss_epoch += actor_loss.item()
                cnt += 1
                logger.log(f"{log_prefix} step {cnt} update value: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {cnt} update value: cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
                # empty torch cache
                torch.cuda.empty_cache()

        if self.lr_decay:
            self.policy_lr_scheduler.step()
            logger.log(f"epoch: {epoch}, policy optimizer lr: {self.policy_optimizer.param_groups[0]['lr']}")
        
        # save model            
        self.save_checkpoint(epoch)

        # log data
        # logger.tb_logger.add_histogram("neg_rewards", neg_rewards, global_step=epoch)
        logger.record_tabular('Epoch', epoch)
        logger.record_dict(create_stats_ordered_dict('training/Avg Returns', rollouts.avg_returns))
        logger.record_dict(create_stats_ordered_dict('training/Log pi old', rollouts.log_pi_old))
        logger.record_tabular('training/value loss', value_loss_epoch/cnt)
        logger.record_tabular('training/Actor loss', actor_loss_epoch/cnt)
        stats = {}
        for k in rollouts.env_step_infos.keys():
            if not (k.startswith('separator') or k=='last_neg_reward' or k=='file_name'):
                stats.update(create_stats_ordered_dict(
                    'training/'+k,
                    rollouts.env_step_infos[k]
                ))
            elif k=='last_neg_reward':
                for k2 in rollouts.env_step_infos[k][0].keys():
                    stats.update(create_stats_ordered_dict(
                        'training/'+k,
                        [rollouts.env_step_infos[k][i][k2] for i in range(len(rollouts.env_step_infos[k]))]
                    ))
        logger.record_dict(stats)

        logger.tb_logger.add_histogram("rewards", np.concatenate(rollouts.rewards), global_step=epoch)

    def save_checkpoint(self, epoch):
        # TODO: add value net params save checkpoint
        state_dict = {}
        state_dict['policy_net'] = self.policy_net.state_dict()
        state_dict['encoder_net'] = self.encoder_net.state_dict()
        state_dict['value_net'] = self.value_net.state_dict()
        if self.normalize:
            state_dict['mean'] = self.mean_std.mean
            state_dict['std'] = self.mean_std.std
            state_dict['epsilon'] = self.mean_std.epsilon

        logger.save_itr_params(epoch, state_dict)


class ReinforceBaselineAlg():
    def __init__(
        self,
        env,
        encoder_net,
        policy_net, # policy net in sepasel_agent
        value_net,
        device,
        evaluate_freq=1,
        evaluate_samples=1,
        optimizer_class='Adam',
        actor_net_lr=1e-4,
        critic_net_lr=1e-4,
        reward_scale=1,
        num_epochs=100,
        max_grad_norm=2.0,
        batch_size=32,
        train_decode_type='stochastic',
        evaluate_decode_type='greedy',
        reward_type='solving_time',
        baseline_type="no_baseline", # ['no_baseline', 'simple', 'net']
        critic_beta=0.9,
        train_steps_per_epoch=1,
        lr_decay=False,
        lr_decay_step=5,
        lr_decay_rate=0.96,
        normalize=False,
        normalize_reward=True
    ):
        self.env = env
        self.encoder_net = encoder_net
        self.policy_net = policy_net
        if value_net is not None:
            self.value_net = value_net
        else:
            self.value_net = value_net
        self.actor_net_lr = actor_net_lr
        self.critic_net_lr = critic_net_lr
        self.reward_scale = reward_scale
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.device = device
        self.reward_type = reward_type
        self.train_steps_per_epoch = train_steps_per_epoch

        # decode type
        self.train_decode_type = train_decode_type
        self.evaluate_decode_type = evaluate_decode_type

        # evaluate 
        self.evaluate_freq = evaluate_freq
        self.evaluate_samples = evaluate_samples
        
        # optimizer
        if isinstance(optimizer_class, str):
            optimizer_class = eval('optim.'+optimizer_class)
            self.optimizer_class = optimizer_class
        
        self.policy_optimizer = optimizer_class(
            self.policy_net.parameters(),
            lr=self.actor_net_lr
        )

        self.baseline_type = baseline_type
        self.critic_beta = critic_beta
        if self.baseline_type == 'net':
            # using critic net as a baseline function
            self.value_optimizer = optimizer_class([
                {'params': self.encoder_net.parameters(), 'lr': self.critic_net_lr}, 
                {'params': self.value_net.parameters(), 'lr': self.critic_net_lr}     
            ])
            self.critic_mse = torch.nn.MSELoss()
        elif self.baseline_type == 'simple':
            self.critic_exp_mvg_avg = torch.zeros(1)
            # .to(self.device)
        
        # lr scheduler
        self.lr_decay = lr_decay
        self.lr_decay_step = lr_decay_step
        self.lr_decay_rate = lr_decay_rate
        if self.lr_decay:
            self.policy_lr_scheduler = lr_scheduler.StepLR(
                self.policy_optimizer,
                self.lr_decay_step,
                gamma=self.lr_decay_rate
            )
        
        # normalizer
        self.normalize = normalize
        if normalize:
            feature_shape = (self.policy_net.embedding_dim,)
            self.mean_std = RunningMeanStd(feature_shape)

        self.normalize_reward = normalize_reward

    def _prob_to_logp(self, prob):
        logprob = 0
        for p in prob:
            logp = torch.log(p)
            logprob += logp
        # logprob[(logprob < -10000).detach()] = 0.
        
        return logprob

    # def evaluate(self, epoch):
    #     logger.log(f"evaluating...  epoch: {epoch}")
    #     neg_solving_time = np.zeros((1, self.evaluate_samples))
    #     neg_total_nodes = np.zeros((1, self.evaluate_samples))
    #     for i in range(self.evaluate_samples):
    #         self.env.reset()
    #         sepasel_agent = SepaSelectAgent(
    #             scip_model=self.env.m,
    #             encoder_net=self.encoder_net,
    #             policy_net=self.policy_net,
    #             value_net=self.value_net,
    #             device=self.device,
    #         )
    #         env_step_info = self.env.step(sepasel_agent)
    #         neg_solving_time[:,i] = env_step_info['solving_time']
    #         neg_total_nodes[:,i] = env_step_info['ntotal_nodes']
    #     logger.record_tabular('evaluating/Neg Solving time', np.mean(neg_solving_time))
    #     logger.record_tabular('evaluating/Neg Total Nodes', np.mean(neg_total_nodes))

    def save_checkpoint(self, epoch):
        state_dict = {}
        state_dict['policy_net'] = self.policy_net.state_dict()
        state_dict['encoder_net'] = self.encoder_net.state_dict()
        if self.value_net is not None:
            state_dict['value_net'] = self.value_net.state_dict()
        if self.normalize:
            state_dict['mean'] = self.mean_std.mean
            state_dict['std'] = self.mean_std.std
            state_dict['epsilon'] = self.mean_std.epsilon

        logger.save_itr_params(epoch, state_dict)

    def _process_env_info(self, env_step_infos):
        env_info = {}
        for k in env_step_infos[0].keys():
            env_info[k] = []
            for info in env_step_infos:
                env_info[k].extend(info[k])

        return env_info

    def _normalize_state(self, state):
        mean = self.mean_std.mean
        std = self.mean_std.std
        epsilon = self.mean_std.epsilon

        return (state - mean) / (std+epsilon)

    def _process_data(self, raw_results):
        env_step_infos = [result[0] for result in raw_results]
        training_datasets = [result[1] for result in raw_results] # list of dict 
        states = []
        actions = []
        sepa_rounds = []
        neg_rewards = []
        new_step_infos = {}
        for dict_data in training_datasets:
            states.extend(dict_data['state']) # list of dict with numpy elements
            actions.extend(dict_data['action']) # list of list
            sepa_rounds.extend(dict_data['sepa_round'])
            neg_rewards.extend(dict_data['neg_reward'])
        # states 有2个维度，第1个维度表示不同instance之间收集的states，第2个维度表示同一instance，不同sepa_round的状态（目前sepa_round=1）
        print(f"debug log neg_rewards: {neg_rewards}")
        print(f"debug log states len: {len(states)}")  # num of tuples in training datasets
        # neg_rewards = np.vstack(neg_rewards)
        flat_neg_rewards = [item for sublist in neg_rewards for item in sublist]
        neg_rewards = self.reward_scale * neg_rewards
        if self.normalize_reward:
            # log raw neg rewards
            logger.record_dict(create_stats_ordered_dict('training/Nonnormalize Neg Reward', neg_rewards))
            neg_rewards_mean = np.mean(flat_neg_rewards)
            neg_rewards_std = np.std(flat_neg_rewards)
            neg_rewards = [[(x - neg_rewards_mean) / (neg_rewards_std + 1e-3) for x in sublist] for sublist in neg_rewards]

        for k in env_step_infos[0].keys():
            new_step_infos[k] = []
        for step_info in env_step_infos:  # convert list of dicts to dict with list element
            for k in step_info.keys():
                new_step_infos[k].extend(step_info[k])
        # if self.normalize:  # graph states would been normalized by GNN
        #     # update mean_std
        #     logger.log("normalizing data .....")
        #     stack_states = np.vstack(states)
        #     self.mean_std.update(stack_states)
        #     # log non-normalize states
        #     feature_len = stack_states.shape[1]
        #     for i in range(feature_len):
        #         logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th non-normalize feature', stack_states[:,i:i+1]))
        #     # normalize states
        #     normalize_states = [self._normalize_state(state) for state in states]
        #     return neg_rewards, normalize_states, actions, sepa_rounds, new_step_infos

        return neg_rewards, states, actions, sepa_rounds, new_step_infos

    def _compute_sm_entropy(self, probs):
        probs = torch.squeeze(probs)
        entropy = 0
        for prob in probs:
            entropy -= prob * torch.log(prob)
        return entropy

    def train(self, raw_results, epoch):
        neg_rewards, states, actions, _, env_step_infos = self._process_data(raw_results)
        import ipdb
        ipdb.set_trace()
        # states to torch
        ### compute policy gradient 
        # compute baseline function 
        total_num_samples = len(states)  # num of episodes in training data
        if total_num_samples < self.batch_size:
            train_loop = 1
        elif total_num_samples % self.batch_size == 0:
            train_loop = int(total_num_samples / self.batch_size)
        else:
            train_loop = int(total_num_samples / self.batch_size) + 1

        # if self.baseline_type == 'simple':
        #     if epoch == 1:
        #         self.critic_exp_mvg_avg = neg_rewards.mean()
        #     else:
        #         self.critic_exp_mvg_avg = (self.critic_exp_mvg_avg * self.critic_beta) + ((1. - self.critic_beta) * neg_rewards.mean())

        for i in range(train_loop):
            import ipdb
            ipdb.set_trace()
            if i == (train_loop - 1):
                batch_size = len(states[i*self.batch_size:])  # 按episode分batch
            else:
                batch_size = self.batch_size
            logger.log(f"training epoch: {epoch}, training loop: {train_loop}")
            log_prefix = f"training epoch: {epoch}, training loop: {train_loop}"

            logprobs = torch.zeros((batch_size, 1)).to(self.device)
            if self.baseline_type == 'net':
                neg_baseline_value = torch.zeros((batch_size, 1)).to(self.device)
            for j in range(batch_size):
                logger.log(f"{log_prefix} step {j}: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {j}: cuda cached: {torch.cuda.memory_reserved(0)/1024**3} GB")
                if (torch.cuda.memory_reserved(0)/1024**3) > 4.5:
                    # empty torch cache
                    torch.cuda.empty_cache()
                    logger.log("Emptying the cuda cache...")
                cur_index = int(i * self.batch_size + j)
                # state = torch.from_numpy(states[cur_index][0]).float().to(self.device) 
                print('cur_index={}'.format(cur_index))
                print('len(states)={}, states[0]\'s length={}'.format(len(states), len(states[0])))
                # state =  MyData.from_numpy_dict(states[cur_index][0]) # [cur_index]表示第cur_index个instance收集的state，[0]表示第1个sepa_round
                # state = state.reshape(state.shape[0], 1, state.shape[1])
                # action = [torch.from_numpy(actions[cur_index][0][0]).to(torch.int32).to(self.device), torch.from_numpy(actions[cur_index][0][1]).to(torch.int32).to(self.device)]
                # action = torch.from_numpy(actions[cur_index][0]).to(torch.int32).to(self.device)
                epi_actions = torch.from_numpy(np.array(actions[cur_index])).to(torch.int32).to(self.device)
                import ipdb
                ipdb.set_trace()
                epi_states = [self.encoder_net(MyData.from_numpy_dict(state)) for state in states[cur_index]]
                mask_probs, logprob = self.policy_net.logprobs(
                    [torch.cat(epi_states, dim=1)], [epi_actions]
                )
                if logprob.item() < -4000:
                    logprobs[j,:] = logprob.detach()
                    logger.log('warning: logprob too small, we drop it!!!')
                else:
                    logprobs[j,:] = logprob
                if self.baseline_type == 'net':
                    neg_baseline_value[j,:] = self.value_net([torch.cat(epi_states, dim=1)])[0]
                # if i == 0 and j == 0:
                #     # log tensorboard 
                #     priority = action[0]*action[1]
                #     # logger.tb_logger.add_scalar("masked_priority", priority.cpu().detach().numpy(), global_step=epoch)
                #     logger.tb_logger.add_histogram("masked_priority", priority.cpu().detach().numpy(), global_step=epoch)
                #     for pos in range(logprob.shape[1]): 
                #         logger.tb_logger.add_histogram(f"position {pos} mask probability distribution", logprob[0,pos,:], global_step=epoch)
                    # for pos, prob_distribution in enumerate(pointer_probs): 
                    #     logger.tb_logger.add_histogram(f"position {pos} pointer probability distribution", prob_distribution, global_step=epoch)
            pos_1_entropy = self._compute_sm_entropy(mask_probs[0][0][0])
            logger.record_tabular('pos_1_entropy', pos_1_entropy.item())

            if i == (train_loop - 1) :
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.batch_size:]).float().to(self.device)
            else:
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.batch_size:(i+1)*self.batch_size]).float().to(self.device)
            
            if self.baseline_type == 'simple':
                neg_advantage = minibatch_neg_rewards - torch.tensor([self.critic_exp_mvg_avg], dtype=torch.float, device=self.device)
            elif self.baseline_type == 'no_baseline':
                neg_advantage = minibatch_neg_rewards
            elif self.baseline_type == 'net':
                neg_advantage = minibatch_neg_rewards - neg_baseline_value.detach()
            # compute policy loss
            reinforce_loss = (neg_advantage * logprobs).mean() # the cross entropy between Q and \pi
            self.policy_optimizer.zero_grad()
            reinforce_loss.backward() # compute gradient
            # clip gradient norms
            torch.nn.utils.clip_grad_norm(self.policy_net.parameters(),
                    float(self.max_grad_norm), norm_type=2)            
            self.policy_optimizer.step()
            # compute value loss 
            if self.baseline_type == 'net':
                critic_loss = self.critic_mse(neg_baseline_value, minibatch_neg_rewards)
                self.value_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm(self.encoder_net.parameters(),
                        float(self.max_grad_norm), norm_type=2)  
                torch.nn.utils.clip_grad_norm(self.value_net.parameters(),
                        float(self.max_grad_norm), norm_type=2)  
                self.value_optimizer.step()

            torch.cuda.empty_cache()
        # lr update
        if self.lr_decay:
            self.policy_lr_scheduler.step()
            logger.log(f"epoch: {epoch}, policy optimizer lr: {self.policy_optimizer.param_groups[0]['lr']}")
        # save model            
        self.save_checkpoint(epoch)

        # log data
        logger.tb_logger.add_histogram("neg_rewards", neg_rewards, global_step=epoch)
        logger.record_tabular('Epoch', epoch)
        logger.record_dict(create_stats_ordered_dict('training/Neg Reward', neg_rewards))
        # logger.record_tabular('training/Neg Reward', neg_rewards.mean().item())
        logger.record_tabular('training/Neg Advantage', neg_advantage.mean().item())
        logger.record_dict(create_stats_ordered_dict('training/logprobs',logprobs.cpu().detach().numpy()))
        logger.record_tabular('training/reinforce loss', reinforce_loss.item())
        if self.baseline_type == 'simple':
            logger.record_tabular('training/Critic Value', self.critic_exp_mvg_avg.item())
        elif self.baseline_type == 'net':
            logger.record_tabular('training/Critic Loss', critic_loss.item())
            logger.record_tabular('training/Critic Value', neg_baseline_value.mean().item())
        
        # log states
        # logger.record_dict(create_stats_ordered_dict('training/len cuts', [len(state) for state in states]))
        # feature_len = states[0].shape[1]
        # for i in range(feature_len):
        #     logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th feature', np.vstack([state[:,i:i+1] for state in states])))
        # # logger.record_dict(create_stats_ordered_dict('training/sel cuts num', sel_cuts_nums))

        stats = {}
        for k in env_step_infos:
            if not k.startswith('separator'):
                stats.update(create_stats_ordered_dict(
                    'training/'+k,
                    env_step_infos[k]
                ))
        logger.record_dict(stats)

    def log_evaluate_stats(self, evaluate_results):
        neg_solving_time = np.vstack([result[0] for result in evaluate_results])
        neg_total_nodes = np.vstack([result[1] for result in evaluate_results])
        primaldualintegral = np.vstack([result[2] for result in evaluate_results])
        primal_dual_gap = np.vstack([result[4] for result in evaluate_results])
        stats = {}
        stats.update(
            create_stats_ordered_dict('evaluating/Neg Solving time', neg_solving_time)
        )
        stats.update(
            create_stats_ordered_dict('evaluating/Neg Total Nodes', neg_total_nodes)
        )        
        stats.update(
            create_stats_ordered_dict('evaluating/PrimalDualIntegral', primaldualintegral)
        )
        stats.update(
            create_stats_ordered_dict('evaluating/primal_dual_gap', primal_dual_gap)
        )
        if self.reward_type == "lp_solution_value":
            lp_solution_value = []
            for result in evaluate_results:
                lp_solution_value.extend(result[3])        
            stats.update(
                create_stats_ordered_dict('evaluating/lp_solution_value', lp_solution_value)
            )
        return stats

class HRLReinforceAlg(ReinforceBaselineAlg):
    def __init__(
        self,
        env,
        pointer_net,
        value_net,
        cutsel_percent_policy,
        sel_cuts_percent,
        device,
        train_highlevel_policy_freq,
        train_highlevel_batch_size,
        highlevel_actor_lr,
        **alg_kwargs
    ):
        ReinforceBaselineAlg.__init__(
            self,
            env,
            pointer_net,
            value_net,
            sel_cuts_percent,
            device,
            **alg_kwargs
        )

        self.highlevel_actor_lr = highlevel_actor_lr
        self.cutsel_percent_policy = cutsel_percent_policy
        self.cutsel_percent_policy_optimizer = self.optimizer_class(
            self.cutsel_percent_policy.parameters(),
            lr=self.highlevel_actor_lr
        )
        if self.lr_decay:
            self.cutsel_percent_policy_lr_scheduler = lr_scheduler.StepLR(
                self.cutsel_percent_policy_optimizer,
                self.lr_decay_step,
                gamma=self.lr_decay_rate
            )

        self.train_highlevel_policy_freq = train_highlevel_policy_freq
        self.train_highlevel_batch_size = train_highlevel_batch_size
        self.train_highlevel_epoch = 1
        self.training_highlevel_dataset = {
            'states': [],
            'actions': [],
            'neg_rewards': []
        }
        self.critic_exp_mvg_avg_high_level = torch.zeros(1)
        # .to(self.device)

    def train_highlevel_policy(self, raw_results, epoch):
        stats = {}
        if epoch % self.train_highlevel_policy_freq == 0:
            self._update_highlevel_dataset(raw_results)
            stats = self._train_highlevel()
            self.train_highlevel_epoch += 1
            # clear old dataset
            self.training_highlevel_dataset = {
                'states': [],
                'actions': [],
                'neg_rewards': []
            }
        return stats

    # def _update_highlevel_dataset(self, raw_results):
    #     training_highlevel_dataset = [result[2] for result in raw_results]
    #     for dict_data in training_highlevel_dataset:
    #         self.training_highlevel_dataset['states'].extend(dict_data['state']) # list of array
    #         self.training_highlevel_dataset['actions'].extend(dict_data['action']) # list of int 
    #         self.training_highlevel_dataset['neg_rewards'].extend(dict_data['neg_reward']) # list of int

    def _update_highlevel_dataset(self, raw_results):
        # clear past data
        self.training_highlevel_dataset = {
            'states': [],
            'actions': [],
            'neg_rewards': []
        }
        training_highlevel_dataset = [result[2] for result in raw_results]
        for dict_data in training_highlevel_dataset:
            self.training_highlevel_dataset['states'].extend(dict_data['state']) # list of array
            self.training_highlevel_dataset['actions'].extend(dict_data['action']) # list of int 
            self.training_highlevel_dataset['neg_rewards'].extend(dict_data['neg_reward']) # list of int

    def save_checkpoint(self, epoch):
        model_state_dict = self.pointer_net.state_dict()
        cutsel_percent_state_dict = self.cutsel_percent_policy.state_dict()
        state_dict = {
            "pointer_net": model_state_dict,
            "cutsel_percent_net": cutsel_percent_state_dict
        }
        if self.normalize:
            state_dict['mean'] = self.mean_std.mean
            state_dict['std'] = self.mean_std.std
            state_dict['epsilon'] = self.mean_std.epsilon
        logger.save_itr_params(epoch, state_dict)

    def _train_highlevel(self):
        # get data
        states = self.training_highlevel_dataset['states']
        actions = self.training_highlevel_dataset['actions']
        neg_rewards = np.vstack(self.training_highlevel_dataset['neg_rewards'])
        neg_rewards = neg_rewards * self.reward_scale
        if self.normalize:
            # update mean_std
            logger.log("normalizing data .....")
            stack_states = np.vstack(states)
            self.mean_std.update(stack_states)
            # log non-normalize states
            # feature_len = stack_states.shape[1]
            # for i in range(feature_len):
            #     logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th non-normalize feature', stack_states[:,i:i+1]))
            # normalize states
            states = [self._normalize_state(state) for state in states]

        total_num_samples = len(states)
        if total_num_samples < self.train_highlevel_batch_size:
            train_loop = 1
        elif total_num_samples % self.train_highlevel_batch_size == 0:
            train_loop =  int(total_num_samples / self.train_highlevel_batch_size)
        else:
            train_loop =  int(total_num_samples / self.train_highlevel_batch_size) + 1
        
        if self.train_highlevel_epoch == 1:
            self.critic_exp_mvg_avg_high_level = neg_rewards.mean()
        else:
            self.critic_exp_mvg_avg_high_level = (self.critic_exp_mvg_avg_high_level * self.critic_beta) + ((1. - self.critic_beta) * neg_rewards.mean())
        infos = {}
        for i in range(train_loop):
            if i == (train_loop - 1):
                batch_size = len(states[i*self.train_highlevel_batch_size:])
            else:
                batch_size = self.train_highlevel_batch_size
            logger.log(f"training epoch: {self.train_highlevel_epoch}, training loop: {i}/{train_loop}")
            log_prefix = f"training epoch: {self.train_highlevel_epoch}, training loop: {i}/{train_loop}"
            logprobs = torch.zeros((batch_size, 1)).to(self.device)
            for j in range(batch_size):
                logger.log(f"{log_prefix} step {j}: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {j}: cuda cached: {torch.cuda.memory_reserved(0)/1024**3} GB")
                cur_index = int(i * self.train_highlevel_batch_size + j)
                state = torch.from_numpy(states[cur_index]).float().to(self.device)
                state = state.reshape(state.shape[0], 1, state.shape[1])
                action = torch.tensor(actions[cur_index], dtype=torch.float, device=self.device)

                logprob, info = self.cutsel_percent_policy.log_prob(state, action=action)
                if logprob.item() < -1e5:
                    logprobs[j,:] = logprob.detach()
                    logger.log('warning: high level policy logprob too small, we detach it to drop it!!!')
                else:
                    logprobs[j,:] = logprob
                    
                if i == 0 and j == 0:
                    for k in info.keys():
                        infos[k] = []
                for k in info.keys():
                    infos[k].append(info[k].item())

            if i == (train_loop - 1) :
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.train_highlevel_batch_size:]).float().to(self.device)
            else:
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.train_highlevel_batch_size:(i+1)*self.train_highlevel_batch_size]).float().to(self.device)
            
            if self.baseline_type == 'simple':
                neg_advantage = minibatch_neg_rewards - torch.tensor([self.critic_exp_mvg_avg_high_level], dtype=torch.float, device=self.device)
            else:
                neg_advantage = minibatch_neg_rewards
            
            reinforce_loss = (neg_advantage * logprobs).mean()
            self.cutsel_percent_policy_optimizer.zero_grad()
            reinforce_loss.backward() # compute gradient
            # clip gradient norms
            torch.nn.utils.clip_grad_norm(self.cutsel_percent_policy.parameters(),
                    float(self.max_grad_norm), norm_type=2)            
            self.cutsel_percent_policy_optimizer.step()

            torch.cuda.empty_cache()
        # lr update
        if self.lr_decay:
            self.cutsel_percent_policy_lr_scheduler.step()
            logger.log(f"high level policy epoch: {self.train_highlevel_epoch}, policy optimizer lr: {self.cutsel_percent_policy_optimizer.param_groups[0]['lr']}")
        
        # log data
        stats = {}
        Prefix = 'training_highlevel_policy'
        stats.update(create_stats_ordered_dict(f'{Prefix}/Neg Reward', neg_rewards))
        stats.update(create_stats_ordered_dict(f'{Prefix}/Neg Advantage', neg_advantage.mean().item()))
        stats.update(create_stats_ordered_dict(f'{Prefix}/logprobs', logprobs.cpu().detach().numpy()))
        stats.update(create_stats_ordered_dict(f'{Prefix}/cut_percent_actions', actions))
        stats[f'{Prefix}/reinforce loss'] = reinforce_loss.item()
        stats[f'{Prefix}/Critic Value'] = self.critic_exp_mvg_avg_high_level.item()
        for k in infos.keys():
            stats.update(create_stats_ordered_dict(
                Prefix+k,
                infos[k]
            ))

        return stats