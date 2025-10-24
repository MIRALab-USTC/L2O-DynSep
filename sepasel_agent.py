import torch
import numpy as np
import pyscipopt as pyopt
import time
import copy
from state_generator import getUpdatedInputContext
from separators import SEPA_LIST
from pyscipopt import SCIP_RESULT
from logger import logger

class SepaSelectAgent(pyopt.Sepa):
    # Info record
    def __init__(
        self,
        scip_model,
        encoder_net,
        policy_net,
        device,
        decoder_type,
        train_type,
        GetCutsAgent=None
    ):
        super().__init__()
        self.scip_model = scip_model
        self.encoder = encoder_net
        self.policy = policy_net
        self.device = device
        self.decoder_type = decoder_type
        self.train_type = train_type
        self.GetCutsAgent = GetCutsAgent
        self.name = 'sepasel'
        self.desc = 'special separator manager'
        self.freq = 10  # freq=0: executed only at the root node; freq=1: executed at each node
        self.max_round=self.policy.max_rounds
        self.maxbounddist = 1.0
        self.usessubscip = False
        self.delay = False
        self.priority = 2000000
        self.execution_time = 0
        self.first_round = False

        self.data = {'state':[],'action':[],'neg_reward':[],'sepa_round':[],'node_depth':[],'current_nodes_idx':[],'episode_idx':[]}
        self.sepa_round = 0
        self.episode_count = 0
        self.history_states = []
        # self.cuts_info ={}
        self.lp_info = {
            "lp_solution_value": [],
            "lp_solution_integer_var_value": []
        }
        self.default_sepa_priority = self.scip_model.sepaGetPriority()
        self.sepa_list = SEPA_LIST
        self.last_lp_solution_value = None
        self.last_solving_time = None
        self.last_neg_sepa_reward = None
        self.current_node_idx = 1
    def sepaexeclp(self):
        # execution_time_tmp = time.time()
        if self.sepa_round == 0:
            self.current_node_idx = self.scip_model.getNNodes()
        cur_lp_info = self._get_lp_info()
        neg_reward = self._get_reward_info()
        
        for k in cur_lp_info.keys():
            self.lp_info[k].append(cur_lp_info[k])
        # if self.scip_model.getNSepaRounds() == 0 or len(self.history_states) == self.max_round:
        if self.scip_model.getNSepaRounds() == 0 or self.current_node_idx != self.scip_model.getNNodes():
            self.first_round = True
            self.contextAtStep = getUpdatedInputContext(
                model=self.scip_model, 
                cuts=None,
                round_num=self.scip_model.getNSepaRounds(),
            )
            if self.scip_model.getNSepaRounds() > 0 and self.current_node_idx != self.scip_model.getNNodes():
                logger.log("Current separation starts from Round {}, length of the last history states is {}".format(self.scip_model.getNSepaRounds(), len(self.history_states)))
            if self.sepa_round > 0:
                self.history_states = []
                self.episode_count += 1
                self.current_node_idx = self.scip_model.getNNodes()

                # if (torch.cuda.memory_cached(0)/1024**3) > 4.5:
                #     # empty torch cache
                #     logger.log("warning!!! torch cuda out of history states of SepaSelectAgent!")
                #     logger.log(f"cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                #     logger.log(f"cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
                #     torch.cuda.empty_cache()
        else:
            self.first_round = False
            self.contextAtStep = getUpdatedInputContext(
                model=self.scip_model, 
                cuts=self.GetCutsAgent.cur_added_cuts,
                round_num=self.scip_model.getNSepaRounds(),
            )
        self.GetCutsAgent.start = True
        self.GetCutsAgent.cur_added_cuts = []
        # subpro_features, sepa_features = self.encoder(self.contextAtStep)
        # with torch.no_grad():
        #     self.history_states.append(self.encoder(self.contextAtStep))
        # if len(self.history_states) > self.max_round:
        #     print('self.data[sepa_round]= {}'.format(self.data['sepa_round']))
        #     print('self.data[node_depth]= {}'.format(self.data['node_depth']))
        #     print('self.data[current_nodes_idx]= {}'.format(self.data['current_nodes_idx']))
        #     print('self.data[episode_idx]= {}'.format(self.data['episode_idx']))
        #     print('current sepa rounds= {}'.format(self.scip_model.getNSepaRounds()))
        #     print('len(self.history_states)= {}'.format(len(self.history_states)))
        with torch.no_grad():
            self.history_states.append(self.encoder(self.contextAtStep))
            action = self.policy(torch.cat(self.history_states, dim=0), self.decoder_type)
            action_freq = action[0]
            action_max_rounds = action[1]
            # action_trunc = action[1]
            # priority = action[0]*action[1]

        # decide whether to truncate the separation round
        cur_sepa_round = self.scip_model.getNSepaRounds()
        # if action_trunc == 0:
        # if cur_sepa_round > action_trunc*self.max_round:
        if self.first_round == True:
            if self.scip_model.getDepth() == 0:
                self.scip_model.setParam(f'separating/maxroundsroot', action_max_rounds)
            else:
                self.scip_model.setParam(f'separating/maxrounds', action_max_rounds)
            # action_freq = action[0]*0 # if truncation condition is satisfied, stop at the current sepa round
            print('Truncate by action_max_rounds {} at round {}, episode {}'.format(action_max_rounds, cur_sepa_round, self.episode_count))
            # print('Truncate by ratio {} at round {}, episode {}'.format(action_trunc, cur_sepa_round, self.episode_count))

        # decide the frequency & priority of each separator
        for index in range(len(self.sepa_list)):
            on_or_off = 10
            if action_freq[index] == 0:
                on_or_off = -1
            self.scip_model.setParam(f'separating/{self.sepa_list[index]}/freq', on_or_off)
            # self.scip_model.setParam(f'separating/{self.sepa_list[index]}/priority', priority[index])
            priority = self.default_sepa_priority[self.sepa_list[index]]
            self.scip_model.setParam(f'separating/{self.sepa_list[index]}/priority', priority*action_freq[index])
        
        if self.train_type == 'train':
            self.data['state'].append(self.contextAtStep.to_numpy_dict())
            action = [action[0].cpu().detach().numpy(), np.expand_dims(action[1].cpu().detach().numpy(), axis=0)]
            # action = action.cpu().detach().numpy()
            self.data['action'].append(action)
            self.data['neg_reward'].append(neg_reward)
            self.data['sepa_round'].append(self.scip_model.getNSepaRounds())
            # assert self.sepa_round == self.scip_model.getNSepaRounds()
            # self.data['sepa_round'].append(self.sepa_round)
            self.data['node_depth'].append(self.scip_model.getDepth())
            self.data['current_nodes_idx'].append(self.scip_model.getNNodes())
            self.data['episode_idx'].append(self.episode_count)
        self.sepa_round += 1
        # self.execution_time +=  time.time() - execution_time_tmp

        return {'result': pyopt.SCIP_RESULT.DIDNOTFIND}

    def sepaexecsol(self, solution):
        # actual behaviour is implemented in method self.main
        return {'result': pyopt.SCIP_RESULT.DIDNOTRUN}
    
    def get_sepa_round(self):
        return self.sepa_round
    
    def get_data(self):
        return self.data
    
    def _get_lp_info(self):
        lp_info = {}
        lp_info['lp_solution_value'] = self.scip_model.getLPObjVal() # 当前LP solution的objective value
        cols = self.scip_model.getLPColsData()
        col_solution_value = [col.getPrimsol() for col in cols if col.isIntegral()]
        lp_info['lp_solution_integer_var_value'] = [val for val in col_solution_value if val != 0.] 
        return lp_info
        # 返回primal solution中整数型非零variable的取值，整数型指的是binary, integer, implicit integer

    def get_lp_info(self):
        return self.lp_info
    
    def _get_reward_info(self):
        reward_info = {}

        # dual bound improvment
        if self.last_lp_solution_value is None:
            self.last_lp_solution_value = self.scip_model.getDualbound()
            reward_info['dual_bound_improv'] = -1*self.last_lp_solution_value
            # reward_info['dual_bound_improv'] = -1
        else:
            cur_lp_solution_value = self.scip_model.getDualbound()
            reward_info['dual_bound_improv'] = -1*(cur_lp_solution_value - self.last_lp_solution_value)/(self.last_lp_solution_value+1e-6)
            # reward_info['dual_bound_improv'] = -1*cur_lp_solution_value/(self.last_lp_solution_value+1e-6)
            self.last_lp_solution_value = cur_lp_solution_value

        # dual bound improvment
        reward_info['dual_bound'] = self.scip_model.getDualbound()

        # solving time
        if self.last_solving_time is None:
            self.last_solving_time = self.scip_model.getSolvingTime()
            reward_info['solving_time'] = self.last_solving_time
        else:
            cur_solving_time = self.scip_model.getSolvingTime()
            reward_info['solving_time'] = cur_solving_time - self.last_solving_time
            # reward_info['solving_time'] = cur_solving_time
            self.last_solving_time = cur_solving_time

        # neg_sepa_reward
        if self.last_neg_sepa_reward is None:
            self.last_neg_sepa_reward = self._getSepaNegReward()
            reward_info['sepa_neg_reward'] = self.last_neg_sepa_reward
        else:
            cur_neg_sepa_reward = self._getSepaNegReward()
            reward_info['sepa_neg_reward'] = cur_neg_sepa_reward - self.last_neg_sepa_reward
            # reward_info['sepa_neg_reward'] = cur_neg_sepa_reward
            self.last_neg_sepa_reward = cur_neg_sepa_reward

        return reward_info
        # 返回primal solution中整数型非零variable的取值，整数型指的是binary, integer, implicit integer
    
    def free_problem(self):
        self.scip_model.freeProb()
    
    def _getSepaNegReward(self):
        neg_sum = 0
        found_cuts_total_count = 0
        applied_cuts_total_count = 0
        sepa_num = self.scip_model.sepaGetNExecute()


        # for k,v in self.scip_model.sepaGetNCutsFound().items():
        #     found_cuts_total_count += v
        # for k,v in self.scip_model.sepaGetNCutsApplied().items():
        #     applied_cuts_total_count += v

        # applied_cuts_rate = applied_cuts_total_count / found_cuts_total_count
        # neg_sum += np.exp(2*(1 - applied_cuts_rate))

        for k,v in self.scip_model.sepaGetCutsAppliedRate().items():
            if k in SEPA_LIST:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means applied_cuts_num = 0, found_cuts_num > 0, representing a penalty
                neg_sum -= v
        
        for k,v in self.scip_model.sepaGetNDomredsFound().items():
            if k in SEPA_LIST:
                # if v > 0:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means domred_num = 0, representing a penalty
                neg_sum -= v

        for k,v in self.scip_model.sepaGetNCutoffs().items():
            if k in SEPA_LIST:
                # if v > 0:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means cutoffs_num = 0, representing a penalty
                neg_sum -= v

        # neg_sum /= len(self.sepa_list)

        return neg_sum
    
    def free_history_states(self):
        self.history_states = []
        torch.cuda.empty_cache()

class RawAgent(pyopt.Sepa):
    # Info record
    def __init__(
        self,
        scip_model,
        max_rounds,
        train_type,
        GetCutsAgent=None

    ):
        super().__init__()
        self.scip_model = scip_model
        self.train_type = train_type
        self.max_round = max_rounds
        self.GetCutsAgent = GetCutsAgent
        self.name = 'sepasel'
        self.desc = 'special separator manager'
        self.freq = 10  # freq=0: executed only at the root node; freq=1: executed at each node
        self.maxbounddist = 1.0
        self.usessubscip = False
        self.delay = False
        self.priority = 2000000
        self.execution_time = 0

        self.data = {'state':[],'action':[],'neg_reward':[], 'sepa_round':[],'node_depth':[],'current_nodes_idx':[],'episode_idx':[]}
        self.sepa_round = 0
        self.episode_count = 0
        # self.cuts_info ={}
        self.lp_info = {
            "lp_solution_value": [],
            "lp_solution_integer_var_value": []
        }
        self.sepa_list = SEPA_LIST
        self.last_lp_solution_value = None
        self.last_solving_time = None
        self.last_neg_sepa_reward = None
        self.current_node_idx = 1
        self.scip_model.setParam(f'separating/maxroundsroot', self.max_round)
        self.scip_model.setParam(f'separating/maxrounds', self.max_round)
        self.scip_model.setParam('separating/cgmip/maxroundsroot', 0)

    def sepaexeclp(self):
        # execution_time_tmp = time.time()
        if self.sepa_round == 0:
            self.current_node_idx = self.scip_model.getNNodes()
        
        cur_lp_info = self._get_lp_info()
        neg_reward = self._get_reward_info()      
        for k in cur_lp_info.keys():
            self.lp_info[k].append(cur_lp_info[k])
        
        if self.scip_model.getNSepaRounds() == 0 or self.current_node_idx != self.scip_model.getNNodes():    
            self.contextAtStep = getUpdatedInputContext(
                model=self.scip_model, 
                cuts=None,
                round_num=self.scip_model.getNSepaRounds(),
            )
            if self.scip_model.getNSepaRounds() > 0 and self.current_node_idx != self.scip_model.getNNodes():
                logger.log("Current separation starts from Round {}".format(self.scip_model.getNSepaRounds()))
            if self.sepa_round > 0:
                self.episode_count += 1
                self.current_node_idx = self.scip_model.getNNodes()
        else:
            self.contextAtStep = getUpdatedInputContext(
                model=self.scip_model, 
                cuts=self.GetCutsAgent.cur_added_cuts,
                round_num=self.scip_model.getNSepaRounds(),
            )
        self.GetCutsAgent.start = True
        self.GetCutsAgent.cur_added_cuts = []

        action0 = np.zeros((len(self.sepa_list)))
        sepas_priority = {}
        for index in range(len(self.sepa_list)):
            freq_temp = self.scip_model.getParam(f'separating/{self.sepa_list[index]}/freq')
            priority_temp = self.scip_model.getParam(f'separating/{self.sepa_list[index]}/priority')
            sepas_priority[self.sepa_list[index]] = priority_temp
            if priority_temp >= 0:
                action0[index] = 1
            elif priority_temp < 0:
                action0[index] = -1
            if freq_temp < 0:
                action0[index] = 0
        # sorted_sepas_priority = dict(sorted(sepas_priority.items(), key=sorted_key))
        
        # count = 1
        # for k,v in sorted_sepas_priority.items():
        #     action[1, self.sepa_list.index(k)] = count
        #     count += 1
        # if self.scip_model.getDepth() == 0:
        #     max_rounds = self.scip_model.getParam(f'separating/maxroundsroot')
        # else:
        #     max_rounds = self.scip_model.getParam(f'separating/maxrounds')
        action = [action0, np.array([self.max_round])] # 1 means not stopping current sepa round

        if self.train_type == 'train':
            self.data['state'].append(self.contextAtStep.to_numpy_dict())
            # self.data['action'].append(action)
            self.data['action'].append(action)
            self.data['neg_reward'].append(neg_reward)
            # self.data['sepa_round'].append(self.scip_model.getNSepaRounds())
            self.data['sepa_round'].append(self.scip_model.getNSepaRounds())
            # assert self.sepa_round == self.scip_model.getNSepaRounds()
            self.data['node_depth'].append(self.scip_model.getDepth())
            self.data['current_nodes_idx'].append(self.scip_model.getNNodes())
            self.data['episode_idx'].append(self.episode_count)

        self.sepa_round += 1
        # self.execution_time +=  time.time() - execution_time_tmp

        return {'result': pyopt.SCIP_RESULT.DIDNOTFIND}

    def sepaexecsol(self, solution):
        # actual behaviour is implemented in method self.main
        return {'result': pyopt.SCIP_RESULT.DIDNOTRUN}
    
    def get_sepa_round(self):
        return self.sepa_round
    
    def get_data(self):
        return self.data
    
    def _get_lp_info(self):
        lp_info = {}
        lp_info['lp_solution_value'] = self.scip_model.getLPObjVal() # 当前LP solution的objective value
        cols = self.scip_model.getLPColsData()
        col_solution_value = [col.getPrimsol() for col in cols if col.isIntegral()]
        lp_info['lp_solution_integer_var_value'] = [val for val in col_solution_value if val != 0.] 
        return lp_info
        # 返回primal solution中整数型非零variable的取值，整数型指的是binary, integer, implicit integer

    def get_lp_info(self):
        return self.lp_info
    
    def _get_reward_info(self):
        reward_info = {}

        # dual bound improvment
        if self.last_lp_solution_value is None:
            self.last_lp_solution_value = self.scip_model.getDualbound()
            reward_info['dual_bound_improv'] = -1*self.last_lp_solution_value
        else:
            cur_lp_solution_value = self.scip_model.getDualbound()
            reward_info['dual_bound_improv'] = -1*(cur_lp_solution_value - self.last_lp_solution_value)/(self.last_lp_solution_value+1e-6)
            self.last_lp_solution_value = cur_lp_solution_value

        # dual bound improvment
        reward_info['dual_bound'] = self.scip_model.getDualbound()

        # solving time
        if self.last_solving_time is None:
            self.last_solving_time = self.scip_model.getSolvingTime()
            reward_info['solving_time'] = self.last_solving_time
        else:
            cur_solving_time = self.scip_model.getSolvingTime()
            reward_info['solving_time'] = cur_solving_time - self.last_solving_time
            self.last_solving_time = cur_solving_time

        # neg_sepa_reward
        if self.last_neg_sepa_reward is None:
            self.last_neg_sepa_reward = self._getSepaNegReward()
            reward_info['sepa_neg_reward'] = self.last_neg_sepa_reward
        else:
            cur_neg_sepa_reward = self._getSepaNegReward()
            reward_info['sepa_neg_reward'] = cur_neg_sepa_reward - self.last_neg_sepa_reward
            self.last_neg_sepa_reward = cur_neg_sepa_reward

        return reward_info
    
    def free_problem(self):
        self.scip_model.freeProb()

    def free_history_states(self):
        pass
    def _getSepaNegReward(self):
        neg_sum = 0
        found_cuts_total_count = 0
        applied_cuts_total_count = 0
        sepa_num = self.scip_model.sepaGetNExecute()


        # for k,v in self.scip_model.sepaGetNCutsFound().items():
        #     found_cuts_total_count += v
        # for k,v in self.scip_model.sepaGetNCutsApplied().items():
        #     applied_cuts_total_count += v

        # applied_cuts_rate = applied_cuts_total_count / found_cuts_total_count
        # neg_sum += np.exp(2*(1 - applied_cuts_rate))

        for k,v in self.scip_model.sepaGetCutsAppliedRate().items():
            if k in SEPA_LIST:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means applied_cuts_num = 0, found_cuts_num > 0, representing a penalty
                neg_sum -= v
        
        for k,v in self.scip_model.sepaGetNDomredsFound().items():
            if k in SEPA_LIST:
                # if v > 0:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means domred_num = 0, representing a penalty
                neg_sum -= v

        for k,v in self.scip_model.sepaGetNCutoffs().items():
            if k in SEPA_LIST:
                # if v > 0:
                # neg_sum += np.exp(2*(1 - v)) # v=0 means cutoffs_num = 0, representing a penalty
                neg_sum -= v

        # neg_sum /= len(self.sepa_list)

        return neg_sum  

def sorted_key(item):
    key, value = item
    if value >= 0:
        return (2, value)  # 3. positive value in ascending order
    elif value < 0:
        return (1, -value)  # 2. negative value in descending order
    

class GetCutsAgent(pyopt.Cutsel):
    def __init__(
        self,
        scip_model,
        train_type
    ):
        super().__init__()
        self.scip_model = scip_model
        self.train_type = train_type
        self.data = {'state':[],'sepa_round':[],'node_depth':[],'current_nodes_idx':[]}
        self.cur_added_cuts = []
        self.lp_info = {
            "lp_solution_value": [],
            "lp_solution_integer_var_value": []
        }
        self.name = 'getSelectedCuts'
        self.desc = 'get cuts selected by all cut selectors'
        self.priority = 666666
    
    def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts, nselectedcuts):
        import ipdb
        ipdb.set_trace()
        self.cur_added_cuts = cuts[:nselectedcuts].extend(forcedcuts)
        if self.train_type == 'train':
            # below can be commented, only for check the consisitency
            self.contextAtStep = getUpdatedInputContext(
                self.scip_model, 
                self.cur_added_cuts,
                round_num=self.scip_model.getNSepaRounds(),
            )
            self.data['state'].append(self.contextAtStep)
            self.data['sepa_round'].append(self.scip_model.getNSepaRounds())
            # self.data['sepa_round'].append(self.sepa_round)
            self.data['node_depth'].append(self.scip_model.getDepth())
            self.data['current_nodes_idx'].append(self.scip_model.getNNodes())
        return {
            'cuts': cuts, # selected sorted cuts
            'nselectedcuts': nselectedcuts, # num of selected cuts
            'result': SCIP_RESULT.SUCCESS
        } 
    
    def _get_lp_info(self):
        lp_info = {}
        lp_info['lp_solution_value'] = self.scip_model.getLPObjVal()
        cols = self.scip_model.getLPColsData()
        col_solution_value = [col.getPrimsol() for col in cols if col.isIntegral()]
        lp_info['lp_solution_integer_var_value'] = [val for val in col_solution_value if val != 0.]

        return lp_info

    def get_data(self):
        return self.data

    def get_lp_info(self):
        return self.lp_info

    # def get_cuts_info(self):
    #     return self.cuts_info
        
    def free_problem(self):
        self.scip_model.freeProb()


class GetAddedCutsEvent(pyopt.Eventhdlr):
    def __init__(self, scip_model, train_type):
        super().__init__()
        self.scip_model = scip_model
        self.train_type = train_type
        self.calls = []
        self.cur_added_cuts = []
        self.data = {'state':[],'sepa_round':[],'node_depth':[],'current_nodes_idx':[]}
        self.name = 'getAddedCutsEvent'
        self.desc = 'get added cuts for each separation round'
        self.start = False

    def eventinit(self):
        self.calls.append('eventinit')
        self.model.catchEvent(pyopt.SCIP_EVENTTYPE.ROWADDEDLP, self)

    def eventexit(self):
        self.calls.append('eventexit')
        self.model.dropEvent(pyopt.SCIP_EVENTTYPE.ROWADDEDLP, self)

    def eventexec(self, event):
        if self.start == True:
            self.calls.append('eventexec')
            assert event.getType() == pyopt.SCIP_EVENTTYPE.ROWADDEDLP
            self.cur_added_cuts.append(event.getRow())
        # if self.train_type == 'train':
            # below can be commented, only for check the consisitency
            # self.contextAtStep = getUpdatedInputContext(
            #     self.scip_model, 
            #     self.cur_added_cuts,
            #     round_num=self.scip_model.getNSepaRounds(),
            # )
            # self.data['state'].append(self.contextAtStep)
            # self.data['sepa_round'].append(self.scip_model.getNSepaRounds())
            # self.data['sepa_round'].append(self.sepa_round)
            # self.data['node_depth'].append(self.scip_model.getDepth())
            # self.data['current_nodes_idx'].append(self.scip_model.getNNodes())
    
    def get_data(self):
        return self.data
    

class NodeFocusedEvent(pyopt.Eventhdlr):

    def __init__(self, scip_model, max_rounds):
        super().__init__()
        self.scip_model = scip_model
        self.max_rounds = max_rounds
        self.name = 'NodeFocusedEvent'
        self.desc = 'Catching the event of entering a new focused node, and reset the hyperparameter--separating/maxrounds'
    def eventinit(self):
        self.model.catchEvent(pyopt.SCIP_EVENTTYPE.NODEFOCUSED, self)

    def eventexit(self):
        self.model.dropEvent(pyopt.SCIP_EVENTTYPE.NODEFOCUSED, self)

    def eventexec(self, event):
        assert event.getType() == pyopt.SCIP_EVENTTYPE.NODEFOCUSED
        self.scip_model.setParam(f'separating/maxrounds', self.max_rounds)
        # print('node num: {}'.format(event.getNode().getNumber()))
        # print('node depth: {}'.format(event.getNode().getDepth()))
        # import ipdb
        # ipdb.set_trace()
        
        
        
    