import numpy as np
from pathlib import Path
import argparse
import os 
import math 
import time

import pyscipopt as pyopt
from pyscipopt import SCIP_RESULT
import multiprocessing as mp

import sys
sys.path.insert(0, os.getcwd())
from separators import SEPA_LIST

SELCUTS = [1, 6, 3, 0, 11, 10]

class RandomFreqSepaSelAgent(pyopt.Sepa):
    def __init__(self, scip_model):
        super().__init__()
        self.scip_model = scip_model
        self.sepa_list = SEPA_LIST
    def sepaexeclp(self):
        '''choose frequency configs from {0,1}^M, M=len(sepa_list), using default priority configuration'''
        freqs = np.random.randint(2, size=len(self.sepa_list))

        for index in range(len(self.sepa_list)):
            on_or_off = 10 if freqs[index] == 1 else -1
            self.scip_model.setParam(f'separating/{self.sepa_list[index]}/freq', on_or_off)
        
        return {'result': pyopt.SCIP_RESULT.DIDNOTFIND}

    def sepaexecsol(self, solution):
        # actual behaviour is implemented in method self.main
        return {'result': pyopt.SCIP_RESULT.DIDNOTRUN}

class RandomPrioritySepaSelAgent(pyopt.Sepa):
    def __init__(self, scip_model):
        super().__init__()
        self.scip_model = scip_model
        self.default_sepa_priority = self.scip_model.sepaGetPriority()
        self.sepa_list = SEPA_LIST
    def sepaexeclp(self):
        '''choose frequency configs from {0,1}^M, M=len(sepa_list), using default priority configuration'''
        
        # signs = np.random.choice([-1,1], size=len(self.sepa_list))
        priorities = np.random.permutation(np.arange(1, len(self.sepa_list)+1))
        # priorities = priorities * signs

        for index in range(len(self.sepa_list)):
            sign = 1 if self.default_sepa_priority[self.sepa_list[index]] >= 0 else -1
            self.scip_model.setParam(f'separating/{self.sepa_list[index]}/priority', priorities[index]*sign)
        
        return {'result': pyopt.SCIP_RESULT.DIDNOTFIND}

    def sepaexecsol(self, solution):
        # actual behaviour is implemented in method self.main
        return {'result': pyopt.SCIP_RESULT.DIDNOTRUN}

def generate_samples(return_queue, instance_path, instance_files, scip_time_limit, seed, max_cuts_root,sepasel_rule,sel_cuts_num,maxnselectedcuts,max_rounds_root):
    pid_num = os.getpid()
    stats={
        "solving_time": [],
        "ntotal_nodes": [],
        "primal_dual_gap": [],
        "primaldualintegral": [],
        "instance_name": [],
        "separator_priority":[],
        "separator_freq":[],
        "separator_cutoffs":[],
        "separator_domreds":[],
        "separator_appliedcuts":[],
        "separator_foundcuts":[],
        "separator_num":[]
    }

    for f_name in instance_files:
        instance_file_name = os.path.join(instance_path, f_name)
        print(f"pid: {pid_num}, instance_files: {f_name}")
        m = pyopt.Model()
        m.setIntParam('display/verblevel', 0)
        m.readProblem(instance_file_name)
        init_scip_params(m, seed=seed,max_cuts_root=max_cuts_root,maxnselectedcuts=maxnselectedcuts,max_rounds_root=max_rounds_root)
        m.setRealParam('limits/time', scip_time_limit)
        m.setIntParam('timing/clocktype', 2)

        print('Using sepasel_rule {}'.format(sepasel_rule))
        if sepasel_rule == 'default':
            pass    
        elif sepasel_rule == 'nosepa':
            args.max_rounds_root=0
            m.setParam('separating/maxrounds', 0) 
            m.setParam('separating/maxroundsroot', 0)     
        elif sepasel_rule == 'RandomFreq':
            sepasel = RandomFreqSepaSelAgent(m)
            m.includeSepa(
                sepa=sepasel,
                name="random sepa freq", desc="random separator configurations for frequency",
                priority=2000000,
                freq=0
            )
        elif sepasel_rule == 'RandomPriority':
            sepasel = RandomPrioritySepaSelAgent(m)
            m.includeSepa(
                sepa=sepasel,
                name="random sepa priority", desc="random separator configurations for priority",
                priority=2000000,
                freq=0
            )
        else:
            raise ValueError(f"unknown sepasel_rule: {sepasel_rule}")
            
        m.optimize()
        # get statstics
        stats['solving_time'].append(m.getSolvingTime()) 
        stats['ntotal_nodes'].append(m.getNTotalNodes())
        stats['primal_dual_gap'].append(m.getGap())
        stats['primaldualintegral'].append(m.getPrimalDualIntegral())
        stats['instance_name'].append(f_name)
        stats['separator_priority'].append(m.sepaGetPriority())
        stats['separator_freq'].append(m.sepaGetFreq())
        stats['separator_cutoffs'].append(m.sepaGetNCutoffs())
        stats['separator_domreds'].append(m.sepaGetNDomredsFound())
        stats['separator_appliedcuts'].append(m.sepaGetNCutsApplied())
        stats['separator_foundcuts'].append(m.sepaGetNCutsFound())
        stats['separator_num'].append(m.sepaGetNExecute())
        m.freeProb()
    return_queue.put(stats)

def generate_samples_single(instance_path, instance_files, scip_time_limit, seed, max_cuts_root,sepasel_rule,sel_cuts_num,maxnselectedcuts,max_rounds_root):
    pid_num = os.getpid()
    stats={
        "solving_time": [],
        "ntotal_nodes": [],
        "primal_dual_gap": [],
        "primaldualintegral": [],
        "instance_name": [],
        "separator_priority":[],
        "separator_freq":[],
        "separator_cutoffs":[],
        "separator_domreds":[],
        "separator_appliedcuts":[],
        "separator_foundcuts":[],
        "separator_num":[]
    }

    for f_name in instance_files:
        instance_file_name = os.path.join(instance_path, f_name)
        print(f"pid: {pid_num}, instance_files: {f_name}")
        m = pyopt.Model()
        m.setIntParam('display/verblevel', 0)
        m.readProblem(instance_file_name)
        init_scip_params(m, seed=seed,max_cuts_root=max_cuts_root,maxnselectedcuts=maxnselectedcuts,max_rounds_root=max_rounds_root)
        m.setRealParam('limits/time', scip_time_limit)
        m.setIntParam('timing/clocktype', 2)

        print('Using sepasel_rule {}'.format(sepasel_rule))
        if sepasel_rule == 'default':
            pass    
        elif sepasel_rule == 'nosepa':
            args.max_rounds_root=0
            m.setParam('separating/maxrounds', 0) 
            m.setParam('separating/maxroundsroot', 0)     
        elif sepasel_rule == 'RandomFreq':
            sepasel = RandomFreqSepaSelAgent(m)
            m.includeSepa(
                sepa=sepasel,
                name="random sepa freq", desc="random separator configurations for frequency",
                priority=2000000,
                freq=0
            )
        elif sepasel_rule == 'RandomPriority':
            sepasel = RandomPrioritySepaSelAgent(m)
            m.includeSepa(
                sepa=sepasel,
                name="random sepa priority", desc="random separator configurations for priority",
                priority=2000000,
                freq=0
            )
        else:
            raise ValueError(f"unknown sepasel_rule: {sepasel_rule}")
        
        m.optimize()
        # get statstics
        stats['solving_time'].append(m.getSolvingTime()) 
        stats['ntotal_nodes'].append(m.getNTotalNodes())
        stats['primal_dual_gap'].append(m.getGap())
        stats['primaldualintegral'].append(m.getPrimalDualIntegral())
        stats['instance_name'].append(f_name)
        stats['separator_priority'].append(m.sepaGetPriority())
        stats['separator_freq'].append(m.sepaGetFreq())
        stats['separator_cutoffs'].append(m.sepaGetNCutoffs())
        stats['separator_domreds'].append(m.sepaGetNDomredsFound())
        stats['separator_appliedcuts'].append(m.sepaGetNCutsApplied())
        stats['separator_foundcuts'].append(m.sepaGetNCutsFound())
        stats['separator_num'].append(m.sepaGetNExecute())
        m.freeProb()
    return stats

def get_instance_f(data_instance_f_name):
    raw_data = np.load(data_instance_f_name, allow_pickle=True)
    f_name_list = [da[9:-27] for da in raw_data]
    return f_name_list

def set_scip_separator_params(scip, max_rounds_root=-1, max_rounds=-1, max_cuts_root=10000, max_cuts=100,
                              frequency=10, maxnselectedcuts=100):
    """
    Function for setting the separator params in SCIP. It goes through all separators, enables them at all points
    in the solving process,
    Args:
        scip: The SCIP Model object
        max_rounds_root: The max number of separation rounds that can be performed at the root node
        max_rounds: The max number of separation rounds that can be performed at any non-root node
        max_cuts_root: The max number of cuts that can be added per round in the root node
        max_cuts: The max number of cuts that can be added per node at any non-root node
        frequency: The separators will be called each time the tree hits a new multiple of this depth
    Returns:
        The SCIP Model with all the appropriate parameters now set
    """

    assert type(max_cuts) == int and type(max_rounds) == int
    assert type(max_cuts_root) == int and type(max_rounds_root) == int

    # First for the aggregation heuristic separator
    scip.setParam('separating/aggregation/freq', frequency)
    scip.setParam('separating/aggregation/maxrounds', max_rounds)
    scip.setParam('separating/aggregation/maxroundsroot', max_rounds_root)
    scip.setParam('separating/aggregation/maxsepacuts', max_cuts)
    scip.setParam('separating/aggregation/maxsepacutsroot', max_cuts_root)

    # Now the Chvatal-Gomory w/ MIP separator
    scip.setParam('separating/cgmip/freq', frequency)
    scip.setParam('separating/cgmip/maxrounds', max_rounds)
    scip.setParam('separating/cgmip/maxroundsroot', max_rounds_root)

    # The clique separator
    scip.setParam('separating/clique/freq', frequency)
    scip.setParam('separating/clique/maxsepacuts', max_cuts)

    # The close-cuts separator
    scip.setParam('separating/closecuts/freq', frequency)

    # The CMIR separator
    scip.setParam('separating/cmir/freq', frequency)

    # The Convex Projection separator
    scip.setParam('separating/convexproj/freq', frequency)
    scip.setParam('separating/convexproj/maxdepth', -1)

    # The disjunctive cut separator
    scip.setParam('separating/disjunctive/freq', frequency)
    scip.setParam('separating/disjunctive/maxrounds', max_rounds)
    scip.setParam('separating/disjunctive/maxroundsroot', max_rounds_root)
    scip.setParam('separating/disjunctive/maxinvcuts', max_cuts)
    scip.setParam('separating/disjunctive/maxinvcutsroot', max_cuts_root)
    scip.setParam('separating/disjunctive/maxdepth', -1)

    # The separator for edge-concave function
    scip.setParam('separating/eccuts/freq', frequency)
    scip.setParam('separating/eccuts/maxrounds', max_rounds)
    scip.setParam('separating/eccuts/maxroundsroot', max_rounds_root)
    scip.setParam('separating/eccuts/maxsepacuts', max_cuts)
    scip.setParam('separating/eccuts/maxsepacutsroot', max_cuts_root)
    scip.setParam('separating/eccuts/maxdepth', -1)

    # The flow cover cut separator
    scip.setParam('separating/flowcover/freq', frequency)

    # The gauge separator
    scip.setParam('separating/gauge/freq', frequency)

    # Gomory MIR cuts
    scip.setParam('separating/gomory/freq', frequency)
    scip.setParam('separating/gomory/maxrounds', max_rounds)
    scip.setParam('separating/gomory/maxroundsroot', max_rounds_root)
    scip.setParam('separating/gomory/maxsepacuts', max_cuts)
    scip.setParam('separating/gomory/maxsepacutsroot', max_cuts_root)

    # The implied bounds separator
    scip.setParam('separating/impliedbounds/freq', frequency)

    # The integer objective value separator
    scip.setParam('separating/intobj/freq', frequency)
    

    # The knapsack cover separator
    scip.setParam('separating/knapsackcover/freq', frequency)

    # The multi-commodity-flow network cut separator
    scip.setParam('separating/mcf/freq', frequency)
    scip.setParam('separating/mcf/maxsepacuts', max_cuts)
    scip.setParam('separating/mcf/maxsepacutsroot', max_cuts_root)

    # The odd cycle separator
    scip.setParam('separating/oddcycle/freq', frequency)
    scip.setParam('separating/oddcycle/maxrounds', max_rounds)
    scip.setParam('separating/oddcycle/maxroundsroot', max_rounds_root)
    scip.setParam('separating/oddcycle/maxsepacuts', max_cuts)
    scip.setParam('separating/oddcycle/maxsepacutsroot', max_cuts_root)

    # The rapid learning separator
    scip.setParam('separating/rapidlearning/freq', frequency)

    # The strong CG separator
    # scip.setParam('separating/strongcg/freq', frequency)
    # scip.setParam('separating/strongcg/maxrounds', max_rounds)
    # scip.setParam('separating/strongcg/maxroundsroot', max_rounds_root)
    # scip.setParam('separating/strongcg/maxsepacuts', max_cuts)
    # scip.setParam('separating/strongcg/maxsepacutsroot', max_cuts_root)

    # The zero-half separator
    scip.setParam('separating/zerohalf/freq', frequency)
    scip.setParam('separating/zerohalf/maxcutcands', max(max_cuts, max_cuts_root))
    scip.setParam('separating/zerohalf/maxrounds', max_rounds)
    scip.setParam('separating/zerohalf/maxroundsroot', max_rounds_root)
    scip.setParam('separating/zerohalf/maxsepacuts', max_cuts)
    scip.setParam('separating/zerohalf/maxsepacutsroot', max_cuts_root)

    # Now the general cut and round parameters
    scip.setParam("separating/maxroundsroot", max_rounds_root)
    # scip.setParam("separating/maxstallroundsroot", max_rounds_root)
    scip.setParam("separating/maxstallroundsroot", 10)
    scip.setParam("separating/maxcutsroot", maxnselectedcuts)

    scip.setParam("separating/maxrounds", max_rounds)
    scip.setParam("separating/maxstallrounds", 1)
    scip.setParam("separating/maxcuts", max_cuts)

def init_scip_params(model, seed, heuristics=True, presolving=True, separating=True, conflict=True, max_cuts_root=25,maxnselectedcuts=100,max_rounds_root=1):

    seed = seed % 2147483648  # SCIP seed range

    # set up randomization
    model.setBoolParam('randomization/permutevars', True)
    model.setIntParam('randomization/permutationseed', seed)
    model.setIntParam('randomization/randomseedshift', seed)

    # separators
    set_scip_separator_params(model, max_rounds_root, 1, max_cuts_root, 100, 10, maxnselectedcuts)

    # separation only at root node
    model.setIntParam('separating/maxrounds', 0)

    # no restart
    model.setIntParam('presolving/maxrestarts', 0)


    # if asked, disable presolving
    if not presolving:
        model.setIntParam('presolving/maxrounds', 0)
        model.setIntParam('presolving/maxrestarts', 0)

    # if asked, disable separating (cuts)
    if not separating:
        model.setIntParam('separating/maxroundsroot', 0)

    # if asked, disable conflict analysis (more cuts)
    if not conflict:
        model.setBoolParam('conflict/enable', False)

    # if asked, disable primal heuristics
    if not heuristics:
        model.setHeuristics(pyopt.SCIP_PARAMSETTING.OFF)

def process_and_log_results(raw_results, instance_type, out_dir, sepasel_rule, max_rounds_root,sel_cuts_num,seed):
    new_results = {}
    for key in raw_results[0].keys():
        new_results[key] = []
    for raw_result in raw_results:
        for key in raw_result.keys():
            new_results[key].extend(raw_result[key])
    mean_std_dict = {}
    for key in new_results:
        if key == 'instance_name' or (key.startswith('separator') and key != 'separator_num'):
            continue
        new_key_mean = key + '_mean'
        new_key_std = key + '_std'
        mean_std_dict[new_key_mean] = np.mean(new_results[key])
        mean_std_dict[new_key_std] = np.std(new_results[key])
        print(f"{key} mean: {mean_std_dict[new_key_mean]}, and std: {mean_std_dict[new_key_std]}")
    new_results.update(mean_std_dict)
    out_dir = out_dir + instance_type 
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    save_npy = f"{out_dir}/{sepasel_rule}_max_rounds_root_{max_rounds_root}_sel_cuts_num_{sel_cuts_num}_seed_{seed}.npy"
    np.save(save_npy, new_results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Heuristics Cut Selection")

    parser.add_argument("--instance_path", type=str, default="/datasets/learning_to_cut_via_rl/data_extractors/Instances/transformed_instances")
    parser.add_argument("--instance_type", type=str, default="load_balancing_test_300")
    # parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scip_time_limit", type=int, default=300) # 3 hours solving time
    parser.add_argument("--n_jobs", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default='./heuristics/heuristics_')
    parser.add_argument("--sepasel_rule", type=str, default='random') # ['random', 'default', 'all']
    parser.add_argument("--max_cuts_root", type=int, default=10000)
    parser.add_argument("--sel_cuts_num", type=float, default=0.5)
    parser.add_argument("--maxnselectedcuts", type=int, default=10000)
    parser.add_argument("--max_rounds_root", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--single_instance_file", type=str, default='all')
    parser.add_argument("--random_num", type=int, default=50)
    
    args = parser.parse_args()

    # f_name_list = get_instance_f(args.data_instance_f_name)
    random_seed = int(time.time())%4096

    if args.n_jobs > 1:
        f_name_list = os.listdir(args.instance_path)
        if args.sepasel_rule.startswith('Random'):
            print('random repeat {}'.format(args.random_num))
            f_name_list *= args.random_num
            
        # assert len(f_name_list) % args.n_jobs == 0
        file_num_each_worker = math.ceil(len(f_name_list) / args.n_jobs)

        return_queue = mp.SimpleQueue()
        processes = []
        # seed = args.seed
        # seed = 3207 
        # set seed
        np.random.seed(random_seed)

        for num in range(args.n_jobs):
            if num == args.n_jobs - 1:
                cur_f_list = f_name_list[num*file_num_each_worker:]
            else:
                cur_f_list = f_name_list[num*file_num_each_worker:(num+1)*file_num_each_worker]
            p = mp.Process(
                target=generate_samples,
                args=(return_queue,args.instance_path,cur_f_list,args.scip_time_limit,args.seed,args.max_cuts_root,args.sepasel_rule,args.sel_cuts_num,args.maxnselectedcuts,args.max_rounds_root)
            )
            p.start()
            processes.append(p)
        raw_results = [return_queue.get() for p in processes] # list of tuple
        for p in processes:
            p.join()
        
        if args.sepasel_rule.startswith('Random'):
            args.sepasel_rule += '_rand' + str(args.random_num)
        process_and_log_results(raw_results, args.instance_type, args.out_dir, args.sepasel_rule, args.max_rounds_root,args.sel_cuts_num, args.seed)

    else:
        np.random.seed(random_seed)
        print(f"random_seed: {random_seed}")
        if args.single_instance_file == 'all':
            instance_files = os.listdir(args.instance_path)
            if args.sepasel_rule.startswith('Random'):
                instance_files *= args.random_num
        else:
            instance_files = [args.single_instance_file]
        results = generate_samples_single(
            args.instance_path,
            instance_files,
            args.scip_time_limit,
            args.seed,
            args.max_cuts_root,
            args.sepasel_rule,
            args.sel_cuts_num,
            args.maxnselectedcuts,
            args.max_rounds_root
        )

        for key in results.keys():
            if key == 'instance_name' or (key.startswith('separator') and key != 'separator_num'):
                continue
            print(f"key: {key}, mean: {np.mean(results[key])}, std: {np.std(results[key])}")
        out_dir = args.out_dir + args.instance_type 
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
        if args.sepasel_rule.startswith('Random'):
            args.sepasel_rule += '_rand' + str(args.random_num)
        save_npy = f"{out_dir}/{args.sepasel_rule}_max_rounds_root_{args.max_rounds_root}_seed_{args.seed}.npy"
        np.save(save_npy, results)
    
    print('Done.')