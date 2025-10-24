import numpy as np
from data import MyData
from utils import *
from separators import SEPA_LIST
from data import ROW_SCORE_DIM

def getUpdatedInputContext(model, cuts=None, round_num=0):
    rows = model.getLPRowsData()
    cols = model.getLPColsData()

    if type(cuts) != type(None):       
        cuts = [cut for cut in cuts if cut.isInLP()]  # remove cuts that are not in the current LP
        n_cuts = len(cuts)
        if n_cuts == 0:
            print('Warning: no cuts found in the separation round decision!')
        first_graph = False
    else:
        n_cuts = 0
        cuts=[]
        first_graph = True
    n_row = len(rows)
    n_cols = len(cols)

    # the model might not use all of this, in this case, we just create
    # mock inputs, so we don't have to rewrite the rest of the code.
    # this makes good sense, even though it is computationally stupid.

    cut_input_scores = computeInputScores(cuts, model)

    row_input_scores = computeInputScores(rows, model)


    row_features = computeRowFeatures(rows, model, round_num=round_num)
    col_features = computeColFeatures(cols, model, round_num=round_num)
    cut_features = computeRowFeatures(cuts, model, round_num=round_num)

    row_coefs = computeCoefs(rows, cols, model)

    # dictionary, int: tuple(list, list)
    # key is position of cut, then ixs, vals
    cut_coefs = computeCoefs(cuts, cols, model)


    sepa_features = computeSepaFeatures(model, round_num=round_num)

    raw_data = {
        'cut_input_scores.npy': cut_input_scores,
        'row_input_scores.npy': row_input_scores,
        'row_features.pkl': row_features,
        'col_features.pkl': col_features,
        'cut_features.pkl': cut_features,
        'row_coefs.pkl': row_coefs,
        'cut_coefs.pkl': cut_coefs,
        'sepa_features.pkl': sepa_features,
        'instance_features.npy': np.array(model.getLPDualDegeneracy())
    }

    # min_parall = MyData.get_minparallelism(instance_type)
    # maxnum_cutixs, maxnum_rowixs, maxnum_rowcolixs = MyData.get_maxnums(instance_type)
    processed_data =MyData.from_rawdata(raw_data, first_graph=first_graph)
    inp = MyData(*processed_data)
    inp.init_dim()
    return inp


CUT_IDENTIFIERS_TO_NUMS = {
    'cmir': 1,
    'flowcover': 2,
    'clique': 3,
    'dis': 4, #. ?
    'gom': 5,
    'implbd': 6,
    'mcf': 7,
    'oddcycle': 8,
    'scg': 9,
    'zerohalf': 10
}

SCIP_CUT_IDENTIFIERS_TO_NUMS = {value: index for index, value in enumerate(SEPA_LIST, start=1)}

def get_names(model):
    # we stick to the order of names this function returns
    row_names = []
    col_names = []
    cut_names = []

    for row in model.getLPRowsData():
        row_names.append(row.name)

    for col in model.getCols():
        col_names.append(col.name)

    for cut in model.getOptPoolCuts():
        cut_names.append(cut.name)

    return row_names, col_names, cut_names

def computeInputScores(cuts, model):
    score_funcs = [
        # model.getCutViolation,
        # model.getCutRelViolation,
        compute_normalized_violation_scores,
        model.getRowObjParallelism,
        model.getCutEfficacy,
        # model.getCutLPSolCutoffDistance，
        # model.getCutAdjustedDirectedCutoffDistance,
        # model.getCutSCIPScore,
        # model.getCutExpImprov,
        model.getCutSupport,
        model.getCutIntegralSupport
    ]
    assert len(score_funcs) == ROW_SCORE_DIM

    scores = np.empty((len(cuts), len(score_funcs)), dtype=np.float32)
    for i, cut in enumerate(cuts):
        for j, score_func in enumerate(score_funcs):
            scores[i, j] = score_func(cut)


    return scores

def computeLookaheadScores(cuts, model):

    lpobjval = model.getLPObjVal()
    scores = np.empty([len(cuts), 3])
    scores[:, 0] =  lpobjval

    for (i, cut) in enumerate(cuts):
        scores[i, 1] = model.getCutLookaheadScore(cut)
        scores[i, 2] = model.getCutLookaheadLPObjval(cut)

    return scores


def computeSepaFeatures(model, round_num=0):
    features = []
    for sepa_name, sepa_freq in SCIP_CUT_IDENTIFIERS_TO_NUMS.items():
        ft = model.getSepaFeatures(sepa_name)
        ft['round_num'] = round_num
        features.append(ft)
    return features


def computeRowFeatures(rows, model, round_num=0):
    features = []
    for row in rows:
        ft = model.getRowFeatures(row)
        ft['round_num'] = round_num
        features.append(ft)
    return features

def computeColFeatures(cols, model, round_num=0):
    features = []
    for col in cols:
        ft = model.getColFeatures(col)
        ft['round_num'] = round_num
        features.append(ft)
    return features


def computeCoefs(rows, cols, model):
    # hash col position for fast retrieval..
    col_dict = {}
    for j, col in enumerate(cols):
        colname = col.getVar().name
        assert not (colname in col_dict)
        col_dict[colname] = j

    coefs = {}
    for (i, row) in enumerate(rows):
        row_cols = row.getCols()
        row_js = [col_dict[col.getVar().name] for col in row_cols if col.getVar().name in col_dict]
        row_coefs = [val for val, col in zip(row.getVals(), row_cols) if col.getVar().name in col_dict]
        coefs[i] = (row_js, row_coefs)

    return coefs

