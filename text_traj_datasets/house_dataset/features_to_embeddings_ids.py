import numpy as np
from text_traj_datasets.house_dataset.constants import (STATE_FEATS, FEATS_TO_USE, FEAT_TO_IDX, 
                                                         THOR_OBJECT_TYPE_TO_IND, ACTION_TO_IDX, NUM_OBJECTS,
                                                         AFFORDANCE_VALIDITY, ALWAYS_VALID)


def features_to_embedding_ids(states, actions, one_hot_per_feature=False):
    # state structure. Given:
    #   state 0 object 0 features (s0o0f0 ... s0o0fN),
    #   state 0 object 1 features (s0o1f0 ... s0o1fN),
    #   action (a0),
    #   state 1 object 0 features (s1o0f0 ... s1o0fN),
    #   state 1 object 1 features (s1o1f0 ... s1o1fN),
    # each sxoxfx is an id
    # since we can deterministically order features
    #
    # traj_emb_ids: [ s0o0f0, ..., s0o0fN, s0o1f0, ..., s0o1fN,     a0,   a1,    a2, s1o0f0, ..., s1o0fN, s1o1f0, ..., s1o1fN]

    # if include action is false, only return states
    object_dim = sum([f[2] for f in STATE_FEATS]) if one_hot_per_feature else len(FEATS_TO_USE)
    
    # 4 for each object (2 random objects, table, and floor)
    processed_states = []
    
    for si, s in enumerate(states):
        # Create a matrix of shape (num_objects, object_dim)
        processed_state = np.zeros((NUM_OBJECTS, object_dim), dtype=float)
        for oi in range(NUM_OBJECTS):
            dim_idx = 0
            for feat_name, _, arity in STATE_FEATS:
                if feat_name not in FEATS_TO_USE:
                    continue
                if one_hot_per_feature:
                    feat = s[FEAT_TO_IDX[feat_name + str(oi)]]
                    feat_idx = THOR_OBJECT_TYPE_TO_IND[feat] if isinstance(feat, str) else int(feat)
                    assert feat_idx < arity
                    processed_state[oi, dim_idx + feat_idx] = 1
                    dim_idx += arity
                else:
                    feat = s[FEAT_TO_IDX[feat_name + str(oi)]]
                    feat_idx = THOR_OBJECT_TYPE_TO_IND[feat] if isinstance(feat, str) else int(feat)
                    assert feat_idx < arity
                    processed_state[oi, dim_idx] = feat_idx
                    dim_idx += 1
        
        processed_states.append(processed_state)

    processed_actions = [ACTION_TO_IDX[a[0]] * 25 + (a[1] or 4) * 5 + (a[2] or 4) for a in actions]
    return processed_states, processed_actions

def get_object_valid_affordances(features):
    valid_affordances = []
    for k in ALWAYS_VALID:
        valid_affordances.append(k + '0')
        valid_affordances.append(k + '1')
    for k in features:
        obj_idx = '0' if '0' in k else '1'
        base_k = k.strip('01')
        if base_k in AFFORDANCE_VALIDITY and features[k]:
            valid_affordances.append(AFFORDANCE_VALIDITY[base_k] + obj_idx)
    return valid_affordances

def feature_dict_to_feature_tuple(features):
    feat_list = []
    for i in ['0', '1', '2', '3']:
        for f in FEATS_TO_USE:
            feat_list.append(features[f+i])
    return tuple(feat_list)
