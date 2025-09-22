import copy
import itertools
import numpy as np

from text_traj_datasets.house_dataset.features_to_embeddings_ids import feature_dict_to_feature_tuple
from text_traj_datasets.house_dataset.constants import (HIGH_LEVEL_TASKS, LOW_LEVEL_TASKS, FLOOR_IDX, NONE_IDX, 
                                                         ROBOT_IDX, NUM_OBJECTS, STATE_FEATS, AFFORDANCES,
                                                         FEATURE_VALIDITY) 


def get_arities():
    arity_groups, total_arity = [], 0
    current_arity = None
    group_size = 0
    # Over 4 objects
    for i in range(NUM_OBJECTS):
        for name_i, _, arity_i, in STATE_FEATS:
            if arity_i != current_arity or i != curr_object_idx:
                if current_arity is not None:
                    arity_groups.append( (group_size, current_arity) )
                current_arity, curr_object_idx = arity_i, i
                group_size = 0

            group_size += 1
            total_arity += arity_i

    arity_groups.append((group_size, current_arity))
    return arity_groups, total_arity

def create_samples(affordance_object_map, affordance_df, create_eval_samples=False):
    hl_sample = {}
    max_actions = 0
    affordance_df = affordance_df.set_index('ObjectType').transpose()
    df_aff_order = affordance_df.index.tolist()

    tasks_to_use = HIGH_LEVEL_TASKS if create_eval_samples else LOW_LEVEL_TASKS

    # For each high level task
    for task in tasks_to_use:
        hl_sample[task] = []
        # For every sequence of the high level actions
        # 1. Select possible objects
        objs_reqs = tasks_to_use[task]['obj_reqs']
        action_order = tasks_to_use[task]['actions']
        objs = []
        for i in range(NUM_OBJECTS):
            if objs_reqs[i] is None:
                objs.append(affordance_object_map['all'])
            else:
                reqs = []
                aff_based = False

                for req in objs_reqs[i]:
                    if req[0] == '!':
                        aff_based = True
                        reqs.append(affordance_object_map['all'] - affordance_object_map[req[1:]])
                    # Object must have specific affordance
                    elif req in affordance_object_map:
                        aff_based = True
                        reqs.append(affordance_object_map[req])
                    # Must be a specific object
                    else:
                        reqs.append(req)
                if aff_based:
                    # Last object must be a size 5 object and cant be receptacleIn  
                    if i == 3:
                        reqs.append(affordance_object_map['size5'] - affordance_object_map['receptacleIn'])
                    objs.append(set.intersection(*reqs))
                else:
                    objs.append(reqs)

        # Use itertools to create all permutations
        all_object_permutations = list(itertools.product(*objs))

        print(f"Created {len(all_object_permutations)} permutations")
        
        # Limit the number of permutations if there are too many
        max_permutations = 10000  # Adjust this value as needed
        # if task in ['clean_X', 'fill_X']:
        #     max_permutations = 15000
        if len(all_object_permutations) > max_permutations:
            # Randomly sample from permutations
            all_object_permutations_idx = np.random.choice(
                list(range(len(all_object_permutations))), 
                size=max_permutations, 
                replace=False
            ).tolist()

            all_object_permutations = [all_object_permutations[i] for i in all_object_permutations_idx]

        print(f"Truncated to {len(all_object_permutations)} permutations")
        
        # For every pair of actions
        for obj_perm_idx, (obj1, obj2, obj3, obj4) in enumerate(all_object_permutations):
            # print(f'Permutation {obj_perm_idx}/{len(all_object_permutations)}')

            # No duplicate objects
            if obj1 in [obj2, obj3, obj4] or obj2 in [obj3, obj4] or obj3 in [obj4]:
                continue
            # 2. Create start state (pre_features) and make sure they are fully populated

            # Checks to ensure all affordances and features are set
            # affordance_checklist = {k: False for k in AFFORDANCES}
            feat_checklist = {k[0]: False for k in STATE_FEATS}

            # Set affordances based on values in affordance_df
            pre_features = {'ObjectName0': obj1, 'ObjectName1': obj2, 'ObjectName2': obj3, 'ObjectName3': obj4}
            for i, obj in enumerate([obj1, obj2, obj3, obj4]):
                for j, (index, value) in enumerate(affordance_df[obj].items()):
                    pre_features[f'{df_aff_order[j]}{i}'] = value
                    # if df_aff_order[j] in affordance_checklist:
                    #     affordance_checklist[df_aff_order[j]] = True
                    if df_aff_order[j] in feat_checklist:
                        feat_checklist[df_aff_order[j]] = True
                    # else:
                    #     raise ValueError(f'Unknown Affordance: {df_aff_order[j]}')

            # Objects start on the floor if they are very big, otherwise they start on the table
            obj4_idx = 3
            pre_features[f'parentReceptaclesOn0'] = obj4_idx if pre_features[f'size0'] < 5 else FLOOR_IDX
            pre_features[f'parentReceptaclesOn1'] = obj4_idx if pre_features[f'size1'] < 5 else FLOOR_IDX
            pre_features[f'parentReceptaclesOn2'] = obj4_idx if pre_features[f'size2'] < 5 else FLOOR_IDX
            pre_features[f'parentReceptaclesOn3'] = FLOOR_IDX
            pre_features[f'parentReceptaclesIn0'] = NONE_IDX
            pre_features[f'parentReceptaclesIn1'] = NONE_IDX
            pre_features[f'parentReceptaclesIn2'] = NONE_IDX
            pre_features[f'parentReceptaclesIn3'] = NONE_IDX

            # Set features based on default values in STATE_FEATS
            for feat, default_val, arity in STATE_FEATS:
                # Skip affordances, since they were already set up above
                if feat in AFFORDANCES:
                    continue
                if feat_checklist[feat]:
                    continue
                if feat in ['parentReceptaclesOn', 'parentReceptaclesIn', 'ObjectName']:
                    feat_checklist[feat] = True
                    continue
                else:
                    for i in range(NUM_OBJECTS):
                        pre_features[f'{feat}{i}'] = default_val
                feat_checklist[feat] = True

            # for k, v in affordance_checklist.items():
            #     if not v:
            #         print(f'AFF {k} NOT SET')
            for k, v in feat_checklist.items():
                if not v:
                    print(f'FEAT {k} NOT SET')

            # Create all possible start states based on task requirements
            default_start_state = feature_dict_to_feature_tuple(pre_features)
            start_features = []
            variable_features = tasks_to_use[task]['possible_start_states']

            max_variations = 10 if len(variable_features) > 2 else 1

            for variation_idx in range(max_variations):
                if len(variable_features) == 0:
                    start_features.append(copy.deepcopy(pre_features))
                    continue

                # Separate required features (ending with "!") from optional ones
                required_features = []
                optional_features = []
                for feat in variable_features:
                    if feat.endswith("!"):
                        # Remove the "!" from required feature names for processing
                        required_features.append(feat[:-1])
                    else:
                        optional_features.append(feat)
                
                # Randomly select some optional features
                num_optional_variations = np.random.randint(0, min(3, len(optional_features)))
                optional_variations = np.random.choice(optional_features, 
                                                      num_optional_variations, 
                                                      replace=False).tolist() if optional_features else []
                                
                # Combine required and optional features
                start_state_variations = required_features + optional_variations

                # Apply each start state function to get variations
                new_start_features = copy.deepcopy(pre_features)
                for feat in start_state_variations:
                    object_idx = int(feat[-1])
                    if feat[:-1] in ['isWet', 'isCooked', 'isClean', 'isFilledWithLiquid', 'isOpen', 'isPickedUp', 'isSliced', 'isToggled']:
                        # start with flipped binary value
                        if pre_features[FEATURE_VALIDITY[feat[:-1]] + str(object_idx)]:
                            new_start_features[feat] = True
                            if feat[:-1] == 'isOpen':
                                new_start_features[f'size{object_idx}'] += 1
                                new_start_features[f'size_change{object_idx}'] = 2
                                if pre_features[f'ObjectName{object_idx}'] == 'Microwave':
                                    new_start_features[f'isToggled{object_idx}'] = False
                            if feat[:-1] == 'isFilledWithLiquid':
                                new_start_features[f'mass{object_idx}'] += 1
                                new_start_features[f'mass_change{object_idx}'] = 2
                                if np.random.rand() < 0.5:
                                    new_start_features[f'isWet{object_idx}'] = True
                            if feat[:-1] == 'isSliced':
                                new_start_features[f'size{object_idx}'] = 1
                                # new_start_features[f'mass{object_idx}'] -= 1
                                new_start_features[f'size_change{object_idx}'] = 0
                                # new_start_features[f'mass_change{object_idx}'] = 0
                            if feat[:-1] == 'isPickedUp':
                                new_start_features[f'distance{object_idx}'] = 1
                                new_start_features[f'parentReceptaclesOn{object_idx}'] = ROBOT_IDX

                            if feat[:-1] == 'isToggled':
                                if pre_features[f'ObjectName{object_idx}'] in ['Stove', 'Microwave', 'Oven', 'Toaster', 'CoffeeMachine', 'Kettle']:
                                    new_start_features[f'objectTemperature{object_idx}'] = 2
                                    if pre_features[f'ObjectName{object_idx}'] == 'Microwave':
                                        new_start_features[f'isOpen{object_idx}'] = False
                    elif feat[:-1] == 'objectTemperature':
                        # randomly start hot or cold
                        new_start_features[feat] = 0 if np.random.rand() < 0.5 else 2
                        if new_start_features[feat] == 2 and pre_features[f'cookable{object_idx}']:
                            new_start_features[f'isCooked{object_idx}'] = True

                    elif feat[:-1] == 'parentReceptaclesOnIn':
                        # randomly start on table or other object (if possible) or sink (if not possible or with 10% chance)
                        receptacle_on_options = []
                        receptacle_in_options = []
                        for other_obj_idx in range(NUM_OBJECTS):
                            if other_obj_idx == object_idx or pre_features['size' + str(object_idx)] < pre_features['size' + str(other_obj_idx)]:
                                continue
                            if pre_features['receptacleOn' + str(other_obj_idx)]:
                                receptacle_on_options.append(other_obj_idx)
                            if pre_features['receptacleIn' + str(other_obj_idx)]:
                                if pre_features['ObjectName' + str(other_obj_idx)] == 'Toaster' and pre_features['size' + str(object_idx)] != 1:
                                    continue
                                receptacle_in_options.append(other_obj_idx)

                        # no options
                        if len(receptacle_on_options) == 0 and len(receptacle_in_options) == 0:
                            continue
                        # both options
                        if len(receptacle_on_options) > 0 and len(receptacle_in_options) > 0:
                            new_on_recp = np.random.rand() < 0.5
                        # only on options
                        elif len(receptacle_on_options) > 0:
                            new_on_recp = True
                        # only in options
                        else:
                            new_on_recp = False

                        if new_on_recp:
                            receptacle_on_idx = int(np.random.choice(receptacle_on_options))
                            new_start_features['parentReceptaclesOn' + str(object_idx)] = receptacle_on_idx
                            new_start_features['parentReceptaclesIn' + str(object_idx)] = NONE_IDX
                        else: # new in receptacle
                            receptacle_in_idx = int(np.random.choice(receptacle_in_options))
                            new_start_features['parentReceptaclesOn' + str(object_idx)] = NONE_IDX
                            new_start_features['parentReceptaclesIn' + str(object_idx)] = receptacle_in_idx
                            if new_start_features[f'ObjectName{new_start_features["parentReceptaclesIn" + str(object_idx)]}'] == 'Fridge':
                                new_start_features[f'objectTemperature{object_idx}'] = 0
                            elif (new_start_features[f'ObjectName{new_start_features["parentReceptaclesIn" + str(object_idx)]}'] in ['Oven', 'Microwave']
                                  and pre_features[f'isToggled{receptacle_in_idx}']):
                                new_start_features[f'objectTemperature{object_idx}'] = 2
                            
                start_features.append(new_start_features)

            # 3. For each start state, create a tree of possible trajectories
            for start_feat in start_features:
                # Given the start state and action order (some of which are optional), create a tree of possible trajectories
                num_optional_actions = len([1 for _, _, required in action_order if not required])
                possible_paths = list(itertools.product([True, False], repeat=num_optional_actions))

                max_optional_paths = 4
                np.random.shuffle(possible_paths)

                # For every possible path when there are optional actions
                for path in possible_paths[:max_optional_paths]:
                    opi = 0
                    curr_features = copy.deepcopy(start_feat)

                    next_trajs = [([curr_features], [])]
                    # states_traj = [[curr_features]]
                    # actions_traj = [[]]
                    for action_name, action_obj, required in action_order:
                        # Skip optional actions if they are not in this path
                        if not required:
                            if not path[opi]:
                                opi += 1
                                continue
                            opi += 1

                        trajs = next_trajs
                        next_trajs = []

                        for i, traj in enumerate(trajs):
                            traj_s, traj_a = traj
                            curr_features = traj_s[-1]

                            # Get all possible detailed actions given the current state
                            possible_actions = get_valid_action(curr_features)
                            possible_next_actions = []
                            for p_action, idx_obj_1, idx_obj_2 in possible_actions:
                                # Only add detailed action if it matches the next action type of the high level task
                                if p_action == action_name:
                                    if action_obj is None:
                                        possible_next_actions.append((p_action, idx_obj_1, idx_obj_2))
                                    elif isinstance(action_obj, int):
                                        if action_obj == idx_obj_1:
                                            possible_next_actions.append((p_action, idx_obj_1, idx_obj_2))
                                    # it's a tuple
                                    elif (action_obj[0] == idx_obj_1 or action_obj[0] == None) and \
                                            (action_obj[1] == idx_obj_2 or action_obj[1] == None):
                                        possible_next_actions.append((p_action, idx_obj_1, idx_obj_2))

                            # If no possible actions, treat as a no-op and keep current trajectory
                            if len(possible_next_actions) == 0:
                                # print(obj1, obj2, actions, action_name, high_level_task)
                                next_trajs.append(copy.deepcopy(traj))
                                continue

                            # Apply a randomly selected action from the possible actions
                            # Select a random action from the list of possible actions
                            random_idx = np.random.randint(0, len(possible_next_actions))
                            next_action = possible_next_actions[random_idx]
                            curr_features = transition_function(curr_features, next_action)
                            next_trajs.append((traj_s + [curr_features], traj_a + [next_action]))

                    # Store created trajectories
                    for i in range(len(next_trajs)):
                        states = [feature_dict_to_feature_tuple(s) for s in next_trajs[i][0]]
                        actions = next_trajs[i][1]

                        # for i, feat in enumerate(STATE_FEATS):
                        #     if states[0][i] != states[-1][i]:
                        #         print('--->', feat[0], ':', states[0][i], '->', states[-1][i])
                        #     else:
                        #         print(feat[0], ':', states[-1][i], '->', states[-1][i])

                        if len(actions) > max_actions:
                            max_actions = len(actions)
                        hl_sample[task].append( ((obj1, obj2, obj3, obj4), default_start_state, states, actions) )

        print({k: len(v) for k, v in hl_sample.items()})
        np.random.shuffle(hl_sample[task])
    return hl_sample, max_actions


def get_valid_action(pre_features):
    valid_actions = []
    for i in range(NUM_OBJECTS):
        if pre_features[f'isOpen{i}'] and not pre_features[f'isPickedUp0'] and not pre_features[f'isPickedUp1']:
            valid_actions.append( ('CloseObject', i, None) )
        if not pre_features[f'isOpen{i}'] and pre_features[f'openable{i}'] and not pre_features[f'isPickedUp0'] and not pre_features[f'isPickedUp1']:
            valid_actions.append( ('OpenObject', i, None) )

        # if pre_features[f'isPickedUp{i}'] and pre_features[f'ObjectName{i}'] in ['Towel', 'PaperTowel', 'Cloth', 'HandTowel']:
        for j in range(NUM_OBJECTS):
            if j != i:
                valid_actions.append( ('WipeObject', i, j) )

        if pre_features[f'fillable{i}'] and pre_features[f'isPickedUp{i}']:
            for j in range(NUM_OBJECTS):
                if j != i:
                    valid_actions.append( ('PourFromObject', i, j) )

        # if pre_features[f'distance{i}'] > 2:
        #     valid_actions.append( ('MoveTo', i, None) )
            
        if not pre_features[f'isSliced{i}']:# and pre_features['isPickedUp1'] and pre_features['ObjectName1'] == 'Knife'):
            valid_actions.append( ('SliceObject', i, None) )
        # Must be pickupable, cannot be holding something currently, must be the right distance away
        # can't be in a closed container
        # in_recp = pre_features[f'parentReceptaclesIn{i}']
        # in_recp_opts = {ROBOT_IDX: None, **{pre_features[f'ObjectName{j}']: j for j in range(NUM_OBJECTS) if j != i}}
        # if in_recp is not None and in_recp not in in_recp_opts:
        #     print(in_recp, in_recp_opts)
        #     print(pre_features)
        #     raise ValueError('Invalid receptacle')
        in_recp_idx = pre_features[f'parentReceptaclesIn{i}'] #None if in_recp is None else in_recp_opts[in_recp]

        # pickupable, not holding anything, not in a closed container
        if (pre_features[f'pickupable{i}'] and
            not pre_features[f'isPickedUp0'] and not pre_features[f'isPickedUp1'] and not pre_features[f'isPickedUp2'] and
            not (in_recp_idx < 4 and pre_features[f'openable{in_recp_idx}'] and not pre_features[f'isOpen{in_recp_idx}'])):
            valid_actions.append( ('PickupObject', i, None) )

        if pre_features[f'isPickedUp{i}']:
            # assert pre_features[f'distance{i}'] == 1
            # If the another object can have something on it,
            # or it can contain something in it and can either only be in it (e.g. bathtub) or the object is open (e.g. drawer)
            for j in range(NUM_OBJECTS):
                # Cant place an object on itself
                if j == i:
                    continue
                # Can't put an object on top of another object that is on top of it
                if pre_features[f'parentReceptaclesOn{j}'] == i or pre_features[f'parentReceptaclesIn{j}'] == i:
                    continue
                if (pre_features[f'receptacleOn{j}'] or
                    (pre_features[f'receptacleIn{j}'] and
                    (not pre_features[f'receptacleOn{j}'] or pre_features[f'isOpen{j}']))):
                    valid_actions.append(('PutObject', i, j))

        if pre_features[f'toggleable{i}'] and pre_features[f'isToggled{i}']:
            valid_actions.append( ('ToggleObjectOff', i, None) )
        if pre_features[f'toggleable{i}'] and not pre_features[f'isToggled{i}']:
            valid_actions.append( ('ToggleObjectOn', i, None) )

    return valid_actions

def transition_function(pre_features, action):
    action_name, action_obj1_idx, action_obj2_idx = action
    action_obj1, action_obj2 = f'ObjectName{action_obj1_idx}', f'ObjectName{action_obj2_idx}'

    post_features = copy.deepcopy(pre_features)

    # Turning on the toaster/microwave/kettle/stove should always increase the temp of itself and the other object
    # and cook the other object it if it is cookable
    if action_name == 'ToggleObjectOn':
        if pre_features[action_obj1] == 'Microwave' and pre_features[f'isOpen{action_obj1_idx}']:
            # Can't turn on an open microwave
            pass
        else:
            post_features[f'isToggled{action_obj1_idx}'] = True
            # Toggle heat
            if pre_features[action_obj1] in ['Toaster', 'Microwave', 'Kettle', 'Stove', 'Oven', 'CoffeeMachine']:
                for i in range(NUM_OBJECTS):
                    if i == action_obj1_idx:
                        continue
                    if ((pre_features[f'parentReceptaclesOn{i}'] == action_obj1_idx and 
                         pre_features[action_obj1] in ['Stove'])
                        or
                        (pre_features[f'parentReceptaclesIn{i}'] == action_obj1_idx and
                         pre_features[action_obj1] in ['Toaster', 'Microwave', 'Oven', 'CoffeeMachine'])):

                        post_features[f'objectTemperature{i}'] = 2
                        if pre_features[f'cookable{i}']:
                            post_features[f'isCooked{i}'] = True
                        
                        # Coffee machine is a special case of toggling water and heat
                        if pre_features[action_obj1] == 'CoffeeMachine':
                            if pre_features[f'cleanable{i}']:
                                post_features[f'isClean{i}'] = False
                            if pre_features[f'fillable{i}']:
                                post_features[f'isFilledWithLiquid{i}'] = True
                                post_features[f'mass{i}'] += 1
                                post_features[f'mass_change{i}'] = 2
                            else:
                                post_features[f'isWet{i}'] = True


                if pre_features[action_obj1] != 'Microwave':
                    post_features[f'objectTemperature{action_obj1_idx}'] = 2

            # Toggle water
            if pre_features[action_obj1] in ['Bathtub', 'Shower', 'Sink']:
                for i in range(NUM_OBJECTS):
                    if i == action_obj1_idx:
                        continue
                    if pre_features[f'parentReceptaclesIn{i}'] == action_obj1_idx:
                        post_features[f'isWet{i}'] = True
                        if pre_features[f'cleanable{i}']:
                            post_features[f'isClean{i}'] = True

                        if pre_features[f'fillable{i}']:
                            post_features[f'isFilledWithLiquid{i}'] = True
                            post_features[f'mass{i}'] += 1
                            post_features[f'mass_change{i}'] = 2                             

    elif action_name == 'ToggleObjectOff':
        post_features[f'isToggled{action_obj1_idx}'] = False

    # When slicing an object, if the other object is cleanable, make it dirty
    elif action_name == 'SliceObject':
        # You cannot a slice an object if it is being held or is on nothing
        if pre_features[f"parentReceptaclesOn{action_obj1_idx}"] in [ROBOT_IDX, NONE_IDX]:
            pass

        holding_knife = False
        for i in range(NUM_OBJECTS):
            if pre_features[f'isPickedUp{i}'] and pre_features[f'ObjectName{i}'] == 'Knife':
                holding_knife = True
                break
        # Can't slice an object if a knife is not being held
        if not holding_knife:
            pass
        
        # You can only slice an egg if it is cooked
        elif pre_features[action_obj1] == 'Egg':
            if pre_features[f'sliceable{action_obj1_idx}'] and pre_features[f'isCooked{action_obj1_idx}']:
                post_features[f'isSliced{action_obj1_idx}'] = True
                post_features[f'size{action_obj1_idx}'] = 1
                # post_features[f'mass{action_obj1_idx}'] -= 1
                post_features[f'size_change{action_obj1_idx}'] = 0
                # post_features[f'mass_change{action_obj1_idx}'] = 0

        elif pre_features[f'sliceable{action_obj1_idx}']:
            post_features[f'isSliced{action_obj1_idx}'] = True
            post_features[f'size{action_obj1_idx}'] = 1
            # post_features[f'mass{action_obj1_idx}'] -= 1
            post_features[f'size_change{action_obj1_idx}'] = 0
            # post_features[f'mass_change{action_obj1_idx}'] = 0

    # Opening door increases total size
    elif action_name == 'OpenObject':
        post_features[f'isOpen{action_obj1_idx}'] = True
        post_features[f'size{action_obj1_idx}'] += 1
        post_features[f'size_change{action_obj1_idx}'] = 2
        if pre_features[action_obj1] == 'microwave':
            post_features[f'isToggled{action_obj1_idx}'] = False

    elif action_name == 'CloseObject':
        post_features[f'isOpen{action_obj1_idx}'] = False
        post_features[f'size{action_obj1_idx}'] -= 1
        post_features[f'size_change{action_obj1_idx}'] = 1 # back to default
    elif action_name == 'DirtyObject':
        if pre_features[f'cleanable{action_obj1_idx}']:
            post_features[f'isClean{action_obj1_idx}'] = False

    elif action_name == 'PourFromObject':
        if pre_features[f'isFilledWithLiquid{action_obj1_idx}']:
            post_features[f'isFilledWithLiquid{action_obj1_idx}'] = False
            post_features[f'mass{action_obj1_idx}'] -= 1
            post_features[f'mass_change{action_obj1_idx}'] = 1 # back to default

            assert action_obj2_idx is not None
            if pre_features[f'ObjectName{action_obj2_idx}'] in ['Sink', 'Bathtub', 'Shower']:
                pass
            elif pre_features[f'fillable{action_obj2_idx}']:
                post_features[f'isFilledWithLiquid{action_obj2_idx}'] = True
                post_features[f'mass{action_obj2_idx}'] += 1
                post_features[f'mass_change{action_obj2_idx}'] = 2 
            else:
                # Make action_obj2 wet
                post_features[f'isWet{action_obj2_idx}'] = True
                
                # Also make the parent receptacle wet or filled
                parent_idx = pre_features[f'parentReceptaclesOn{action_obj2_idx}'] or pre_features[f'parentReceptaclesIn{action_obj2_idx}']
                if parent_idx < NUM_OBJECTS and pre_features[f'fillable{parent_idx}']:
                    post_features[f'isFilledWithLiquid{parent_idx}'] = True
                else:
                    post_features[f'isWet{parent_idx}'] = True

            post_features[f'objectTemperature{action_obj2_idx}'] = pre_features[f'objectTemperature{action_obj1_idx}']
            if post_features[f'objectTemperature{action_obj2_idx}'] == 2 and pre_features[f'cookable{action_obj2_idx}']:
                post_features[f'isCooked{action_obj2_idx}'] = True

    elif action_name == 'WipeObject':
        # Can't wipe an object if a cloth is not being held
        holding_cloth = False
        for i in range(NUM_OBJECTS):
            if pre_features[f'isPickedUp{i}'] and pre_features[f'ObjectName{i}'] in ['Towel', 'PaperTowel', 'Cloth', 'HandTowel']:
                holding_cloth = True
                break
        if not holding_cloth:
            pass

        # If the other object is dirty, make the cloth dirty
        if not pre_features[f'isClean{action_obj2_idx}']:
            post_features[f'isClean{action_obj1_idx}'] = False

        # if the cloth is wet, make the object clean
        if pre_features[f'isWet{action_obj1_idx}']:                
            post_features[f'isClean{action_obj2_idx}'] = True
        # otherwise (cloth is dry), if the other object is wet, make it dry (but make the cloth wet)
        elif pre_features[f'isWet{action_obj2_idx}']:
            post_features[f'isWet{action_obj2_idx}'] = False
            post_features[f'isWet{action_obj1_idx}'] = True

    elif action_name == 'PickupObject':
        post_features[f'parentReceptaclesOn{action_obj1_idx}'] = ROBOT_IDX
        post_features[f'parentReceptaclesIn{action_obj1_idx}'] = NONE_IDX
        post_features[f'isPickedUp{action_obj1_idx}'] = True
        # post_features[f'distance{action_obj1_idx}'] = 1

    elif action_name == 'PutObject':
        new_container_name = pre_features[action_obj2]
        post_features[f'isPickedUp{action_obj1_idx}'] = False
        # post_features[f'distance{action_obj1_idx}'] = 2
        # To go into obj2, the obj2 must allow things inside and obj1 must be smaller than obj2
        # Additionally it either has to be open or not openable
        # And if its a toaster, the size must be 1
        if ( (pre_features[f'receptacleIn{action_obj2_idx}'] and pre_features[f'size{action_obj1_idx}'] < pre_features[f'size{action_obj2_idx}']) and
              (not pre_features[f'openable{action_obj2_idx}'] or pre_features[f'isOpen{action_obj2_idx}']) and
              (pre_features[f'ObjectName{action_obj2_idx}'] != 'Toaster' or pre_features[f'size{action_obj1_idx}'] == 1)
            ):
            post_features[f'parentReceptaclesIn{action_obj1_idx}'] = action_obj2_idx
            post_features[f'parentReceptaclesOn{action_obj1_idx}'] = NONE_IDX
            if new_container_name == 'Fridge':
                post_features[f'objectTemperature{action_obj1_idx}'] = 0
            if new_container_name in ['Oven', 'Toaster'] and pre_features[f'isToggled{action_obj2_idx}']:
                post_features[f'objectTemperature{action_obj1_idx}'] = 2
                if pre_features[f'cookable{action_obj1_idx}']:
                    post_features[f'isCooked{action_obj1_idx}'] = True

        # Otherwise if obj2 allows object on it, the put it on it
        elif pre_features[f'receptacleOn{action_obj2_idx}']:
            post_features[f'parentReceptaclesOn{action_obj1_idx}'] = action_obj2_idx
            post_features[f'parentReceptaclesIn{action_obj1_idx}'] = NONE_IDX
            if new_container_name == 'Stove' and pre_features[f'isToggled{action_obj2_idx}']:
                post_features[f'objectTemperature{action_obj1_idx}'] = 2
                if pre_features[f'cookable{action_obj1_idx}']:
                    post_features[f'isCooked{action_obj1_idx}'] = True
        # Otherwise put it on obj2 parent receptacle
        else:
            post_features[f'parentReceptaclesOn{action_obj1_idx}'] = pre_features[f'parentReceptaclesOn{action_obj2_idx}']
            post_features[f'parentReceptaclesIn{action_obj1_idx}'] = pre_features[f'parentReceptaclesIn{action_obj2_idx}']


    # elif action_name == 'MoveTo':
    #     post_features[f'distance{action_obj1_idx}'] = 2

    # elif action_name == 'Wait':
    #     for i in range(NUM_OBJECTS):
    #         #Objects return to room temp unless in fridge or oven
    #         if not (pre_features[f'parentReceptaclesIn{i}'] in ['Fridge', 'Oven']):
    #             post_features[f'objectTemperature{action_obj1_idx}'] = 1
    #         # Objects on timers turn off
    #         if pre_features[f'ObjectName{i}'] in ['Kettle', 'CoffeeMachine', 'Microwave', 'Toaster']:
    #             post_features[f'isToggled{i}'] = False
            
    #         post_features[f'isWet{i}'] = False
    return post_features

