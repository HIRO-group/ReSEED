import copy

import numpy as np
import pandas as pd
import regex as re
from num2words import num2words
from text_traj_datasets.house_dataset.constants import IDX_TO_FEAT, FEAT_TO_IDX, THOR_OBJECT_TYPES, FLOOR_IDX, ROBOT_IDX, NONE_IDX


ALL_OBJECTS = [re.sub(r"([A-Z])", r" \1", obj).strip(' ').lower() for obj in THOR_OBJECT_TYPES]
IS_VOWEL = lambda c: c in 'aeiou'
ON_OR_IN = lambda obj: 'in' if obj in ['bowl', 'box', 'cabinet', 'cup', 'drawer', 'dresser', 'fridge', 'garbage bag', 'garbage can', 'laundry hamper', 'microwave', 'mug', 'pan', 'pot', 'sink', 'sink basin', 'toaster', 'toilet', 'vacuum cleaner', 'vase', 'watering can', 'wine bottle', 'hand'] else 'on'


ACTIONS_TO_PHRASE = {
    'CloseObject': lambda obj1, obj2: f'closes the {obj1}',
    'DirtyObject': lambda obj1, obj2: f'dirties the {obj1}',
    'FixObject': lambda obj1, obj2: f'fixes the {obj1}',
    'CleanObject': lambda obj1, obj2: f'cleans the {obj1}',
    'PourFromObject': lambda obj1, obj2: f'empties out the contents of the {obj1}' + (f' into/onto the {obj2}' if obj2 else ''),
    'Done': lambda obj1, obj2: f'is finished',
    'JumpAhead': lambda obj1, obj2: f'jumps ahead of {obj1}',
    'LookDown': lambda obj1, obj2: f'looks down',
    'LookUp': lambda obj1, obj2: f'looks up',
    'MoveTo': lambda obj1, obj2: f'moves to the {obj1}',
    'MoveAhead': lambda obj1, obj2: f'moves forward',
    'MoveBack': lambda obj1, obj2: f'moves backward',
    'MoveLeft': lambda obj1, obj2: f'moves to the left',
    'MoveRight': lambda obj1, obj2: f'moves to the right',
    'OpenObject': lambda obj1, obj2: f'opens the {obj1}',
    'PickupObject': lambda obj1, obj2: f'picks up the {obj1}' + (f' from the {obj2}' if obj2 else ''),
    'PutObject': lambda obj1, obj2: f'places the {obj1} on/in the {obj2}',
    'RotateHand': lambda obj1, obj2: f'rotates hand',
    'RotateLeft': lambda obj1, obj2: f'rotates left',
    'RotateRight': lambda obj1, obj2: f'rotates right',
    'SliceObject': lambda obj1, obj2: f'slices the {obj1}',
    'WipeObject': lambda obj1, obj2: f'wipes the {obj2}',

    # Several different magnitudes
    'DropObject': lambda obj1, obj2: f'drops the {obj1}' + (f' on the {obj2}' if obj2 else ''),
    'ThrowObject10': lambda obj1, obj2: f'gently throws the {obj1}' + (f' at the {obj2}' if obj2 else ''),
    'ThrowObject100': lambda obj1, obj2: f'throws the {obj1}' + (f' at the {obj2}' if obj2 else ''),
    'ThrowObject1000': lambda obj1, obj2: f'forcefully throws the {obj1}' + (f' at the {obj2}' if obj2 else ''),
    'ToggleObjectOff': lambda obj1, obj2: f'turns off the {obj1}',
    'ToggleObjectOn': lambda obj1, obj2: f'turns on the {obj1}',# + (f' with {"an" if IS_VOWEL(obj2[0]) else "a"} {obj2} underneath' if obj2 else ''),
    # Awkward because sometimes its a pot
    'HeatUpPan': lambda obj1, obj2: f'heats up the pan' + (f' with {"an" if IS_VOWEL(obj2[0]) else "a"} {obj2} in it' if obj2 else ''),
    'Wait': lambda obj1, obj2: f'waits',
    # hack
}

ING_ENDINGS = {'closes the': 'closing the', 'dirties the': 'dirtying the', 'fixes the': 'fixing the',
               'cleans the': 'cleaning the', 'empties out': 'emptying out', 'opens the': 'opening the',
               'picks up': 'picking up', 'places the': 'placing the', 'slices the': 'slicing the',
               'drops the': 'dropping the', 'gently throws': 'gently throwing', 'throws the': 'throwing the',
               'forcefully throws': 'forcefully throwing', 'turns off': 'turning off', 'turns on': 'turning on',
               'moves to': 'moving to'
}


def get_rel_adj(value1, value2, options):
    if value1 > value2:
        return options[0]
    elif value2 > value1:
        return options[1]
    else:
        return options[2]

def location(obj, loc1, loc2, verbs):
    if loc1 is None and loc2 is None:
        raise ValueError
        # return None, None
    if loc2 is None:
        raise ValueError
        # return f'The {obj} {verbs[0]} the {loc1}', (-1,)
    elif loc1 is None:
        raise ValueError
        # return f'The {obj} {verbs[1]} the {loc2}', (-1,)
    else:
        loc1 = f'the {loc1}' if loc1 != 'nothing' else loc1
        loc2 = f'the {loc2}' if loc2 != 'nothing' else loc2
        return f'The {obj} {verbs[0]} {loc1} and {verbs[1]} {loc2}', (-1,)

# This is a dictionary where keys are affordances and values are s a lambda function that takes in the obj,
# features pre, and features post event and returns a string describing the change
FEATS_TO_PHRASE = {
    'objectTemperature': lambda obj, pre, post: get_rel_adj(pre, post,("cold", "hot", "unchanged")),
    'isWet': lambda obj, pre, post: 'wet' if post else 'dry',
    'isCooked': lambda obj, pre, post: 'cooked' if post else 'raw',
    'isClean': lambda obj, pre, post: 'clean' if post else 'dirty',
    'isFilledWithLiquid': lambda obj, pre, post: 'full of liquid' if post else 'empty',
    'isOpen': lambda obj, pre, post: 'open' if post else 'closed',
    'isPickedUp': lambda obj, pre, post: 'being held by the robot' if post else 'not being held', 
    'isSliced': lambda obj, pre, post: 'sliced' if post else 'whole',
    'isToggled': lambda obj, pre, post: 'toggled on' if post else 'toggled off', # Verify
    'isUsedUp': lambda obj, pre, post: 'used up' if post else 'use able', # Verify,
    'mass_change': lambda obj, pre, post: get_rel_adj(pre, post,("lighter", "heavier", "unchanged")),
    'size_change': lambda obj, pre, post: get_rel_adj(pre, post,("smaller", "bigger", "unchanged")),
    'distance': lambda obj, pre, post: get_rel_adj(pre, post,("closer to the robot", "further away from the robot", "unchanged")),
    'parentReceptaclesIn': lambda obj, pre, post: f'inside of the {post}',
    'parentReceptaclesOn': lambda obj, pre, post: f'on top of the {post}',
    'receptacleObjectIdsIn': lambda obj, pre, post: f'containing {"the " + post if post != "nothing" else post} inside it.',
    'receptacleObjectIdsOn': lambda obj, pre, post: f'has {"the " + post if post != "nothing" else post} on top of it',
}


FEATS_TO_PHRASE_SS = {
    'objectTemperature': lambda obj, pre, post: get_rel_adj(pre, post,("cold", "hot", "")),
    'isWet': lambda obj, pre, post: 'wet' if post else 'dry',
    'isCooked': lambda obj, pre, post: 'cooked' if post else 'raw',
    'isClean': lambda obj, pre, post: 'clean' if post else 'dirty',
    'isFilledWithLiquid': lambda obj, pre, post: 'full of liquid' if post else 'empty',
    'isOpen': lambda obj, pre, post: 'open' if post else 'closed',
    'isSliced': lambda obj, pre, post: 'sliced' if post else 'whole',
    'isToggled': lambda obj, pre, post: 'toggled on' if post else 'toggled off', # Verify
    'isUsedUp': lambda obj, pre, post: 'used up' if post else 'use able', # Verify,
    'mass_change': lambda obj, pre, post: get_rel_adj(pre, post,("light", "heavy", "unchanged")),
    'size_change': lambda obj, pre, post: get_rel_adj(pre, post,("small", "big", "unchanged")),
    'distance': lambda obj, pre, post: get_rel_adj(pre, post,("close", "far", "unchanged")),
    'isPickedUp': lambda obj, pre, post: 'being held by the robot' if post else 'not being held',
    'parentReceptaclesIn': lambda obj, pre, post: f'inside of the {post}',
    'parentReceptaclesOn': lambda obj, pre, post: f'on top of the {post}',
    'receptacleObjectIdsIn': lambda obj, pre, post: f'containing {"the " + post if post != "nothing" else post} inside it.',
    'receptacleObjectIdsOn': lambda obj, pre, post: f'has {"the " + post if post != "nothing" else post} on top of it',
}

def get_object_changes(pre_features, post_features):
    changed, unchanged = [], []
    assert len(pre_features) == len(post_features)
    for i in range(len(pre_features)):
        if pre_features[i] != post_features[i]:
            changed.append(i)
        else:
            unchanged.append(i)
    return changed, unchanged

def features_to_text(objects, states, actions, default_state=None, preface=False):
    objs = [re.sub(r"([A-Z])", r" \1", n).strip(' ').lower() for n in objects]
    # objs = [o if o != 'none' else None for o in objs]
    # object_materials = objects[2:]
    # base_objects = copy.deepcopy((objects))
    pre_features, post_features = states[0], states[-1]
    changed, unchanged = get_object_changes(default_state, post_features)

    obj1, obj2 = objs[:2]

    obj_descs = []
    for i, obj in enumerate([obj1, obj2]):
        desc = obj
        obj_descs.append(desc)

    action_phrases = []
    for action in actions:
        action_verb, action_obj1_idx, action_obj2_idx = action
        action_obj1 = objs[action_obj1_idx] if action_obj1_idx is not None else None
        action_obj2 = objs[action_obj2_idx] if action_obj2_idx is not None else None

        action_phrases.append(f'{ACTIONS_TO_PHRASE[action_verb](action_obj1, action_obj2)}')

    # if default_state is not None:
    init_changed, init_unchanged = get_object_changes(default_state, pre_features)
    init_state_phrase = get_changed_start_state(objs, default_state, pre_features, init_changed)
    # else:
    #     init_state_phrase = f'There is {"an" if IS_VOWEL(obj_descs[0][0]) else "a"} {obj_descs[0]},'
    #     init_state_phrase += f' and {"an" if IS_VOWEL(obj_descs[1][0]) else "a"} {obj_descs[1]}.' if obj_descs[1] != None else '.'

    # text_token_ids = f'{init_state_phrase} The robot {". Then the robot ".join(action_phrases)}.'
    final_state_phrase = get_final_state(objs, default_state, post_features, changed, preface=preface)

    action_phrases[0] = f' The robot {action_phrases[0]}.'
    for i in range(1, len(action_phrases)):
        action_phrases[i] = f' Then the robot {action_phrases[i]}.'

    return init_state_phrase, action_phrases, final_state_phrase


def get_final_state(objs, pre_features, post_features, changed, preface=False):
    changed_by_object = [[], [], [], []]
    obj_desc = ['', '', '', '']
    obj_changed = 0
    feats_changed = 0

    for f_idx in changed:
        feat_name = IDX_TO_FEAT[f_idx]
        obj_idx = int(feat_name[-1])#0 if '0' in feat_name else 1
        changed_by_object[obj_idx].append(f_idx)

    first_changed_obj = True
    for i in [0, 1, 2, 3]:
        if len(changed_by_object[i]) > 0:
            obj_changed += 1
            if first_changed_obj:
                obj_desc[i] += f' The {objs[i]} is now '
                first_changed_obj = False
            else:
                obj_desc[i] += f'. The {objs[i]} is now '
            only_phrase = True

            isPickedUpChanged = 'isPickedUp' in [IDX_TO_FEAT[f_idx].strip('0123') for f_idx in changed_by_object[i]]
            phrases = []

            for j, f_idx in enumerate(changed_by_object[i]):
                pre_feat, post_feat = [pre_features[f_idx], post_features[f_idx]]
                pre_feat, post_feat = [re.sub(r"([A-Z])", r" \1", o).strip(' ').lower() if isinstance(o, str) else o for o in [pre_feat, post_feat]]
                feat_name = IDX_TO_FEAT[f_idx]
                base_aff = feat_name.strip('0123')

                # only happens when opening or slicing, and is implied by the other features
                if base_aff == 'size_change':
                    continue

                if base_aff in ['parentReceptaclesOn', 'parentReceptaclesIn']:
                    if pre_feat < 4:
                        pre_feat = objs[pre_feat]
                    elif pre_feat == FLOOR_IDX:
                        pre_feat = 'floor'
                    elif pre_feat == ROBOT_IDX:
                        pre_feat = 'robot'
                    elif pre_feat == NONE_IDX:
                        pre_feat = 'None'

                    if post_feat < 4:
                        post_feat = objs[post_feat]
                    elif post_feat == FLOOR_IDX:
                        post_feat = 'floor'
                    elif post_feat == ROBOT_IDX:
                        post_feat = 'robot'
                    elif post_feat == NONE_IDX:
                        post_feat = 'None'

                    if post_feat == 'None' or (isPickedUpChanged and post_feat == 'robot'):
                        continue

                feats_changed += 1
                phrase = FEATS_TO_PHRASE[base_aff](objs[i], pre_feat, post_feat)
                phrases.append(phrase)
            if len(phrases) > 1:
                obj_desc[i] += ', '.join(phrases[:-1]) + f', and {phrases[-1]}'
            elif len(phrases) == 1:
                obj_desc[i] += phrases[0]
            else: # len(phrases) == 0
                print(pre_features)
                print(post_features)
                print(changed_by_object)
                print(f'Changed {IDX_TO_FEAT[changed_by_object[i][0]]} but no change in phrase for {objs[i]}')

    final_state = ''
    if preface:
        if obj_changed == 1:
            if feats_changed == 1:
                final_state += f' {num2words(obj_changed).capitalize()} object has changed, with a total of {num2words(feats_changed)} feature having changed.'
            else:
                final_state += f' {num2words(obj_changed).capitalize()} object has changed, with a total of {num2words(feats_changed)} features having changed.'
        else:
            final_state += f' {num2words(obj_changed).capitalize()} objects have changed, with a total of {num2words(feats_changed)} features having changed.'
    
    final_state += ''.join(obj_desc) + '.'
    if obj_changed == 0:
        final_state = ' All objects are unchanged.'

    return final_state

def add_article(obj):
    if obj[-1] == 's':
        return f'{obj}'
    else:
        return f'{"an" if IS_VOWEL(obj[0]) else "a"} {obj}'

def get_object_list_str(objs):
    start_state_desc = ''
    for i, obj in enumerate(objs):
        # first object
        if i == 0:
            start_state_desc += obj
        # last object
        elif i == len(objs) - 1:
            start_state_desc += f', and {obj}'
        # middle objects
        else:
            start_state_desc += f', {obj}'
    return start_state_desc

def get_changed_start_state(objs, pre_features, post_features, changed):
    changed_by_object = [[], [], [], []]
    obj_desc = ['', '', '', '']

    for f_idx in changed:
        feat_name = IDX_TO_FEAT[f_idx]
        obj_idx = int(feat_name[-1])  # 0 if '0' in feat_name else 1
        changed_by_object[obj_idx].append(f_idx)

    # Process individual object descriptions first
    for i in [0, 1, 2, 3]:
        obj_desc[i] = add_article(objs[i])
        isPickedUpChanged = 'isPickedUp' in [IDX_TO_FEAT[f_idx].strip('0123') for f_idx in changed_by_object[i]]
        is_features = []

        for j, f_idx in enumerate(changed_by_object[i]):
            pre_feat, post_feat = [pre_features[f_idx], post_features[f_idx]]
            pre_feat, post_feat = [re.sub(r"([A-Z])", r" \1", o).strip(' ').lower() if isinstance(o, str) else o for o in [pre_feat, post_feat]]
            feat_name = IDX_TO_FEAT[f_idx]
            base_aff = feat_name.strip('0123')

            # only happens when opening or slicing, and is implied by the other features
            if base_aff == 'size_change':
                continue

            if base_aff in ['parentReceptaclesOn', 'parentReceptaclesIn']:
                if pre_feat < 4:
                    pre_feat = objs[pre_feat]
                elif pre_feat == FLOOR_IDX:
                    pre_feat = 'floor'
                elif pre_feat == ROBOT_IDX:
                    pre_feat = 'robot'
                elif pre_feat == NONE_IDX:
                    pre_feat = 'None'

                if post_feat < 4:
                    post_feat = objs[post_feat]
                elif post_feat == FLOOR_IDX:
                    post_feat = 'floor'
                elif post_feat == ROBOT_IDX:
                    post_feat = 'robot'
                elif post_feat == NONE_IDX:
                    post_feat = 'None'

                if post_feat == 'None' or (isPickedUpChanged and post_feat == 'robot'):
                    continue

            phrase = FEATS_TO_PHRASE_SS[base_aff](objs[i], pre_feat, post_feat)

            if base_aff in ['distance']:
                continue
            if base_aff in ['parentReceptaclesOn', 'parentReceptaclesIn', 'receptacleObjectIdsOn',
                            'receptacleObjectIdsIn', 'isPickedUp']:
                obj_desc[i] = obj_desc[i] + ' ' + phrase
            elif base_aff in ['isWet', 'isCooked', 'isClean', 'isFilledWithLiquid', 'isOpen', 'isSliced', 'isToggled', 'isUsedUp', 'objectTemperature']:
                is_features.append(phrase)
            else:
                obj_desc[i] = phrase + ' ' + obj_desc[i]

        if len(is_features) > 0:
            is_feature_string = ' that is ' + (', '.join(is_features[:-1]) + f' and {is_features[-1]}' if len(is_features) > 1 else is_features[0])
            obj_desc[i] = obj_desc[i] + is_feature_string

    # Find which objects are on object 3
    # objects_on_table = []
    # objects_on_floor = []
    # object_held = None
    # for i in [0, 1, 2]:
    #     if post_features[FEAT_TO_IDX[f'parentReceptaclesOn{i}']] is None:
    #         continue
    #     if re.sub(r"([A-Z])", r" \1", post_features[FEAT_TO_IDX[f'parentReceptaclesOn{i}']]).strip(' ').lower() == objs[3]:
    #         objects_on_table.append(i)
    #     elif re.sub(r"([A-Z])", r" \1", post_features[FEAT_TO_IDX[f'parentReceptaclesOn{i}']]).strip(' ').lower() == 'robot':
    #         object_held = i
    #     else:
    #         objects_on_floor.append(i)

    # List starting objects in order
    start_state_desc = 'There is ' + get_object_list_str(obj_desc) + '.'

    # # First handle the object being held
    # if object_held is not None:
    #     start_state_desc += f'{add_article(obj_desc[object_held])}; and '

    # # Handle different configurations based on the objects on the table
    # if len(objects_on_table) == 0:
    #     # "There is a W, X, Y, and Z"
    #     if object_held is not None:
    #         obj_desc = [desc for desc in obj_desc if desc != obj_desc[object_held]]
    #     start_state_desc += get_object_list_str(obj_desc)
    # else:
    #     # Objects not on the table
    #     table_obj_desc = [obj_desc[i] for i in objects_on_table]
    #     floor_obj_desc = [obj_desc[i] for i in objects_on_floor]
        
    #     start_state_desc += get_object_list_str(table_obj_desc)
    #     # Add "on object 3"
    #     if obj_desc[3][-1] == 's':
    #         start_state_desc += f' on {obj_desc[3]}'
    #     else:
    #         start_state_desc += f' on {"an" if IS_VOWEL(obj_desc[3][0]) else "a"} {obj_desc[3]}'
        
    #     # Add remaining objects
    #     if floor_obj_desc:
    #         start_state_desc += '; and '
    #         start_state_desc += get_object_list_str(floor_obj_desc)
    return start_state_desc
