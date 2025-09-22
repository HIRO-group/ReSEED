import pandas as pd

# key: task type, value: tuple where first element are object1/2 constraints,
# and the second element is a list of (actions, applicable object idx, required bool)

LOW_LEVEL_TASKS = {
    # 'open_X': {
    #     'obj_reqs': [None, ('openable',)],
    #     'possible_start_states': ('isToggled1', 'parentReceptaclesIn0', 'parentReceptaclesOn0'),
    #     'actions': [('OpenObject', 1, True)]
    # },
    # 'close_X': {
    #     'obj_reqs': [None, ('openable',)],
    #     'possible_start_states': ('isToggled1', 'isOpen1', 'parentReceptaclesIn0', 'parentReceptaclesOn0'),
    #     'actions': [('CloseObject', 1, True)]
    # },
    #['isWet', 'isCooked', 'isClean', 'isFilledWithLiquid', 'isOpen', 'isPickedUp', 'isSliced', 'isToggled']
    'put_X_on_Y': {
        # Start state: first tuple item is object requirements, followed by the start state of these
        'obj_reqs': [('pickupable',), ('pickupable',), ('pickupable',), ('receptacleOn',)],
        'possible_start_states': ('isWet0', 'isWet1', 'isWet3', 'isFilledWithLiquid0', 'isFilledWithLiquid1', 'isFilledWithLiquid2', 'isClean0', 'isClean1', 'isClean3', 'objectTemperature0', 'objectTemperature1', 'objectTemperature2', 'objectTemperature3', 'isOpen2', 'isSliced0', 'isSliced1', 'isToggled2', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1', 'parentReceptaclesOnIn2'),
        'actions': [('PickupObject', None, True), ('PutObject', None, True), ('PickupObject', None, False), ('PutObject', None, False)]
    },
    'put_X_in_Y': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('CoffeeMachine',), ('Oven', 'Fridge')],
        'possible_start_states': ('isWet0', 'isWet1', 'isWet2', 'isFilledWithLiquid0', 'isFilledWithLiquid1', 'isFilledWithLiquid2', 'isClean0', 'objectTemperature0', 'isClean1', 'objectTemperature1', 'isToggled2'),
        'actions': [('OpenObject', 3, False), ('PickupObject', None, True), ('PutObject', (None, 3), True), ('CloseObject', 3, True)]#, ('PickupObject', None, True)]
    },
    'heat_X': {
        'obj_reqs': [('!toggleable', 'pickupable',), ('pickupable', '!toggleable'), ('Toaster',), ('Oven',)],
        'possible_start_states': ('isSliced0', 'isSliced1', 'isOpen3!', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1'),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, None), True), ('CloseObject', 3, True), ('ToggleObjectOn', None, True), ('ToggleObjectOff', None, True)]
    },
    # # 'cool_X': {
    # #     'obj_reqs': [('pickupable',), None, ('CoffeeMachine',), ('Fridge',)],
    # #     'possible_start_states': ('isWet0', 'isCooked0', 'isToggled2', 'objectTemperature2'),
    # #     'actions': [('OpenObject', 3, True), ('PickupObject', 0, True), ('PutObject', (0, 3), True), ('CloseObject', 3, True)]
    # # },
    'brew_X': {
        'obj_reqs': [None, ('Kettle',), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': ('isFilledWithLiquid0', 'isFilledWithLiquid1!', 'isWet1', 'objectTemperature0', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1'),
        'actions': [('ToggleObjectOn', 1, True), ('ToggleObjectOff', 1, True), ('PickupObject', 1, True), ('PourFromObject', (1, None), True)]
    },
    'fill_X': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('Sink', 'Bathtub', 'Shower', 'CoffeeMachine'), ('receptacleOn',)],
        'possible_start_states': ('isClean0', 'isClean1', 'isToggled2', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1',),
        'actions': [('PickupObject', None, True), ('PutObject', (None, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', None, False)]
    },
    'clean_X': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': ('isWet0', 'isWet1', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1'),
        'actions': [('PickupObject', None, True), ('PutObject', (None, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', None, False)]
    },
    'slice_X': {
        'obj_reqs': [None, ('Knife', 'Spoon'), None, ('receptacleOn',)],
        'possible_start_states': ('isCooked0', 'isCooked2', 'isToggled0', 'isToggled2', 'parentReceptaclesOn0', 'parentReceptaclesOn1', 'parentReceptaclesOn2'),
        'actions': [('PickupObject', 1, True), ('SliceObject', None, True), ('PutObject', None, True), ('PickupObject', None, False), ('PutObject', None, False)]
    },
    'pour_X_onin_Y': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': ('isFilledWithLiquid0!', 'isFilledWithLiquid1!', 'isClean0', 'isClean1', 'isToggled2', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1'),
        'actions': [('ToggleObjectOff', 2, True),('PickupObject', None, True), ('PourFromObject', None, True), ('PutObject', None, False)]
    },
    'wipe_X_dry': {
        'obj_reqs': [('pickupable', 'cleanable', 'wettable'), ('Towel', 'PaperTowel', 'Cloth', 'HandTowel'), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': ('isWet0!', 'isWet2', 'isFilledWithLiquid2', 'isClean0', 'isClean1', 'parentReceptaclesOnIn0', 'parentReceptaclesOnIn1', 'parentReceptaclesOnIn2'),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, 3), True), ('PickupObject', 1, True), ('WipeObject', (1, 0), True), ('PutObject', None, True)]
    },
    'wipe_X_clean': {
        'obj_reqs': [None, ('Towel', 'PaperTowel', 'Cloth', 'HandTowel'), ('Sink', 'Bathtub', 'Shower'), ('cleanable', 'receptacleOn',)],
        'possible_start_states': ('isWet0', 'isWet1!', 'isFilledWithLiquid0', 'isClean0', 'isClean1', 'isClean2', 'parentReceptaclesOnIn1!'),
        'actions': [('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 1, True), ('WipeObject', (1, 3), True), ('PutObject', None, True)]
    },
    # 'wait': {
    #     'obj_reqs': [None, None, None, ('Fridge', 'Freezer', 'Oven', 'Microwave', 'Toaster')],
    #     'possible_start_states': ('isWet0', 'isWet1', 'isWet2', 'objectTemperature0', 'objectTemperature1', 'objectTemperature2'),
    #     'actions': [('Wait', None, True)]
    # }
}


HIGH_LEVEL_TASKS = {
    # combination of clean_X and wipe_dry_X
    'clean_and_dry_X': {
        'obj_reqs': [('pickupable', 'cleanable', 'wettable'), ('Towel', 'PaperTowel', 'Cloth', 'HandTowel'), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 0, True), ('PutObject', (0, 3), True), ('PickupObject', 1, True), ('WipeObject', (1, 0), True), ('PutObject', None, True)]
    },
    # combination of fill_X and wipe_clean_X
    'clean_large_X': {
        'obj_reqs': [None, ('Towel', 'PaperTowel', 'Cloth', 'HandTowel'), ('Sink', 'Bathtub', 'Shower'), ('cleanable', 'receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 1, True), ('PutObject', (1, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 1, True), ('WipeObject', (1, 3), True), ('PutObject', None, True)]#, ('Wait', None, False)]
    },
    # combination of fill_X and pour_X_onin_Y
    'water_plants_using_X': {
        'obj_reqs': [('pickupable',), ('HousePlant',), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 0, True), ('PourFromObject', (0, 1), True), ('PutObject', None, True)]
    },
    # Combine fill_X and put_X_in_Y
    'make_iced_coffee_in_X' : {
        'obj_reqs': [('pickupable', 'fillable'), None, ('CoffeeMachine',), ('Fridge',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('OpenObject', 3, True), ('PickupObject', 0, True), ('PutObject', (0, 3), True), ('CloseObject', 3, True)]#, ('Wait', None, False)]
    },
    # Combine fill_X, put_X_on_Y, and brew_X
    'brew_tea_in_X': {
        'obj_reqs': [None, ('Kettle',), ('Sink', 'Bathtub', 'Shower'), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 1, True), ('PutObject', (1, 2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 1, True), ('PutObject', (1, 3), True), ('ToggleObjectOn', 1, True), ('ToggleObjectOff', 1, True), ('PickupObject', 1, True), ('PourFromObject', (1, 0), True)]#, ('PutObject', None, True)]
    },
    # Combine put_X_on_Y and put_X_on_Y
    'stack_3': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('pickupable',), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 1, True), ('PutObject', (1, None), True), ('PickupObject', 2, True), ('PutObject', (2, None), True), ('PickupObject', 0, True), ('PutObject', (0, None), True)]
    },
    'stack_4': {
        'obj_reqs': [('pickupable',), ('pickupable',), ('pickupable',), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 0, True), ('PutObject', (0, None), True), ('PickupObject', 1, True), ('PutObject', (1, None), True), ('PickupObject', 2, True), ('PutObject', (2, None), True), ('PickupObject', 0, True), ('PutObject', (0, None), True)]
    },

    # 'fry_X': {
    #     'obj_reqs': [('pickupable',), ('Stove',)],
    #     'possible_start_states': (),
    #     'actions': [('ToggleObjectOn', 1, True), ('PickupObject', 0, True), ('PutObject', (0, 1), True), ('ToggleObjectOff', 1, False)]
    # },
    # combination of put_X_in_Y and heat_X
    'cook_X': {
        'obj_reqs': [('pickupable', 'cookable'), None, None, ('Oven',)],
        'possible_start_states': (),
        'actions': [('OpenObject', 3, True), ('PickupObject', 0, True), ('PutObject', (0,3), True), ('CloseObject', 3, True), ('ToggleObjectOn', 3, True), ('ToggleObjectOff', 3, True)]#, ('OpenObject', 2, True), ('PickupObject', 0, True), ('PutObject', (0,3), True), ('CloseObject', 2, True)]#, ('Wait', None, False)]
    },
    # combination of slice_X and heat_X
    'toast_X': {
        'obj_reqs': [('pickupable',), ('Knife', 'Spoon'), ('Toaster',), ('receptacleOn',)],
        'possible_start_states': (),
        'actions': [('PickupObject', 1, True), ('SliceObject', 0, True), ('PutObject', (1,3), True), ('PickupObject', 0, True), ('PutObject', (0,2), True), ('ToggleObjectOn', 2, True), ('ToggleObjectOff', 2, True), ('PickupObject', 0, True), ('PutObject', None, True)]#, ('Wait', None, False)]
    },
    'cook_and_remove_X': {
        'obj_reqs': [('pickupable', 'cookable'), None, None, ('Oven',)],
        'possible_start_states': (),
        'actions': [('OpenObject', 3, True), ('PickupObject', 0, True), ('PutObject', (0,3), True), ('CloseObject', 3, True), ('ToggleObjectOn', 3, True), ('ToggleObjectOff', 3, True), ('OpenObject', 2, True), ('PickupObject', 0, True), ('PutObject', (0,3), True), ('CloseObject', 2, True)]#, ('Wait', None, False)]
    },
}

def get_high_level_task_lengths():
    lengths = {}
    for task in HIGH_LEVEL_TASKS:
        lengths[task] = f'length+{len(HIGH_LEVEL_TASKS[task]["actions"]) - 5}'
    return lengths


NUM_OBJECTS = 4

THOR_OBJECT_TYPES = pd.read_csv('text_traj_datasets/house_dataset/house_objects.csv')['ObjectType'].tolist()
THOR_OBJECT_TYPE_TO_IND = {t: i for i, t in enumerate(['__background__'] + THOR_OBJECT_TYPES)}
THOR_OBJECT_TYPE_TO_IND['Robot'] = len(THOR_OBJECT_TYPE_TO_IND)
THOR_OBJECT_TYPE_TO_IND['None'] = len(THOR_OBJECT_TYPE_TO_IND)

AFFORDANCES = ['wettable', 'canChangeTemp', 'fillable', 'cookable', 'cleanable', 'sliceable', 'toggleable', 'openable', 'pickupable', 'receptacleOn', 'receptacleIn']

# name, default value, arity
# for receptacleOn/In, NUM_OBJECTS + 3 to indicate either which other object, the floor, the robot, or none (if its on something its not in anything)
STATE_FEATS = [
    ('ObjectName', None, len(THOR_OBJECT_TYPE_TO_IND)),
    ('isWet', False, 2),
    ('isCooked', False, 2),
    ('isClean', False, 2),
    ('isFilledWithLiquid', False, 2),
    ('isOpen', False, 2),
    ('isPickedUp', False, 2),
    ('isSliced', False, 2),
    ('isToggled', False, 2),
    ('objectTemperature', 1, 3),  # 0 is cold, 1 is room temp, 2 is hot
    ('mass_change', 1, 3), # 0 is decrease, 1 is no change, 2 is increase
    # ('size_change', 1, 3), # 0 is decrease, 1 is no change, 2 is increase
    ('parentReceptaclesOn', None, NUM_OBJECTS + 3),
    ('parentReceptaclesIn', None, NUM_OBJECTS + 3),
] #+ [(aff, False, 2) for aff in AFFORDANCES]

FEATS_TO_USE = [f[0] for f in STATE_FEATS]


FEAT_TO_IDX = {}
idx = 0
for i in ['0', '1', '2', '3']:
    for k in FEATS_TO_USE:
        FEAT_TO_IDX[k + i] = idx
        idx += 1
IDX_TO_FEAT = {v: k for k, v in FEAT_TO_IDX.items() }

ACTIONS = ['CloseObject', 'OpenObject', 'DirtyObject', 'PourFromObject', 'MoveTo', 'PickupObject',
           'PutObject', 'SliceObject', 'DropObject', 'ThrowObject10', 'ThrowObject100', 'ThrowObject1000',
           'ToggleObjectOff', 'ToggleObjectOn', 'Wait', 'WipeObject'] #

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}

# Used for ParentReceptacleOn/In in addition to 0,1,2,3 which represent the other objects
FLOOR_IDX = 4
ROBOT_IDX = 5
NONE_IDX = 6

AFFORDANCE_VALIDITY = {'wettable': 'isWet', 'fillable': 'isFilledWithLiquid',
                       'cookable': 'isCooked', 'cleanable': 'isClean', 'openable': 'isOpen', 'pickupable': 'isPickedUp',
                       'sliceable': 'isSliced', 'toggleable': 'isToggled', }
FEATURE_VALIDITY = {v: k for k, v in AFFORDANCE_VALIDITY.items()}
ALWAYS_VALID = ['objectTemperature', 'mass', 'size', 'distance', 'parentReceptacles', 'receptacleObjectIds']