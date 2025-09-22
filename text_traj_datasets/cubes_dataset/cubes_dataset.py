import argparse
import copy
import gymnasium as gym
import json
import os.path

import itertools
import numpy as np
from pathlib import Path
from PIL import Image
import pickle
import torch as th
import typing as t

import logging

from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.constants import COLOR_TO_IDX
from minigrid.envs.blocks_env import ACTION_VERBS, ALL_COLORS, INT_TO_WORD

from text_traj_datasets.base_dataset import BaseDataset

IGNORE_INDEX = -100


class CUBESDataset(BaseDataset):
    def __init__(self, tokenizer, args, split='train', max_actions=5, obs_type='grid',
                 max_blocks=5, tile_size=16, force_create=False):
        """
        :param tokenizer:
        :param args:
        :param split:
        :param obs_type: One of 'simple', 'grid', or 'image'
        :param max_actions: Maximum number of actions to use in a trajectory
        """
        self.max_train_actions = max_actions
        self.max_eval_actions = max_actions * 2
        self.obs_type = obs_type
        self.max_blocks = max_blocks
        self.env_size = self.max_blocks + 2
        self.tile_size = tile_size
        if self.obs_type == 'image':
            self.state_shape = (3, self.tile_size * self.env_size, self.tile_size * self.env_size)
            self.state_dtype = float
        elif self.obs_type == 'grid_one_hot':
            self.state_shape = (self.env_size - 2, self.env_size - 2, len(ALL_COLORS) + 1)
            self.arity_groups, self.total_arity = [(np.prod(self.state_shape), 2)], np.prod(self.state_shape) * 2
            self.state_dtype = int
        elif self.obs_type == 'grid':
            self.state_shape = (self.env_size - 2, self.env_size - 2)
            # +1 for no block
            self.arity_groups, self.total_arity = [(np.prod(self.state_shape), len(ALL_COLORS) + 1)], np.prod(self.state_shape) * len(ALL_COLORS)
            self.state_dtype = int
        elif self.obs_type == 'simple':
            self.state_shape = (2)
            self.state_dtype = int
        else:
            self.state_shape, self.state_dtype = None, None


        # For eval (with some margin for error)
        self.max_labels_text_len = 40
        self.max_eval_input_text_len = 200
        # Longest training sequence (with some margin for error)
        self.max_train_text_len = 140

        self.eval_splits = ['test'] + [f'length+{i}' for i in range(1, self.max_train_actions + 1)]
        dataset_name = f'cubes_{self.obs_type}_{self.max_train_actions}actions'
        super().__init__(dataset_name, tokenizer, args, split=split, force_create=force_create)

        self.num_diff_actions = self.env_size ** 2
        self.masked_action_idx = self.num_diff_actions

        # Minus 2 because we remove walls on each side
        self.grid_size = (self.env_size - 2)

        for split in self.eval_splits:
            assert split in self.splits

        self.output_format = (
            f"The tallest stack is in column <column_number> and is <height> block(s) tall. It consists of the <list_of_blocks> blocks.\n\n"
            f"Where terms enclosed in <> should be replaced with the actual output values."
        )

    def unique_splits(self):
        return {k: 2000 for k in [f'length+{i}' for i in range(1, self.max_train_actions + 1)]}
    
    def get_partial_match_metric(self, pred, reference):
        """
        Each prediction/reference should consist of a sequence of sentences. 
        The first sentence describes the column containing the tallest stack and the number of blocks in it.
        The subsequent sentences describe the blocks in the stack in order.
        This function identifies the precision and recall of correctly predicted components in the prediction.

        For example
        prediction: The tallest stack is in column four and is four block(s) tall. It consists of the purple, yellow, green, and blue blocks. and
        reference:  The tallest stack is in column four and is five block(s) tall. It consists of the purple, blue, yellow, green, and red blocks. 

        In this case, the column is correctly identified as 4, but the height is incorrect.
        For the block order, 3/5 blocks are correctly identified in order (purple, yellow, green).
        Blue is predicted out of place, and red is missing.
        This would lead to a precision of 4/6 (column + 3/4 predicted blocks), and a recall of 4/7 (column + 3/5 actual blocks).
        """
        total_true_positives = 0
        total_predicted = 0 
        total_actual = 0

        # Split into sentences
        pred_sents = [s.strip() for s in pred.split('.') if s.strip()]
        ref_sents = [s.strip() for s in reference.split('.') if s.strip()]

        # First sentence contains column and height
        if len(pred_sents) > 1:
            pred_first = pred_sents[0].lower()
        else:
            pred_first = pred.lower()
            
        if len(ref_sents) > 1:
            ref_first = ref_sents[0].lower()
        else:
            ref_first = reference.lower()
            
        # Extract column number
        pred_col = None
        ref_col = None
        for word in ['one', 'two', 'three', 'four', 'five']:
            if f'column {word}' in pred_first:
                pred_col = word
            if f'column {word}' in ref_first:
                ref_col = word
        
        # Extract height
        pred_height = None
        ref_height = None
        for word in ['one', 'two', 'three', 'four', 'five']:
            if f'{word} block(s)' in pred_first:
                pred_height = word
            if f'{word} block(s)' in ref_first:
                ref_height = word

        # Get blocks in order
        pred_blocks = []
        ref_blocks = []
        if len(pred_sents) > 1:
            pred_blocks = pred_sents[1].lower().removeprefix('it consists of the').removesuffix('blocks')
            pred_blocks = pred_blocks.split(',')
            pred_blocks = [b.removeprefix(' and').strip() for b in pred_blocks]
        if len(ref_sents) > 1:
            ref_blocks = ref_sents[1].lower().removeprefix('it consists of the').removesuffix('blocks')
            ref_blocks = ref_blocks.split(',')
            ref_blocks = [b.removeprefix(' and').strip() for b in ref_blocks]


        # Count matches
        true_pos = 0
        if pred_col == ref_col:
            true_pos += 1
        if pred_height == ref_height:
            true_pos += 1
            
        # Count matching blocks in order
        i = j = 0
        while i < len(pred_blocks) and j < len(ref_blocks):
            if pred_blocks[i] == ref_blocks[j]:
                true_pos += 1
                i += 1
                j += 1
            else:
                j += 1

        total_true_positives += true_pos
        total_predicted += (1 + 1 + len(pred_blocks)) # col + height + blocks
        total_actual += (1 + 1 + len(ref_blocks))

        return total_true_positives, total_predicted, total_actual
            
    def get_eval_metrics(self, preds: t.Union[th.Tensor, t.List[str]], labels: t.Union[th.Tensor, t.List[str]], metric_key: str) -> t.Dict[str, float]:
        metrics = {metric_key + 'partial_match_tp': 0,
                   metric_key + 'partial_match_total_pred': 0,
                   metric_key + 'partial_match_total_actual': 0,
                   metric_key + 'exact_match': 0}
        
        if isinstance(preds, th.Tensor):
            metrics[metric_key + 'exact_match'] = th.sum(th.all(preds == labels, dim=1)).item()
            predictions = self.tokenizer.batch_decode(preds, skip_special_tokens=True)
            references = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        else:
            metrics[metric_key + 'exact_match'] = sum(pred == ref for pred, ref in zip(preds, labels))
            predictions = preds
            references = labels

        for pred, ref in zip(predictions, references):
            true_positives, total_predicted, total_actual = self.get_partial_match_metric(pred, ref)
            metrics[metric_key + 'partial_match_tp'] += true_positives
            metrics[metric_key + 'partial_match_total_pred'] += total_predicted
            metrics[metric_key + 'partial_match_total_actual'] += total_actual
        return metrics

    def create_dataset(self, tile_size=16, seed=None, agent_view=False):
        """
        :param tile_size: Size to render tiles
        :param seed:
        :param agent_view:
        :return:
        """
        gym.register(
            id="BlocksEnv-v0",
            entry_point="minigrid.envs:BlocksEnv",
        )

        env: MiniGridEnv = gym.make('BlocksEnv-v0', max_blocks=self.max_blocks, max_actions=self.max_train_actions,
                                    obs_type=self.obs_type, tile_size=self.tile_size)
        
        print('STARTING')
        ## For examples
        # env.reset(seed=args.seed)
        # done = False
        # while not done:
        #     _, _, done, _, _ = env.step(None)
        # mission, states, actions, answer = env.get_trajectory_info()
        #
        # print(mission)
        # # print(states)
        # print(answer)
        #
        # exit(0)
        #
        # # env = FullyObsWrapper(env)
        for split, split_size in self.split_sizes.items():  # 'val'
            env.env.env.set_split(split)
            print(f'creating {split_size} for split: {split}')
            for i in range(split_size):
                env.reset()#seed=args.seed)
                done = False
                while not done:
                    _, _, done, _, _ = env.step(None)
                states, actions, init_phrase, action_phrases, outcome_phrase = env.env.env.get_trajectory_info()
                self.store_instance(split, i, states, actions, init_phrase, action_phrases, outcome_phrase)



if __name__ == "__main__":
    from reseed.arguments import get_arguments
    args, _ = get_arguments()

    # FORMAT = "%(asctime)-15s %(message)s"
    # logging.basicConfig(format=FORMAT, level=logging.DEBUG,
    #                     datefmt="%Y-%m-%d %H:%M")
    # logger = logging.getLogger(__name__)
    dataset = CUBESDataset(args, 'simple_4verbs')
    dl = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=dataset.collate_fn)

    for batch in dl:
        print(batch.keys())
        print(batch['text'])
        print(batch['states'])
        print(batch['actions'])
        # print(batch['answers'])
        # print(batch['answer'])
        exit(0)
            # print(batch)
    #     print(batch['mission']['input'][0])
    #     print(type(batch['mission']['input'][0]))
    #     for timestep in range(gscan.max_traj_length):
    #         print('1', type(batch['states']['input'][0][timestep]))
    #         print('2', type(batch['actions']['input'][0][timestep]))
    #         exit(0)
    # # data = data_loader(flags["dataset_path"])
    # print(data.keys())
    # for d in data['train']:
    #     print(d)
    #     exit(0)
    # if flags["save_data"]:
    #     with open(flags["output_file"], 'w') as outfile:
    #         json.dump(data, outfile, indent=4)
