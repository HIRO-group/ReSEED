"""
Taken from: https://github.com/LauraRuis/multimodal_seq2seq_gSCAN/blob/master/read_gscan/read_gscan.py
"""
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

from minigrid.envs.directions_env import DirectionsEnv, ACTION_VERBS, DDActions
from minigrid.minigrid_env import MiniGridEnv
from minigrid.utils.window import Window

from text_traj_datasets.base_dataset import BaseDataset

# Actions = MiniGridEnv.Actions

actions_to_labels = {DDActions.left: -1, DDActions.right: 1, DDActions.stay: 0}

IGNORE_INDEX = -100


class ABCDsDataset(BaseDataset):
    def __init__(self, tokenizer, args, split='train', max_actions=5, obs_type='grid',
                 env_size=3, tile_size=16, force_create=False):
        """

        :param tokenizer:
        :param args:
        :param split:
        :param obs_type: One of 'simple', 'grid', or 'image'
        :param max_actions: Maximum number of actions to use in a trajectory
        """
        # + 1 for plus 1 length generalization 
        self.max_train_actions = max_actions
        self.max_eval_actions = max_actions * 2
        self.obs_type = obs_type
        self.env_size = env_size
        self.tile_size = tile_size
        if self.obs_type == 'image':
            self.state_shape = (3, self.tile_size * self.env_size, self.tile_size * self.env_size)
            self.state_dtype = float
        elif self.obs_type == 'grid':
            self.state_shape = (self.env_size, self.env_size, 10)
            self.arity_groups, self.total_arity = [(np.prod(self.state_shape), 2)], np.prod(self.state_shape) * 2
            self.state_dtype = int
        elif self.obs_type == 'simple':
            self.state_shape = (4,)
            self.state_dtype = int
        else:
            self.state_shape, self.state_dtype = None, None

        # For eval (with some margin for error)
        self.max_labels_text_len = 8
        self.max_eval_input_text_len = 64
        # Longest training sequence (with some margin for error)
        self.max_train_text_len = 72

        dataset_name = f'abcds_{self.obs_type}_{self.max_train_actions}actions'
        self.eval_splits = ['test'] + [f'length+{i}' for i in range(1, self.max_train_actions + 1)]
        
        super().__init__(dataset_name, tokenizer, args, split=split, force_create=force_create)

        self.num_diff_actions = len(DDActions)
        self.masked_action_idx = self.num_diff_actions

        self.output_format = (
            f"The robot is now facing <north/south/east/west>.\n\n"
            f"Where terms enclosed in <> should be replaced with the actual output values."
        )

        for split in self.eval_splits:
            assert split in self.splits

    def unique_splits(self):
        return {k: 2000 for k in [f'length+{i}' for i in range(1, self.max_train_actions + 1)]}

    def get_eval_metrics(self, preds: t.Union[th.Tensor, t.List[str]], labels: t.Union[th.Tensor, t.List[str]], metric_key: str) -> t.Dict[str, float]:
        metrics = {metric_key + 'exact_match': 0}
        
        if isinstance(preds, th.Tensor):
            metrics[metric_key + 'exact_match'] = th.sum(th.all(preds == labels, dim=1)).item()
        else:
            metrics[metric_key + 'exact_match'] = sum(pred == ref for pred, ref in zip(preds, labels))
        return metrics
    
    def get_epochs(self, eval):
        return 12288 * 1024 / self.args.n_samples

    def create_dataset(self, tile_size=16, seed=None, agent_view=False):
        gym.register(
            id="DirectionsEnv-v0",
            entry_point="minigrid.envs:DirectionsEnv",
        )

        # -1 because max actions includes the +1 length generalization
        env: MiniGridEnv = gym.make('DirectionsEnv-v0', size=self.env_size, max_actions=self.max_train_actions,
                                    obs_type=self.obs_type, tile_size=self.tile_size)

        if agent_view:
            print("Using agent view")
            env = RGBImgPartialObsWrapper(env, env.tile_size)
            env = ImgObsWrapper(env)

        print('STARTING')
        # env.reset(seed=seed)
        # done = False
        # while not done:
        #     _, _, done, _, _ = env.step(None)
        # mission, states, actions, answer = env.get_trajectory_info()

        # print(mission)
        # print(answer)
        # print(states)
        # print(actions)
        #
        # exit(0)

        for split, split_size in self.split_sizes.items():  # 'val'
            env.env.env.set_split(split)
            print(f'creating {split_size} for split: {split}')
            for i in range(split_size):
                env.reset()#seed=self.args.seed)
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
    dataset = ABCDsDataset(args, 'simple_4verbs')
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
