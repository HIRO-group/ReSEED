import argparse
import copy
import evaluate
import json
import itertools
import numpy as np
import os
import os.path
import pandas as pd
from pathlib import Path
import pickle
import torch as th
import typing as t
from text_traj_datasets.base_dataset import BaseDataset
from text_traj_datasets.house_dataset.features_to_text import features_to_text
from text_traj_datasets.house_dataset.features_to_embeddings_ids import features_to_embedding_ids
from text_traj_datasets.house_dataset.create_dataset_from_logic import create_samples, get_arities
from text_traj_datasets.house_dataset.constants import HIGH_LEVEL_TASKS, LOW_LEVEL_TASKS, ACTIONS, AFFORDANCES, FEATS_TO_USE, NUM_OBJECTS

IGNORE_INDEX = -100

IMAGE_HEIGHT = 384
IMAGE_WIDTH = 640


class HOUSEDataset(BaseDataset):

    def __init__(self, tokenizer, args, split='train', one_hot_per_feature=True, preface_final_state=True, force_create=False):
        """
        :param tokenizer:
        :param dataset_name:
        :param args:
        :param split:
        :param one_hot_per_feature: if True, one hot the features instead of using the arities
        """
        # Get feature arities for one-hot encoding
        self.one_hot_per_feature = one_hot_per_feature
        self.arity_groups, self.total_arity = get_arities()
        # Update state_shape to be the flattened one-hot vector size
        if one_hot_per_feature:
            self.state_shape = (4, self.total_arity // NUM_OBJECTS)
            self.arity_groups = [(np.prod(self.state_shape), 2)]
        else:
            self.state_shape = (4, len(FEATS_TO_USE))
        # Old representation: (4, len(FEATS_TO_USE))

        # self.arity_groups, self.total_arity = [(np.prod(self.state_shape), 2)], np.prod(self.state_shape) * 2

        self.state_dtype = int
        self.max_train_actions = 5
        self.max_eval_actions = 10
        dataset_name = 'house'
        if one_hot_per_feature:
            dataset_name += '_one_hot'
        if args.preface_final_state:
            dataset_name += '_preface'

        # For eval
        self.max_labels_text_len = 75
        self.max_eval_input_text_len = 164
        # Longest training sequence (with some margin for error)
        self.max_train_text_len = 156

        self.eval_splits = list(HIGH_LEVEL_TASKS.keys()) + ['test', 'comp']
        super().__init__(dataset_name, tokenizer, args, split=split, force_create=force_create)

        # Currently * 25 because each base action can index 5 (4 + none) object 1s and 5 (4 + none) object 2s
        self.num_diff_actions = len(ACTIONS) * 25
        self.masked_action_idx = self.num_diff_actions
        self.errors_by_obj = {}
        self.errors_by_missing_feats = {}
        self.errors_by_extra_feats = {}


        print(f'SPLITS: {self.splits}')

        # self.lang_metrics = {}
        # self.lang_metrics['bleu'] = evaluate.load('bleu')
        # self.lang_metrics['bertscore'] = evaluate.load('bertscore')

        self.output_format = (
            f"The <object_name> is now <object_changed_states>. \n\n"
            f"Where terms enclosed in <> should be replaced with the actual output values."
        )


    def unique_splits(self):
        # Add 1000 samples for each high-level task split
        splits = {
            **{hl_task: 1000 for hl_task in HIGH_LEVEL_TASKS.keys()},
            **{ll_task: 100 for ll_task in LOW_LEVEL_TASKS.keys()},
            'comp': 1000 * len(HIGH_LEVEL_TASKS),
            'test': 100 * len(LOW_LEVEL_TASKS),
        }
        return splits
    
    def get_epochs(self, eval):
        return 2048 * 1024 / self.args.n_samples
    
    def get_partial_match_metric(self, prediction, reference):
        """
        Each prediction/reference should consist of a sequence of sentences. Each sentence describes the state of a changed object.
        This function identifies the object of the sentence and its changed state, and compares it to the reference.

        For example
        Prediction:  The spray bottle is now full of liquid, hot, heavier, and inside of the coffee machine. The coffee machine is now toggled on, and hot.
        Reference:   The spray bottle is now full of liquid, being held by the robot, hot, heavier, and closer to the robot. The coffee machine is now toggled on, and hot.

        In this case, the first sentence deals with the spray bottle, and the second sentence deals with the coffee machine.
        For the spray bottle, "full of liquid", "hot", "heavier" are correct. "inside of the coffee machine" is incorrect. "being held by the robot" and "closer to the robot" are missing.
        This leads to a precision of (3 / 4) = 0.75, and a recall of (3 / 5) = 0.6.
        For the coffee machine, "toggled on" and "hot" are correct. There are no missing or incorrect states.
        This leads to a precision of (2 / 2) = 1.0, and a recall of (2 / 2) = 1.0.
        The F1 score is then 2 * (0.75 * 1.0) / (0.75 + 1.0) = 0.857.
        """
        true_positives = []
        total_predicted = []
        total_actual = []

        # Split the prediction and reference into sentences
        pred_sentences = prediction.split('.')
        ref_sentences = reference.split('.')

        # Initialize a dictionary to store the partial match counts
        # Remove empty sentences and strip whitespace
        pred_sentences = [s.strip() for s in pred_sentences if s.strip()]
        ref_sentences = [s.strip() for s in ref_sentences if s.strip()]

        # Group sentences by object
        pred_by_obj = {}
        ref_by_obj = {}

        for sent in pred_sentences:
            try:
                # Extract object name between 'The ' and ' is now'
                sent = sent.removeprefix('The ')
                obj = sent[:sent.index(' is now')].strip()
                states = sent[sent.index(' is now ') + 8:].split(', and ')
                states = [s.strip() for s in states[0].split(',')] + [states[1].strip()] if len(states) > 1 else [s.strip() for s in states[0].split(',')]
                if obj in pred_by_obj:
                    pred_by_obj[obj] = pred_by_obj[obj] | set(states)
                else:
                    pred_by_obj[obj] = set(states)
            except Exception as e:
                continue

        for sent in ref_sentences:
            try:
                sent = sent.removeprefix('The ')
                obj = sent[:sent.index(' is now')].strip()
                states = sent[sent.index(' is now ') + 8:].split(', and ')
                states = [s.strip() for s in states[0].split(',')] + [states[1].strip()] if len(states) > 1 else [s.strip() for s in states[0].split(',')]
                if obj in ref_by_obj:
                    ref_by_obj[obj] = ref_by_obj[obj] | set(states)
                else:
                    ref_by_obj[obj] = set(states)
            except Exception as e:
                continue

        for obj in set(pred_by_obj.keys()) | set(ref_by_obj.keys()):
            pred_states = pred_by_obj.get(obj, set())
            ref_states = ref_by_obj.get(obj, set())

            if pred_states and ref_states:
                correct = len(pred_states & ref_states)
                true_positives.append(correct)

            self.errors_by_obj[obj] = self.errors_by_obj.get(obj, 0) + len(ref_states - pred_states)
            for feat in pred_states:
                if feat not in ref_states:
                    self.errors_by_extra_feats[feat] = self.errors_by_extra_feats.get(feat, 0) + 1
            for feat in ref_states:
                if feat not in pred_states:
                    self.errors_by_missing_feats[feat] = self.errors_by_missing_feats.get(feat, 0) + 1

            total_predicted.append(len(pred_states))
            total_actual.append(len(ref_states))

        true_positives = sum(true_positives)
        total_predicted = sum(total_predicted)
        total_actual = sum(total_actual)
        return true_positives, total_predicted, total_actual
    
    def print_errors(self):
        """
        Print the errors by object, missing features, and extra features in order of most frequent to least frequent
        """
        # Sort error dictionaries by frequency (descending order)
        sorted_obj_errors = sorted(self.errors_by_obj.items(), key=lambda x: x[1], reverse=True)
        sorted_missing_feats = sorted(self.errors_by_missing_feats.items(), key=lambda x: x[1], reverse=True)
        sorted_extra_feats = sorted(self.errors_by_extra_feats.items(), key=lambda x: x[1], reverse=True)
        
        print("\n=== ERROR ANALYSIS ===")
        
        # Print errors by object
        print("\nERRORS BY OBJECT (with missing features):")
        for i, (obj, count) in enumerate(sorted_obj_errors):
            if i > 10:
                break
            print(f"  {i}. {obj}: {count}")
        
        # Print errors by missing features
        print("\nMOST COMMON MISSING FEATURES:")
        for i, (feat, count) in enumerate(sorted_missing_feats):
            if i > 10:
                break
            print(f"  {i}. {feat}: {count}")
        
        # Print errors by extra features
        print("\nMOST COMMON EXTRA FEATURES:")
        for i, (feat, count) in enumerate(sorted_extra_feats):
            if i > 10:
                break
            print(f"  {i}. {feat}: {count}")
        
        print("\n=====================")

    def get_eval_metrics(self, preds: t.Union[th.Tensor, t.List[str]], labels: t.Union[th.Tensor, t.List[str]], metric_key: str) -> t.Dict[str, float]:
        metrics = {metric_key + 'partial_match_tp': 0,
                   metric_key + 'partial_match_total_pred': 0,
                   metric_key + 'partial_match_total_actual': 0,
                   metric_key + 'exact_match': 0}


        # labels[labels == IGNORE_INDEX] = self.tokenizer.eos_token_id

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

        # bleu_refs = [[r] for r in references]
        # bleu = self.lang_metrics['bleu'].compute(predictions=predictions, references=bleu_refs)['bleu']
        # metrics[metric_key + 'bleu'] = bleu

        # bscore = self.lang_metrics['bertscore'].compute(predictions=predictions, references=references, lang='en')
        # metrics[metric_key + 'bertscore'] = np.mean(bscore['f1'])
        return metrics

    def create_dataset(self):
        affordance_df = pd.read_csv('./text_traj_datasets/house_dataset/house_objects.csv')
        cols = [c for c in affordance_df.columns if not ('salientMaterials' in c or c == 'TotalCount')]
        affordance_df = affordance_df[cols]

        object_list = affordance_df['ObjectType'].tolist()
        object_list.remove('Floor')

        affordance_object_map = {}
        for aff in AFFORDANCES:
            aff_set = set(affordance_df[affordance_df[aff]]['ObjectType'].unique())
            aff_set.discard('Floor')
            affordance_object_map[aff] = aff_set
        
        affordance_object_map['size5'] = set(affordance_df[affordance_df['size'] == 5]['ObjectType'].unique())
        affordance_object_map['all'] = set(object_list)

        dataset_set = set()
        unseen_eval_end_states = {}
        unecessary_train_end_states = {}

        train_samples, max_train_actions = create_samples(affordance_object_map, affordance_df, create_eval_samples=False)
        eval_samples, max_eval_actions = create_samples(affordance_object_map, affordance_df, create_eval_samples=True)

        if max_train_actions > self.max_train_actions:
            raise ValueError(f'REAL MAX TRAIN ACTIONS: {max_train_actions} > {self.max_train_actions}')
        if max_eval_actions > self.max_eval_actions:
            raise ValueError(f'REAL MAX EVAL ACTIONS: {max_eval_actions} > {self.max_eval_actions}')
        
        ll_tasks = list(LOW_LEVEL_TASKS.keys())
        hl_tasks = {'train': list(train_samples.keys()),
                    'eval': list(eval_samples.keys())}
        base_hl_tasks_idx = {'train': {hl_task: len(train_samples[hl_task]) - 1 for hl_task in hl_tasks['train']},
                             'eval': {hl_task: len(eval_samples[hl_task]) - 1 for hl_task in hl_tasks['eval']}}

        # Initialize counters for samples per split and hl_task
        split_counts = {}
        no_change_samples = {}
        test_split_counter = 0
        comp_split_counter = 0
        unchanged_counter = 0
        for curr_split in list(HIGH_LEVEL_TASKS.keys()) + list(LOW_LEVEL_TASKS.keys()) + ['icl_examples', 'val', 'train']:
            split_counts[curr_split] = {}
            split_size = self.split_sizes[curr_split]
            print(f'{curr_split}: {split_size}')
            split_counter = 0

            samples_to_use = train_samples if curr_split in (list(LOW_LEVEL_TASKS.keys()) + ['icl_examples', 'train', 'val']) else eval_samples
            sample_types = 'train' if curr_split in (list(LOW_LEVEL_TASKS.keys()) + ['icl_examples', 'train', 'val']) else 'eval'
            while split_counter < split_size:
                # If the split is a high level task split, use the right high level task
                # Otherwise, splits should evenly select from the available hl_tasks
                if curr_split in HIGH_LEVEL_TASKS or curr_split in LOW_LEVEL_TASKS:
                    hl_task = curr_split
                elif curr_split == 'icl_examples':
                    hl_task = ll_tasks[split_counter % len(ll_tasks)]
                else:
                    hl_task = hl_tasks[sample_types][split_counter % len(hl_tasks[sample_types])]
                
                # Get info from samples
                objects, default_state, states, actions = samples_to_use[hl_task][base_hl_tasks_idx[sample_types][hl_task]]

                # print(f'{sum([default_start_state[i] == states[i][0] for i in range(len(default_start_state))])}/{len(default_start_state)}')
                
                # Decrement counter for this hl_task in current split
                base_hl_tasks_idx[sample_types][hl_task] -= 1
                if base_hl_tasks_idx[sample_types][hl_task] < 0:
                    print(f'Ran out of samples for {hl_task}. Still need {split_size - split_counter} samples')
                    print('Remaining samples per hl_task:')
                    for hlt in hl_tasks[sample_types]:
                        print(f'{hlt}: {base_hl_tasks_idx[sample_types][hlt]}')
                    print('--------------------------------')
                    hl_tasks[sample_types].remove(hl_task)

                if len(actions) == 0:
                    no_change_samples[hl_task] = no_change_samples.get(hl_task, 0) + 1
                    continue
                # Map features to text and check to avoid duplicates
                init_phrase, action_phrases, outcome_phrase = features_to_text(objects, states, actions, default_state=default_state, preface=self.args.preface_final_state)

                # if np.random.rand() < 5 / split_size:
                # input('Hit enter to continue')

                if init_phrase is None or (init_phrase, tuple(action_phrases), outcome_phrase) in dataset_set or outcome_phrase == ' All objects are unchanged.':
                    continue
                dataset_set.add((init_phrase, tuple(action_phrases), outcome_phrase))

                # if curr_split in ['wipe_dry_X', 'brew_X'] and np.random.rand() < 0.1:
                #    print(hl_task)
                #    print(init_phrase)
                #    print(action_phrases)
                #    print(outcome_phrase)
                #    print('--------------------------------')

                phrases = outcome_phrase.split('.')
                phrases_without_objects = [(phrase.split(' is now ')[1].split(' of the')[0] + '. ') for phrase in phrases if ' is now ' in phrase]
                feats_desc = ' '.join(phrases_without_objects)
                if curr_split in self.eval_splits:
                    # remove all object names from the outcome phrase
                    unseen_eval_end_states[feats_desc] = hl_task
                elif curr_split == 'train':
                    # remove all object names from the outcome phrase
                    if feats_desc not in unseen_eval_end_states:
                        unecessary_train_end_states[feats_desc] = hl_task
                    else:
                        del unseen_eval_end_states[feats_desc]

                # Use feature_arities instead of arity_groups for one-hot encoding
                states, actions = features_to_embedding_ids(states, actions, self.one_hot_per_feature)
                # Create a test split with all eval samples
                if curr_split in LOW_LEVEL_TASKS.keys() and test_split_counter < self.split_sizes['test']:
                    self.store_instance('test', test_split_counter, states, actions, init_phrase, action_phrases, outcome_phrase)
                    test_split_counter += 1
                else:
                    self.store_instance(curr_split, split_counter, states, actions, init_phrase, action_phrases, outcome_phrase)

                if curr_split in HIGH_LEVEL_TASKS.keys():
                    self.store_instance('comp', comp_split_counter, states, actions, init_phrase, action_phrases, outcome_phrase)
                    comp_split_counter += 1

                # Increment counter for this hl_task in current split
                split_counts[curr_split][hl_task] = split_counts[curr_split].get(hl_task, 0) + 1
                split_counter += 1

        # Print final counts
        print(f"No change samples: {no_change_samples}")
        print("\nFinal sample counts per split:")
        for split, hl_task_counts in split_counts.items():
            print(f"\n{split}:")
            for hl_task, count in hl_task_counts.items():
                print(f"  {hl_task}: {count}")

        print(f'Unchanged counter: {unchanged_counter}')
        
        # print('--------------------------------')
        # print(f'Unnecessary train end states: ')
        # for end_state, hl_task in unecessary_train_end_states.items():
        #     print(f'{end_state: <30} -> {hl_task}')
        print('========================================')
        print('Unseen eval end states: ')
        for end_state, hl_task in unseen_eval_end_states.items():
            print(f'{end_state:50} -> {hl_task}')



if __name__ == "__main__":
    from reseed.arguments import get_arguments
    args ,_ = get_arguments()

    HOUSEDataset.create_dataset_from_logic(args, 'house_dataset/data/')
    exit(0)

    dataset = HOUSEDataset(args, 'house_dataset')
    dataset.set_split('pretrain')
    print(len(dataset))
    dl = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=dataset.collate_fn)

    for batch in dl:
        # print(dl)
        exit(0)
        # print(batch.keys())
        # print(dataset.tokenizer.batch_decode(batch['text']['input']))
        # print(batch['text']['labels'])
        # print(dataset.tokenizer.batch_decode(batch['text']['labels'][batch['text']['labels'] != -100]))
        # print(batch['states'])
        # print(batch['actions'])
        # print(batch['outcome'])
        # print(batch['answer'])
        # exit(0)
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
