from torch.utils.data import Dataset
from abc import abstractmethod
import numpy as np
import os
import typing as t
IGNORE_INDEX = -100  # TODO centralize



class BaseDataset(Dataset):
    def __init__(self, dataset_name, tokenizer, args, split='train', force_create=False):
        """
        NOTE: The [STATE] token described in the paper is defined using the [CLS] token due to huggingface tokenizer nomenclature.
        """
        super().__init__()
        cls_style_shorthand = {'final_only': 'f', 'init_and_final': 'i&f', 'per_phrase': 'pp', 'final_only_states_only': 'f_s', 'init_and_final_states_only': 'i&f_s', 'per_phrase_states_only': 'pp_s'}
        self.name = dataset_name + '_' + cls_style_shorthand[args.cls_style]
        self.tokenizer = tokenizer
        self.args = args
        self.split = split
        self.data_dir_path = args.base_dir / 'text_traj_datasets' / 'data' / self.name
        self.rng = np.random.default_rng()

        self.split_sizes = {'train': 262144, 'val': 10000, 'test': 1000, 'icl_examples': 10}  
        self.split_sizes.update(self.unique_splits())

        if not os.path.exists(self.data_dir_path) or force_create:
            print('DATASET NOT FOUND! BUILDING IT...')
            data_dir = self.data_dir_path
            data_dir.mkdir(parents=True, exist_ok=True)
            
            # Create empty ICL examples file to clear any existing content
            with open(self.data_dir_path / 'icl_examples.txt', 'w') as f:
                pass  # Just create an empty file

            self.states = {}
            self.actions = {}
            self.text_token_ids = {}
            self.text_attention_mask = {}
            self.text_labels = {}
            for split, split_size in self.split_sizes.items():

                max_actions = self.max_train_actions if split in ['train', 'val'] else self.max_eval_actions
                max_text_len = self.max_train_text_len if split in ['train', 'val'] else self.max_eval_input_text_len
                max_label_len = self.max_train_text_len if split in ['train', 'val'] else self.max_labels_text_len

                # +1 because there's one more state than action (start and ends with a state)
                self.states[split] = np.memmap(str(self.data_dir_path / f'{split}_obss.memmap'), dtype=self.state_dtype,
                                               mode='w+', shape=(split_size, max_actions + 1, *self.state_shape))
                self.states[split][:] = -1
                self.actions[split] = np.memmap(str(self.data_dir_path / f'{split}_acts.memmap'), dtype=int,
                                                mode='w+', shape=(split_size, max_actions))
                self.actions[split][:] = -1
                self.text_token_ids[split] = np.memmap(str(self.data_dir_path / f'{split}_token_ids.memmap'), dtype=int,
                                                       mode='w+', shape=(split_size, max_text_len))
                self.text_attention_mask[split] = np.memmap(str(self.data_dir_path / f'{split}_att_mask.memmap'), dtype=int,
                                                            mode='w+', shape=(split_size, max_text_len))
                self.text_labels[split] = np.memmap(str(self.data_dir_path / f'{split}_outc.memmap'), dtype=int,
                                                    mode='w+', shape=(split_size, max_label_len))
            
            self.create_dataset()

        splits = os.listdir(self.data_dir_path)
        splits = [filename for filename in splits if 'obss.memmap' in filename]
        self.splits = list({s.replace('_obss.memmap', '') for s in splits})

        self.max_seq_length = 1


    @abstractmethod
    def create_dataset(self, **kwargs):
        pass

    def unique_splits(self):
        return {}
    
    def print_errors(self):
        pass
    
    def get_kwargs(self):
        return {'num_diff_actions': self.num_diff_actions,
                'arity_groups': self.arity_groups,
                'max_seq_length': self.max_seq_length}  

    def set_split(self, split):
        if split not in self.splits:
            raise ValueError(f'{split} is not a valid split. Please select from the following: {self.splits}')
        self.split = split
        split_size = self.split_sizes[self.split]

        max_actions = self.max_train_actions if split in ['train', 'val'] else self.max_eval_actions
        max_text_len = self.max_train_text_len if split in ['train', 'val'] else self.max_eval_input_text_len
        max_label_len = self.max_train_text_len if split in ['train', 'val'] else self.max_labels_text_len

        # Gather states/states, actions, tokens, and attention masks
        self.states = np.memmap(str(self.data_dir_path / f'{self.split}_obss.memmap'), mode='r',
                                dtype=self.state_dtype,
                                shape=(split_size, max_actions + 1, *self.state_shape))
        self.actions = np.memmap(str(self.data_dir_path / f'{self.split}_acts.memmap'), mode='r',
                                 dtype=int, shape=(split_size, max_actions))
        self.text_token_ids = np.memmap(str(self.data_dir_path / f'{self.split}_token_ids.memmap'), mode='r',
                                        dtype=int, shape=(split_size, max_text_len))
        self.text_attention_mask = np.memmap(str(self.data_dir_path / f'{self.split}_att_mask.memmap'), mode='r',
                                             dtype=int, shape=(split_size, max_text_len))
        self.text_labels = np.memmap(str(self.data_dir_path / f'{self.split}_outc.memmap'), mode='r',
                                     dtype=int, shape=(split_size, max_label_len))

    def __len__(self):
        if self.split == 'train':
            return self.args.n_samples
        elif self.split == 'val':
            return min(int(self.args.n_samples * 0.125), self.split_sizes[self.split])
        else:
            return self.split_sizes[self.split]

    def __getitem__(self, item):
        # Gather actions. Infer attention mask using pad token id (-1). Set pad token ids to 0 to avoid embedding errors
        np_actions = np.copy(self.actions[item])
        action_att_mask = self.infer_att_mask(np_actions, -1)
        np_actions[np_actions == -1] = 0
        # Gather State. Infer attention mask using pad token id (-1). Set pad token ids to 0 to avoid embedding errors
        np_states = np.copy(self.states[item])
        # Only use last state
        if 'final_only' in self.args.cls_style:
            # Step 1: Determine the axes to aggregate over (all axes except the first one)
            aggregate_axes = tuple(range(1, np_states.ndim))
            # Step 2: Check for non-padded timesteps
            non_padded_mask = np.any(np_states != -1, axis=aggregate_axes)
            # Step 3: Find last non-padded timestep indices
            last_non_padded_idx = len(non_padded_mask) - 1 - np.argmax(non_padded_mask[::-1])  # Last True in the mask
            last_obss = np_states[last_non_padded_idx]
            np_states = last_obss
            state_att_mask = np.ones((1,))
        # Only use first and last state
        elif 'init_and_final' in self.args.cls_style:
            # Step 1: Determine the axes to aggregate over (all axes except the first one)
            aggregate_axes = tuple(range(1, np_states.ndim))
            # Step 2: Check for non-padded timesteps
            non_padded_mask = np.any(np_states != -1, axis=aggregate_axes)
            # Step 3: Find the first and last non-padded timestep indices
            first_obss = np_states[0]
            last_non_padded_idx = len(non_padded_mask) - 1 - np.argmax(non_padded_mask[::-1])  # Last True in the mask
            last_obss = np_states[last_non_padded_idx]
            state_att_mask = self.create_att_mask(2, 2)
            np_states = np.array([first_obss, last_obss])
        else:
            state_att_mask = self.infer_att_mask(np_states, -1)
            # print('---', self.split, np.sum(state_att_mask == 1))
            np_states[np_states == -1] = 0

        max_actions = self.max_train_actions if self.split in ['train', 'val'] else self.max_eval_actions
        masked_state_idx, masked_action_idx = (np.zeros((max_actions + 1,), dtype=int),
                                               np.zeros((max_actions,), dtype=int))
        masked_states = np_states.copy()
        masked_actions = np_actions.copy()

        sample = {
            'text': {'input': np.copy(self.text_token_ids[item]), 
                     'attention_mask': np.copy(self.text_attention_mask[item]),
                     'labels': np.copy(self.text_labels[item])},
            'actions': {'input': masked_actions, 'attention_mask': action_att_mask,
                      'masked_idx': masked_action_idx, 'labels': np_actions},
            'states': {'input': masked_states, 'attention_mask': state_att_mask,
                        'masked_idx': masked_state_idx, 'labels': np_states},
        }
        return sample

    def store_instance(self, curr_split: str, index: int, states: np.array, actions: np.array,
                       init_phrase: str, action_phrases: t.List[str], outcome_phrase: str):
        if curr_split == 'icl_examples':
            with open(self.data_dir_path / 'icl_examples.txt', 'a') as f:
                f.write(f"{init_phrase + ''.join(action_phrases)}|{outcome_phrase}\n")
            return
        
        self.states[curr_split][index, :len(states)] = states
        self.actions[curr_split][index, :len(actions)] = actions
        # Add necessary tokens and tokenize text
        # Add necessary tokens based on tokenization style
            
        if self.args.cls_style == 'final_only':
            # Single CLS token at end of full scenario
            scenario = init_phrase + ''.join(action_phrases) + self.tokenizer.cls_token
        elif self.args.cls_style == 'init_and_final':
            # CLS after init and after all actions
            scenario = init_phrase + self.tokenizer.cls_token + ''.join(action_phrases) + self.tokenizer.cls_token
        elif self.args.cls_style == 'per_phrase':
            # CLS between each phrase
            scenario = init_phrase + self.tokenizer.cls_token + ''.join([phrase + self.tokenizer.cls_token for phrase in action_phrases])
        elif self.args.cls_style == 'final_only_states_only':
            # Single CLS token at end of full scenario
            scenario = self.tokenizer.cls_token
        elif self.args.cls_style == 'init_and_final_states_only':
            # CLS after init and after all actions
            scenario = self.tokenizer.cls_token + self.tokenizer.cls_token
        elif self.args.cls_style == 'per_phrase_states_only':
            # CLS between each phrase
            scenario = self.tokenizer.cls_token + ''.join([self.tokenizer.cls_token for _ in action_phrases])
        else:
            raise ValueError(f"Invalid cls_style: {self.args.cls_style}")
            
        outcome = outcome_phrase + self.tokenizer.eos_token

        # if eval, use inference decoding, so input should only be text_token_ids
        if curr_split in self.eval_splits:
            self.tokenizer.padding_side = 'left'
            tokenizer_output = self.tokenizer(scenario, padding='max_length', return_tensors='pt', max_length=self.max_eval_input_text_len)
            token_ids, attention_mask = tokenizer_output['input_ids'], tokenizer_output['attention_mask']
            self.tokenizer.padding_side = 'right'
            labels = self.tokenizer(outcome, padding='max_length', return_tensors='pt', max_length=self.max_labels_text_len)['input_ids']

            if token_ids.shape[1] > self.max_eval_input_text_len:
                token_ids = token_ids[:, :self.max_eval_input_text_len]
                attention_mask = attention_mask[:, :self.max_eval_input_text_len]
            if labels.shape[1] > self.max_labels_text_len:
                labels = labels[:, :self.max_labels_text_len]
        # If training, labels should be identical to input
        else:
            # Tokenize text
            self.tokenizer.padding_side = 'right'
            tokenizer_output = self.tokenizer(scenario + outcome, padding='max_length', return_tensors='pt', max_length=self.max_train_text_len)
            token_ids, attention_mask = tokenizer_output['input_ids'], tokenizer_output['attention_mask']

            labels = np.copy(token_ids)
            labels[token_ids == self.tokenizer.pad_token_id] = IGNORE_INDEX

            if token_ids.shape[1] > self.max_train_text_len:
                token_ids = token_ids[:, :self.max_train_text_len]
                attention_mask = attention_mask[:, :self.max_train_text_len]
                labels = labels[:, :self.max_train_text_len]

                print('--------------------------------')
                print(self.tokenizer.decode(token_ids[0]))
                print('--------------------------------')

        token_ids = token_ids[:self.max_train_text_len]
        attention_mask = attention_mask[:self.max_train_text_len]
        labels = labels[:self.max_train_text_len]

        self.text_token_ids[curr_split][index] = token_ids
        self.text_attention_mask[curr_split][index] = attention_mask
        self.text_labels[curr_split][index] = labels

    def get_epochs(self, eval):
        return 2048 * 1024 / self.args.n_samples

    def create_att_mask(self, size, mask_start):
        mask = np.ones(size)
        mask[mask_start:] = 0
        return mask

    def infer_att_mask(self, input_array, pad_token_id):
        att_mask = np.ones(input_array.shape[0])
        #att_mask[input_array == pad_token_id] = 0
        att_mask[np.all(input_array == pad_token_id, axis=tuple(range(1, input_array.ndim)))] = 0
        return att_mask

    def create_iid_mask(self, size, percent_masked):
        # Create array
        arr = np.zeros(size, dtype=int)
        # Set the correct number of 1s
        arr[:int(size * percent_masked)] = 1
        # Shuffle
        np.random.shuffle(arr)
        return arr
    
    def get_in_context_examples(self):
        input_texts, output_texts = [], []
        with open(self.data_dir_path / 'icl_examples.txt', 'r') as f:
            icl_examples = f.readlines()
            for example in icl_examples:
                input_text, output_text = example.split('|')
                input_texts.append(input_text)
                output_texts.append(output_text)

        return input_texts, output_texts


