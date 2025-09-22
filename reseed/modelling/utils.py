import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from types import SimpleNamespace
import matplotlib.pyplot as plt
from pathlib import Path
import random
import os
import pandas as pd

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.1, 0.1)
    elif hasattr(m, 'weight'):
        nn.init.xavier_uniform_(m.weight)


def get_output_shape(model, image_dim):
    return model(th.rand(*(image_dim))).data.shape[1:]


def get_tokenizer(args):
    # Setup tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model_name, model_max_length=args.max_text_len)
    special_tokens_dict = {'cls_token': '<|CLS|>', 'pad_token': '<|PAD|>', 'eos_token': '<|EOS|>'}
    num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
    print('We have added', num_added_toks, 'tokens')
    return tokenizer

def normalize(x):
    return F.normalize(x, dim=-1)

def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed(seed)
    th.cuda.manual_seed_all(seed)
    th.backends.cudnn.deterministic = True
    #th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    #th.use_deterministic_algorithms(True)
    # th.backends.cudnn.benchmark = False

def save_metrics_to_csv(final_metrics, exp_name, args):
    """Save evaluation metrics to a CSV file.
    
    Args:
        final_metrics: Dictionary containing evaluation metrics
        exp_name: Name of the experiment
        args: Arguments object containing base_dir, dataset, and n_samples
    """        
    # Create or load existing CSV
    csv_path = args.base_dir / 'results' / f'{args.dataset}.csv'
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        columns = df.columns.tolist()
    else:
        # Create directory if it doesn't exist
        os.makedirs(args.base_dir / 'results', exist_ok=True)
        print(f'Created directory {args.base_dir / "results"}')
        # Create dataframe with column headers matching the existing CSV
        columns = ['exp_name', 'num_samples', 'seed', 'cls_method', 'cls_style', 'alignment_loss', 'test_exact_match']

        if args.dataset == 'abcds':
            columns.extend([
                'length+1_exact_match', 'length+2_exact_match', 'length+3_exact_match', 'length+4_exact_match', 'length+5_exact_match',
            ])
        elif args.dataset == 'cubes':
            columns.extend([
                'length+1_exact_match', 'length+2_exact_match', 'length+3_exact_match', 'length+4_exact_match', 'length+5_exact_match',
                # 'length+1_partial_match_f1', 'length+2_partial_match_f1', 'length+3_partial_match_f1', 'length+4_partial_match_f1', 'length+5_partial_match_f1'
            ])
        elif args.dataset == 'house':
            columns.extend(['comp_exact_match'])#, 'comp_partial_match_f1'])
            columns.extend(['clean_and_dry_X_exact_match', 'clean_large_X_exact_match', 'water_plants_using_X_exact_match', 'make_iced_coffee_in_X_exact_match', 'brew_tea_in_X_exact_match', 'stack_3_exact_match', 'stack_4_exact_match', 'cook_X_exact_match', 'toast_X_exact_match', 'cook_and_remove_X_exact_match'])
            # columns.extend(['clean_and_dry_X_partial_match_f1', 'clean_large_X_partial_match_f1', 'water_plants_using_X_partial_match_f1', 'make_iced_coffee_in_X_partial_match_f1', 'brew_tea_in_X_partial_match_f1', 'stack_3_partial_match_f1', 'stack_4_partial_match_f1', 'cook_X_partial_match_f1', 'toast_X_partial_match_f1', 'cook_and_remove_X_partial_match_f1'])
        df = pd.DataFrame(columns=columns)

    align_loss_components = []
    if args.cont:
        align_loss_components.append('cont')
    if args.mse:
        align_loss_components.append('mse')
    if args.rce:
        align_loss_components.append('rce')

    align_loss_str = '+'.join(align_loss_components)
        
    # Create a new row with current experiment results
    new_row = {
        'exp_name': exp_name,
        'num_samples': args.n_samples,
        'seed': args.seed,
        'cls_method': args.cls_method,
        'cls_style': args.cls_style,
        'alignment_loss': align_loss_str,
    }
    
    for col in columns:
        # Add exact match metrics
        if col in final_metrics:
            new_row[col] = final_metrics[col]
                
    # Add or update row in dataframe
    if len(df[(df['exp_name'] == exp_name) & (df['num_samples'] == args.n_samples)]) > 0:
        # Update existing row
        idx = df[(df['exp_name'] == exp_name) & (df['num_samples'] == args.n_samples)].index[0]
        for col, val in new_row.items():
            df.at[idx, col] = val
    else:
        # Add new row
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    # Save updated dataframe
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
