import argparse
from pathlib import Path
import torch as th


def get_nondefault_expname_suffix(args, parser):
    """
    Generate a string containing all non-default argument values.
    Args:
        args: The parsed argument namespace
        parser: The argument parser object
    Returns:
        str: A string of non-default arguments formatted for the experiment name
    """
    defaults = parser.parse_args([])
    exp_name_suffix = ""
    
    # Model architecture params
    exp_name_suffix += f"-d{args.d_model}" if args.d_model != defaults.d_model else ""
    exp_name_suffix += f"-dp{args.d_proj}" if args.d_proj != defaults.d_proj else ""
    exp_name_suffix += f"-h{args.n_heads}" if args.n_heads != defaults.n_heads else ""
    exp_name_suffix += f"-l{args.n_layers}" if args.n_layers != defaults.n_layers else ""
    exp_name_suffix += f"-hs{args.hidden_size}" if args.hidden_size != defaults.hidden_size else ""
    exp_name_suffix += f"-do{args.dropout_prob}" if args.dropout_prob != defaults.dropout_prob else ""
    exp_name_suffix += f"-eps{args.layer_norm_eps}" if args.layer_norm_eps != defaults.layer_norm_eps else ""
    exp_name_suffix += f"-emb{args.emb_type}" if args.emb_type != defaults.emb_type else ""
    exp_name_suffix += "-rpe" if args.randomize_pos_embs != defaults.randomize_pos_embs else ""
    
    # Training params
    # exp_name_suffix += f"-lr{args.lr}" if args.lr != defaults.lr else ""
    # exp_name_suffix += f"-dr{args.dr}" if args.dr != defaults.dr else ""
    #exp_name_suffix += f"-ws{args.warmup_steps}" if args.warmup_steps != defaults.warmup_steps else ""
    #exp_name_suffix += f"-bs{args.batch_size}" if args.batch_size != defaults.batch_size else ""
    
    return exp_name_suffix

def get_arguments():
    """
    Arguments for training agents
    :return:
    """
    parser = argparse.ArgumentParser(description='Image Generation Args')
    
    # Model architecture hyperparameters
    parser.add_argument('--d-model', type=int, default=768, help='model dimension')
    parser.add_argument('--d-proj', type=int, default=256, help='projection dimension')
    parser.add_argument('--n-heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--n-layers', type=int, default=8, help='number of transformer layers')
    parser.add_argument('--hidden-size', type=int, default=2048, help='hidden layer size')
    parser.add_argument('--dropout-prob', type=float, default=0.1, help='dropout probability')
    parser.add_argument('--layer-norm-eps', type=float, default=1.0e-6, help='layer normalization epsilon')
    parser.add_argument('--emb-type', type=str, default='learned', help='embedding type')
    parser.add_argument('--randomize-pos-embs', action='store_true', help='randomize positional embeddings')

    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--dr', type=float, default=0.99995, help='decay rate')
    parser.add_argument('--wd', type=float, default=0.01, help='weigth decay (for Adam/AdamW)')
    parser.add_argument('--warmup-steps', type=int, default=1000, help='number of warmup steps for learning rate')
    parser.add_argument('--batch-size', type=int, default=64, help='batch size')


    # Loss function configuration
    parser.add_argument('--cont', action='store_true', help='use contrastive loss')
    parser.add_argument('--mse', action='store_true', help='use mse loss')
    parser.add_argument('--rce', action='store_true', help='use language state decoding loss')
    parser.add_argument('--kl', action='store_true', help='use kl divergence loss')
    parser.add_argument('--traj-loss', type=str, default='none', help='Kind of trajectory masking to use. One of: '
                        'none, iid, iid_states, iid_actions, all_odds, even_states, all_states, all_actions, ae, ld')
    parser.add_argument('--ae-training', type=str, default='pf',
                    help='Whether to pretrain and freeze (pf), pretrain and thaw (pt), equal co-training (ec), or slowed co-training (sc)')

    # CLS token configuration
    parser.add_argument('--two-step', action='store_true', help='Use two-step CLS token')
    parser.add_argument('--variational', action='store_true', help='Use variational CLS token')
    parser.add_argument('--use-rnn', action='store_true', help='Use RNN to embed CLS tokens')
    parser.add_argument('--cls-method', type=str, default='none',
                        # choices=['none', 'oracle', 'refeed', 'iter_refeed', 'iter_cm', 'iter_pi', 'iter_cm+pi', 'iter_refeed_fixed', 'iter_pi_fixed', 'refeed_fixed'],
                        help='''Method to use for CLS token: 
                                - none (do not replace cls tokens, single pass.)
                                - oracle (use traj embeddings directly)
                                - refeed (refeed the cls token back into the model, 2 forward passes: first pass to calculate cls token embeddings, second pass to use cls token embeddings)
                                - iter_refeed (iteratively refeed the cls token back into the model, N forward passes: each forward pass allows the model to decode the next cls embedding using the previous steps updated cls embedding)''')
    parser.add_argument('--cls-style', type=str, default='per_phrase', 
                        choices=['final_only', 'init_and_final', 'per_phrase', 'final_only_states_only', 'init_and_final_states_only', 'per_phrase_states_only'],
                        help='Style of CLS token placement: final_only (end of scenario), init_and_final (after init and end), or per_phrase (between each phrase)')
    parser.add_argument('--att-only-last-cls', action='store_true', help='Only attend to the last CLS token')
    parser.add_argument('--att-only-last-cls-only', action='store_true', help='Only attend to the last CLS token (and literally nothing else)')

    parser.add_argument('--freeze-position-ids', action='store_true', help='Freeze position ids during training')
    parser.add_argument('--type-ids', type=str, default='none', help='none, rf (refeed), if (init and final), if_rf (init and final with refeed), iaf (init, actions, final), iaf_rf (init, actions, final with refeed)')
    # Model configuration
    parser.add_argument('--hf-model-name', type=str, default='gpt2', help='which huggingface model to use')
    parser.add_argument('--model', type=str, default='gpt2', help='Starting model')
    parser.add_argument('--max-text-len', type=float, default=256, help='maximum text length of the model')

    # Dataset configuration
    parser.add_argument('--dataset', type=str, default='house',
                        help='Dataset to use. Options are "house", "cubes", "abcds".')
    parser.add_argument('--preface-final-state', action='store_true', help='Preface the final state with the initial state')
    parser.add_argument('--n-samples', type=int, default=1024, help='Number of samples to use in training dataset')
    parser.add_argument('--num-workers', type=int, default=4, metavar='N',
                        help='number of workers for pytorch train_dataloader (default: 4)')
    
    # Run configuration
    parser.add_argument('--eval', action='store_true', help='specifies eval run')
    parser.add_argument('--tuning', action='store_true', help='specifies tuning run')
    parser.add_argument('--seed', type=int, default=42, help='Seed')
    parser.add_argument('--gpu', type=str, default='', help='gpu to use')

    # Data and path configuration
    parser.add_argument('--base-dir', type=str, default=Path.cwd(),
                        help='Base directory to save all models, data, tensorboard metrics.')
    parser.add_argument('--data-path', type=str, default='data',
                        help='Path from base_dir to where the expert data is stored')

    args = parser.parse_args()
    args.base_dir = Path(args.base_dir)
    args.device = th.device('cuda' if th.cuda.is_available() else 'cpu')

    if args.dataset == 'house':
        args.d_proj = 256
    elif args.dataset == 'cubes':
        args.d_proj = 128
    elif args.dataset == 'abcds':
        args.d_proj = 16
        args.lr = 0.00003
        args.dr = 0.999992
        args.ws = 4000
    return args, get_nondefault_expname_suffix(args, parser)
