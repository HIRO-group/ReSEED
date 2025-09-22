from reseed.arguments import get_arguments
from reseed.trainer import ConceptTrainer
from reseed.personal_keys import WANDB_ENTITY
from reseed.modelling.utils import get_tokenizer, set_all_seeds
from text_traj_datasets import ABCDsDataset, CUBESDataset, HOUSEDataset

import gc
import os

import torch as th

import wandb

TESTING = False  # Set to true to run in testing mode
if TESTING:
    th.autograd.set_detect_anomaly(True)

def run(tokenizer, dataset, starting_model, exp_name, group_name, args, evaluate=False):

    # mem = th.cuda.mem_get_info()
    # print(f"MEM FREE: {mem[0]}, MEM TOTAL: {mem[1]}")

    trainer = ConceptTrainer(tokenizer, dataset, starting_model, exp_name, args)
    model = trainer.model

    wandb_mode = 'disabled' if (TESTING or WANDB_ENTITY is None) else 'online'
    run = wandb.init(project='reseed', entity=WANDB_ENTITY, dir=str(args.base_dir / 'wandb'),
                     reinit=True, name=exp_name, group=group_name, mode=wandb_mode, config=vars(args))
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n\n ##### Training {model.name} with {trainable_params} parameters on dataset {dataset.name} ##### \n\n')

    num_epochs = 3 if TESTING else int(dataset.get_epochs(evaluate))

    trainer.train_model(num_epochs, zero_shot=False)
    run.finish()

if __name__ == '__main__':
    args, exp_name_suffix = get_arguments()
    set_all_seeds(args.seed)
    tokenizer = get_tokenizer(args)

    evaluate = True
    if args.dataset == 'abcds':
        dataset = ABCDsDataset(tokenizer, args)
    elif args.dataset == 'cubes':
        dataset = CUBESDataset(tokenizer, args)
    elif args.dataset == 'house':
        dataset = HOUSEDataset(tokenizer, args)

    exp_name = f'{dataset.name.split("_")[0]}_{args.n_samples}'
    group_name = f'{args.dataset}_final_exp_s{args.seed}'
    if args.tuning:
        group_name += f'_tuning'

    if args.model == 'none':
        starting_model = (None, None)
    else:
        starting_model = (args.model, 'base_hf')
        exp_name += f'-{args.model}'

    losses_to_use = ['clm']

    cls_style_shorthand = {'final_only': 'f', 'init_and_final': 'i&f', 'per_phrase': 'pp', 'final_only_states_only': 'f_s', 'init_and_final_states_only': 'i&f_s', 'per_phrase_states_only': 'pp_s'}
    exp_name += f'-{cls_style_shorthand[args.cls_style]}'

    if args.cont:
        exp_name += '-cont'

    if args.mse:
        exp_name += '-mse'

    if args.rce:
        exp_name += '-rce'

    if args.kl:
        exp_name += '-kl'

    if args.cls_method != 'none':
        exp_name += f'-{args.cls_method}'

    if args.traj_loss != 'none':
        exp_name += f'-{args.traj_loss}'

    if args.cont or args.mse or args.rce or 'oracle' in args.cls_method:
        exp_name += f'-{args.ae_training}'
    if args.freeze_position_ids:
        exp_name += f'-fpi'
    if args.type_ids != 'none':
        exp_name += f'-ti_{args.type_ids}'
    if args.att_only_last_cls:
        exp_name += '-aolc'
    if args.att_only_last_cls_only:
        exp_name += '-aolc!'
    if args.use_rnn:
        exp_name += '-rnn'
    if args.variational:
        exp_name += '-var'
    if args.preface_final_state:
        exp_name += '-pfs'
    if args.two_step:
        exp_name += '-2s'

    exp_name += exp_name_suffix
    if args.gpu != '':
        exp_name += f'-{args.gpu}'

    exp_name += f'-s{args.seed}'

    run(tokenizer, dataset, starting_model, exp_name, group_name, args, evaluate=False)
