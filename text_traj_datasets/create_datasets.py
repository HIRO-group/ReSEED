if __name__ == '__main__':
    from text_traj_datasets.house_dataset.house_dataset import HOUSEDataset
    from text_traj_datasets.cubes_dataset.cubes_dataset import CUBESDataset
    from text_traj_datasets.abcds_dataset.abcds_dataset import ABCDsDataset

    from reseed.arguments import get_arguments
    from reseed.modelling.utils import get_tokenizer, set_all_seeds

    args, _ = get_arguments()
    set_all_seeds(args.seed)

    tokenizer = get_tokenizer(args)

    dataset = ABCDsDataset(tokenizer, args, force_create=True)
    dataset = CUBESDataset(tokenizer, args, force_create=True)
    dataset = HOUSEDataset(tokenizer, args, force_create=True)

