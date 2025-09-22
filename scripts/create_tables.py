import pandas as pd
from collections import OrderedDict
import typing as t
import numpy as np

DATASET_RENAME_MAP = {
    'abcds': 'ABCDs',
    'cubes': 'CUBES',
    'house': 'HOUSE'
}

COMP_SPLITS_MAP = {
    'ABCDs': ['length+1', 'length+2', 'length+3', 'length+4', 'length+5'],
    'CUBES': ['length+1', 'length+2', 'length+3', 'length+4', 'length+5'],
    'HOUSE': ['clean_and_dry_X', 'clean_large_X', 'water_plants_using_X', 'make_iced_coffee_in_X', 'brew_tea_in_X', 'stack_3', 'stack_4', 'cook_X', 'toast_X', 'cook_and_remove_X']
}

CUBES_COMP_SPLITS = ['length+1', 'length+2', 'length+3', 'length+4', 'length+5']
ABCDS_COMP_SPLITS = ['length+1', 'length+2', 'length+3', 'length+4', 'length+5']


def generate_latex_table(csv_paths, target_exp_names, caption, label, filters: t.Dict[str, t.List[str]] = None, model_sizes: t.Dict[str, str] = None):
    """
    Generate a LaTeX table by averaging metric columns over specified identifier columns.
    
    Parameters:
        csv_paths (str or list of str): Path(s) to the CSV file(s).
        target_exp_names (OrderedDict): Mapping of experiment name patterns to display names.
        caption (str): Caption for the LaTeX table.
        label (str): Label for the LaTeX table.
        filters (dict): Filters to apply to the dataframe.
    """
    target_exp_names = {k: f'\\texttt{{{v}}}' for k, v in target_exp_names.items()}
    # Create DataFrame to store results
    plot_df = pd.DataFrame(index=target_exp_names.values())
    plot_df.index.name = 'Model'
    
    # Dictionary to collect results for each experiment across seeds
    results_by_exp = {}
    
    for csv_path in csv_paths:
        dataset = DATASET_RENAME_MAP[csv_path.split('/')[-1].split('.')[0]]
        df = pd.read_csv(csv_path)
        
        # Apply filters if provided
        if filters:
            for filter_key, filter_values in filters.items():
                if filter_key == 'num_samples':
                    df = df[df[filter_key].isin(filter_values + [10])]
                else:
                    df = df[df[filter_key].isin(filter_values)]

        comp_splits = [f'{split}_exact_match' for split in COMP_SPLITS_MAP[dataset]]

        for exp_name in df['exp_name'].unique():
            components = exp_name.split('-')
            if len(components) >= 5:
                components = components[2:-2]
                if 'dp' in components[-1]:
                    components = components[:-1]
                middle_components = '-'.join(components)
                if middle_components in target_exp_names:
                    row_name = target_exp_names[middle_components]
                    
                    # Get all rows for this experiment
                    exp_rows = df[df['exp_name'] == exp_name]
                    
                    # Calculate accuracy for each seed
                    for _, row in exp_rows.iterrows():
                        seed = row['seed']
                        divisor = 100 if 'icl_prompting' in exp_name else 10000
                        accuracy = row[comp_splits].sum() / divisor
                        
                        # Store result by model, dataset, and seed
                        key = (row_name, dataset)
                        if key not in results_by_exp:
                            results_by_exp[key] = []
                        results_by_exp[key].append(accuracy)

    # print(results_by_exp)
    # exit()
    
    # Calculate mean and standard error for each experiment and dataset
    for (row_name, dataset), values in results_by_exp.items():
        if len(values) > 0:
            mean_value = np.mean(values)
            if len(values) > 1:
                std_error = np.std(values, ddof=1) / np.sqrt(len(values))
            else:
                std_error = 0
                
            # Create the column if it doesn't exist
            if dataset not in plot_df.columns:
                plot_df[dataset] = None
                
            # Store as a list or tuple that can be properly assigned to a single cell
            plot_df.at[row_name, dataset] = [mean_value, std_error]
    
    # Reset index to make 'Model' a regular column
    plot_df = plot_df.reset_index()
    
    # Ensure columns are in the desired order
    desired_columns = ['Model']
    if model_sizes is not None:
        desired_columns.append('Size')
    desired_columns.extend(['ABCDs', 'CUBES', 'HOUSE'])
    
    actual_columns = ['Model']
    if model_sizes is not None:
        actual_columns.append('Size')
    actual_columns.extend([col for col in desired_columns[len(actual_columns):] if col in plot_df.columns])
    
    # Add model size column if specified
    if model_sizes is not None:
        plot_df['Size'] = plot_df['Model'].apply(lambda x: model_sizes.get(x.replace('\\texttt{', '').replace('}', ''), ""))
        plot_df['Model'] = plot_df['Model'].apply(lambda x: ''.join(x.split('-')[:-1]) + '}' if len(x.split('-')) > 1 else x)

    
    plot_df = plot_df[actual_columns]
    
    # Create a copy for formatting
    formatted_df = plot_df.copy()
    
    # Format each column with mean and standard error
    for col in ['ABCDs', 'CUBES', 'HOUSE']:
        if col in formatted_df.columns:
            # Find the maximum mean value in the column
            max_val = formatted_df[col].apply(lambda x: x[0] if isinstance(x, (list, tuple)) else float('-inf')).max()
            
            # Format each value with mean ± std_err
            formatted_df[col] = formatted_df[col].apply(
                lambda x: f"\\textbf{{{x[0]*100:.1f} $_{{\\pm {x[1]*100:.1f}}}$}}" if isinstance(x, (list, tuple)) and x[0] == max_val 
                          else f"{x[0]*100:.1f} $_{{\\pm {x[1]*100:.1f}}}$" if isinstance(x, (list, tuple))
                          else "NA"
            )
    
    # Determine the column format based on whether we have size column
    if model_sizes is not None:
        column_format = "| l | c |" + " c |" * (len(actual_columns) - 2)
    else:
        column_format = "| l |" + " c |" * (len(actual_columns) - 1)
    
    # Format as LaTeX table
    latex_table = formatted_df.to_latex(index=False, column_format=column_format, 
                                       caption=caption, label=label, escape=False, position='h')
    
    # Replace booktabs commands with \hline
    latex_table = latex_table.replace('\\toprule', '\\hline')
    latex_table = latex_table.replace('\\midrule', '\\hline')
    latex_table = latex_table.replace('\\bottomrule', '\\hline')
    
    # Move caption and label from top to bottom of table
    caption_line = None
    label_line = None
    lines = latex_table.split('\n')
    
    # Find and extract caption and label
    for i, line in enumerate(lines):
        if '\\begin{table}' in line:
            lines[i] += '\\small\\centering'
        if '\\caption' in line:
            caption_line = line
            lines.pop(i)
            # Check if the next line contains the label
            if i < len(lines) and '\\label' in lines[i]:
                label_line = lines[i]
                lines.pop(i)
            break
    
    if caption_line:
        # Find end of tabular environment
        for i, line in enumerate(lines):
            if '\\end{tabular}' in line:
                lines.insert(i+1, caption_line)
                if label_line:
                    lines.insert(i+2, label_line)
                break
    
    latex_table = '\n'.join(lines)
    
    print('-----\n')
    print(latex_table)
    print('\n-----')


if __name__ == "__main__":

    # prelim seeds: [4118, 8114]
    # Final seeds: [9590, 1282, 5742, 4674, 2921]

    filters = {
        'seed': [9590, 1282, 5742, 4674, 2921],
        'num_samples': [262144]
    }
    # Example with multiple CSV files
    csv_paths = ["../results/cubes.csv","../results/house.csv", "../results/abcds.csv"]


    Q3_target_exp_names = OrderedDict([
        ('pp-fpi', 'Text-Only'),
        ('pp-refeed-fpi', 'RS$_{\\texttt{None}}$'),
        ('pp-cont-refeed-pf-fpi', 'RS$_{\\texttt{Cont}}$'),
        ('pp-mse-refeed-pf-fpi', 'RS$_{\\texttt{MSE}}$'),
        ('pp-rce-refeed-pf-fpi', 'RS$_{\\texttt{RCE}}$'),
        ('pp-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{All3}}$')
    ])
    Q3_caption = "Comparison of alignment losses used in RESEED (RS). \\texttt{All3} indicates a combination of all three alignment losses. Results are the average accuracy and standard error across 5 seeds."
    Q3_label = "tab:RQ3"
    generate_latex_table(csv_paths, Q3_target_exp_names, Q3_caption, Q3_label, filters=filters)

    Q4_target_exp_names = OrderedDict([
        ('f-fpi', 'TO$_{\\texttt{Final}}$'),
        ('i&f-fpi', 'TO$_{\\texttt{Init\&Final}}$'),
        ('pp-fpi', 'TO$_{\\texttt{Per Phrase}}$'),
        ('f-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{Final}}$'),
        ('i&f-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{Init\&Final}}$'),
        ('pp-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{Per Phrase}}$'),

    ])
    Q4_caption = "Comparison of RESEED (RS) and a text-only (TO) baseline with varying [S] token frequencies. Results are the average accuracy and standard error across 5 seeds."
    Q4_label = "tab:RQ4"
    generate_latex_table(csv_paths, Q4_target_exp_names, Q4_caption, Q4_label, filters=filters)

    Q5_target_exp_names = OrderedDict([
        ('pp-fpi', 'Text-Only'),
        ('pp-cont-mse-rce-pf-fpi', 'RS$_{\\texttt{Implicit}}$'),
        ('pp-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{Explicit}}$')
    ])
    Q5_caption = "Comparison of RESEED with and without explicit refeeding. Results are the average accuracy and standard error across 5 seeds."
    Q5_label = "tab:RQ5"
    generate_latex_table(csv_paths, Q5_target_exp_names, Q5_caption, Q5_label, filters=filters)

    Q6_target_exp_names = OrderedDict([
        ('pp-cont-mse-rce-refeed-pf-fpi', 'RESEED'),
        ('icl_prompting-Qwen/Qwen2.5-0.5B-Instruct', 'Qwen2.5-0.5B'),
        ('icl_prompting-Qwen/Qwen2.5-3B-Instruct', 'Qwen2.5-3B'),
        ('icl_prompting-Qwen/Qwen2.5-7B-Instruct', 'Qwen2.5-7B'),
        ('icl_prompting-gpt-4o-mini', 'GPT-4o-mini'),
        ('icl_prompting-gpt-4o', 'GPT-4o-'),
        ('icl_prompting-claude-3-7-sonnet-20250219', 'Claude-3.7'),
    ])

    model_sizes = {
        'RESEED': '84M',
        'Qwen2.5-0.5B': '0.5B',
        'Qwen2.5-3B': '3B',
        'Qwen2.5-7B': '7B',
        'GPT-4o-mini': 'mini',
        'GPT-4o-': ''
        'Claude-3.7': 'Sonnet',
    }
    Q6_caption = "Comparison of RESEED (RS) to modern LLMs. Modern LLMs are provided 10 in-context examples and are evaluated on a subset of 100 examples divided evenly across evaluation splits. Results are the average accuracy and standard error across 5 seeds."
    Q6_label = "tab:RQ6"
    generate_latex_table(csv_paths, Q6_target_exp_names, Q6_caption, Q6_label, filters=filters, model_sizes=model_sizes)

    Appendix_target_exp_names = OrderedDict([
        ('pp-fpi', 'Text-Only'),
        ('pp-cont-mse-rce-refeed-pf-fpi', 'RS$_{\\texttt{Single Pass}}$'),
        ('pp-cont-mse-rce-refeed-pf-fpi-2s', 'RS$_{\\texttt{Separate Passes}}$'),
    ])

    Appendix_caption = "Comparison of RESEED (RS) with and without separate backward passes. Results are the average accuracy and standard error across 5 seeds."
    Appendix_label = "tab:Appendix"
    generate_latex_table(csv_paths, Appendix_target_exp_names, Appendix_caption, Appendix_label, filters=filters)#, training_time=training_time)

