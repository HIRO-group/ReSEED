import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import typing as t
import os
import matplotlib as mpl

# Set the font to Times New Roman for all plots
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman']
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42  # Ensures fonts are embedded properly in the output

# Make sure font settings persist even when seaborn is used
sns.set(style="whitegrid", font_scale=1.2, rc={'font.family': 'serif', 'font.serif': ['Nimbus Roman']})

HOUSE_COMP_SPLITS_LENGTHS = {'clean_and_dry_X': 9, 'clean_large_X': 7, 'water_plants_using_X': 7, 'make_iced_coffee_in_X': 8, 'brew_tea_in_X': 10, 'stack_3': 6, 'stack_4': 8, 'cook_X': 6, 'toast_X': 9, 'cook_and_remove_X': 10}

# Define custom colors for each experiment
EXP_COLORS = {
    'RESEED': '#5f9e6e',      # Green
    'Text-Only': '#dd8452',   #'#b55d60',   # Red 
    'GPT-4o-mini': '#95b4e8', # Light Blue
    'GPT-4o': '#5875a4'       # Blue
}

DATASET_RENAME_MAP = {
    'abcds': 'ABCDs',
    'cubes': 'CUBES',
    'house': 'HOUSE'
}


def create_efficiency_graph_from_csv(csv_filename: str, filters: dict, splits: list[str],
                                     metric_column: str = 'exact_match', 
                                     output_filename: str = 'efficiency_graph.svg',
                                     format: str = 'svg'):

    # Reading data from CSV file
    df = pd.read_csv(csv_filename)

    dataset_type = csv_filename.split('/')[-1].split('.')[0]
    output_filename = f'{dataset_type}_efficiency.{format}'#_{metric_shorthand[metric_column]}'

    # Apply the mask to filter the DataFrame - handle multiple seeds
    filtered_df = df.copy()
    for key, value in filters.items():
        if key == 'seed' and isinstance(value, list):
            # If seeds is a list, filter to include any of those seeds
            filtered_df = filtered_df[filtered_df[key].isin(value)]
        else:
            # Otherwise filter as before
            filtered_df = filtered_df[filtered_df[key] == value]
    
    df = filtered_df

    main_target_exp_names = ['pp-cont-mse-rce-refeed-pf-fpi', 'pp-fpi']
    
    # Filter experiments based on the specified patterns
    filtered_exp_names = []
    for exp_name in df['exp_name'].unique():
        components = exp_name.split('-')
        if len(components) >= 5:  # Ensure enough components to remove first 2 and last 2
            # Extract middle components (remove first 2 and last 2)
            components = components[2:-2]
            if 'dp' in components[-1]:
                components = components[:-1]
            middle_components = '-'.join(components)
            if middle_components in main_target_exp_names:
                filtered_exp_names.append(exp_name)
        
    # Now only use the filtered experiment names
    df = df[df['exp_name'].isin(filtered_exp_names)]

    # Extract the basic experiment pattern (without seed-specific parts)
    df['exp_pattern'] = df['exp_name'].apply(lambda x: '-'.join(x.split('-')[2:-2]))
    
    # Creating a long-form DataFrame with individual data points
    plot_data = []
    
    # Process each row (seed) individually
    for _, row in df.iterrows():
        exp_pattern = row['exp_pattern']
        num_samples = row['num_samples']
        seed = row['seed']
        
        if dataset_type == 'cubes':
            exp_pattern = exp_pattern.replace('-dp128', '')
        if dataset_type == 'abcds':
            exp_pattern = exp_pattern.replace('-dp16', '')

        # Only process patterns that match our target patterns
        if exp_pattern not in main_target_exp_names:
            continue
            
        # Calculate metrics for each split
        split_metrics = []
        for split in splits:
            split_column = f'{split}_{metric_column}'
            if split_column in row and not pd.isna(row[split_column]):
                metric = row[split_column]
                if dataset_type == 'house':
                    divisor = 10 if 'icl' in exp_pattern else 1000
                else:
                    divisor = 20 if 'icl' in exp_pattern else 2000

                split_metrics.append(metric / divisor)
        
        if split_metrics:
            avg_metric = np.mean(split_metrics)
            
            # Map experiment names to the desired display names
            if exp_pattern == 'pp-cont-mse-rce-refeed-pf-fpi':
                display_name = "RESEED"
            elif exp_pattern == 'pp-fpi':
                display_name = "Text-Only"
            else:
                display_name = exp_pattern
            
            # Add one data point for this seed
            plot_data.append({
                'num_samples': num_samples,
                'metric': avg_metric,
                'exp_name': display_name,
                'seed': seed
            })
    
    # Create a DataFrame with individual seed data points
    df_plot = pd.DataFrame(plot_data)
    
    # Now we need to calculate the mean metrics for the efficiency lines and improvements
    # Group by experiment name and sample size to get mean values
    mean_metrics = df_plot.groupby(['exp_name', 'num_samples'])['metric'].mean().reset_index()
    
    # Find the sample size with the biggest difference between experiments
    common_samples = set()
    for exp_name in mean_metrics['exp_name'].unique():
        exp_samples = set(mean_metrics[mean_metrics['exp_name'] == exp_name]['num_samples'])
        if not common_samples:
            common_samples = exp_samples
        else:
            common_samples = common_samples.intersection(exp_samples)
    
    common_samples = sorted(list(common_samples))
    
    max_diff = 0
    anchor_sample = None
    higher_exp = None
    lower_exp = None
    higher_accuracy = None
    lower_accuracy = None
    
    # Find the point with the maximum difference
    for sample in common_samples:
        sample_rows = mean_metrics[mean_metrics['num_samples'] == sample]
        
        # Compare all pairs of experiments at this sample size
        exp_names = sample_rows['exp_name'].unique()
        for i in range(len(exp_names)):
            for j in range(i+1, len(exp_names)):
                exp_name_i = exp_names[i]
                exp_name_j = exp_names[j]
                
                acc_i = sample_rows[sample_rows['exp_name'] == exp_name_i]['metric'].iloc[0]
                acc_j = sample_rows[sample_rows['exp_name'] == exp_name_j]['metric'].iloc[0]
                
                diff = abs(acc_i - acc_j)
                if diff > max_diff:
                    max_diff = diff
                    anchor_sample = sample
                    if acc_i > acc_j:
                        higher_exp, lower_exp = exp_name_i, exp_name_j
                        higher_accuracy, lower_accuracy = acc_i, acc_j
                    else:
                        higher_exp, lower_exp = exp_name_j, exp_name_i
                        higher_accuracy, lower_accuracy = acc_j, acc_i
    
    print(f"Anchor sample with biggest difference: {anchor_sample}")
    print(f"Experiments with biggest difference: {higher_exp} and {lower_exp}")
    print(f"Higher accuracy: {higher_accuracy}")
    print(f"Lower accuracy: {lower_accuracy}")
    
    # The anchor point is now on the lower-performing experiment
    # Get data for higher performing experiment across all sample sizes
    higher_exp_data = mean_metrics[mean_metrics['exp_name'] == higher_exp].sort_values('num_samples')
    higher_model_accs = higher_exp_data['metric'].tolist()
    higher_samples = higher_exp_data['num_samples'].tolist()
    
    # Find sample sizes smaller than the anchor sample
    prior_samples = [s for s in higher_samples if s < anchor_sample]
    prior_indices = [higher_samples.index(s) for s in prior_samples]
    
    # Calculate the leftward intersection point (where higher model achieves lower model's accuracy with fewer samples)
    left_intersect_sample = None
    if prior_indices:
        # Start from the largest prior sample and work backwards
        for i in reversed(prior_indices):
            if i < len(higher_model_accs) - 1:  # Make sure there's a next point to interpolate from
                next_i = i + 1
                if (higher_model_accs[i] <= lower_accuracy <= higher_model_accs[next_i] or 
                    higher_model_accs[i] >= lower_accuracy >= higher_model_accs[next_i]):
                    
                    # Linear interpolation to find intersection point
                    left_intersect_sample = higher_samples[i] + (higher_samples[next_i] - higher_samples[i]) * (
                            (lower_accuracy - higher_model_accs[i]) / (
                                higher_model_accs[next_i] - higher_model_accs[i]))
                    break
    
    print(f"Left intersection sample: {left_intersect_sample}")
    
    # The upward intersection is simply the higher model's accuracy at the anchor sample
    up_intersect_accuracy = None
    for i in range(len(higher_samples)):
        if higher_samples[i] == anchor_sample:
            up_intersect_accuracy = higher_model_accs[i]
            break
    
    print(f"Upward intersection accuracy: {up_intersect_accuracy}")
    
    # Calculate improvement factors
    if left_intersect_sample:
        horizontal_improvement = anchor_sample / left_intersect_sample
    else:
        horizontal_improvement = None
        
    if up_intersect_accuracy:
        vertical_improvement = up_intersect_accuracy / lower_accuracy
    else:
        vertical_improvement = None
    
    # Plotting with Seaborn - UPDATED FOR DENSER GRAPH
    plt.figure(figsize=(9, 5))  # Smaller figure size for denser plot
    sns.set(style="whitegrid", font_scale=1.2, rc={'font.family': 'serif', 'font.serif': ['Nimbus Roman']})

    # Create a custom palette for the experiments that exist in our data
    unique_exp_names = df_plot['exp_name'].unique()
    custom_palette = {exp: EXP_COLORS[exp] for exp in unique_exp_names if exp in EXP_COLORS}

    # Create a line plot with markers, thicker lines, and built-in error bars
    line_plot = sns.lineplot(
        x='num_samples', 
        y='metric', 
        hue='exp_name', 
        hue_order=["Text-Only", "RESEED"],  # Set legend order
        style='exp_name', 
        markers=True, 
        dashes=False, 
        data=df_plot, 
        linewidth=4,  # Thicker lines for main experiments
        markersize=10,
        palette=custom_palette,
        errorbar='se' if 'seed' in filters and isinstance(filters['seed'], list) and len(filters['seed']) > 1 else None
    )
    
    # Adding horizontal line from left intersection point to the anchor point (on worse model)
    if left_intersect_sample:
        plt.hlines(lower_accuracy, xmin=left_intersect_sample, xmax=anchor_sample, colors='gray', linestyles='dashed')

    # Adding vertical line from anchor point up to the better model's performance at the same sample size
    if up_intersect_accuracy:
        plt.vlines(anchor_sample, ymin=lower_accuracy, ymax=up_intersect_accuracy, colors='gray',
                  linestyles='dashed')

    # Annotating the plot with improvement factors - larger font
    if horizontal_improvement is not None:
        horizontal_annotation = f'{horizontal_improvement:.2f}x'
        plt.text((left_intersect_sample + anchor_sample) / 2, lower_accuracy, horizontal_annotation,
                verticalalignment='bottom', horizontalalignment='center', fontsize=14, color='black',
                bbox=dict(facecolor='white', alpha=0.7))

    if vertical_improvement is not None:
        vertical_annotation = f'{vertical_improvement:.2f}x'
        plt.text(anchor_sample, (lower_accuracy + up_intersect_accuracy) / 2, vertical_annotation,
                verticalalignment='center', horizontalalignment='right', fontsize=14, color='black',
                bbox=dict(facecolor='white', alpha=0.7))

    # Adding titles and labels - increased font sizes
    line_plot.set_title(f'{DATASET_RENAME_MAP[dataset_type]} Efficiency Curve', fontsize=18)
    line_plot.set_xlabel('Number of Training Samples', fontsize=16)
    line_plot.set_ylabel(f'{metric_column.replace("_", " ").title()}', fontsize=16)
    line_plot.legend(title='Legend', fontsize=12)
    
    # Adjust tick label size
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    # Set X axis to log scale with base 2
    plt.xscale('log', base=2)

    # Create the graphs directory if it doesn't exist
    graphs_dir = os.path.join('./graphs/')
    os.makedirs(graphs_dir, exist_ok=True)
    
    # Update the output path to save in the graphs subfolder
    output_path = os.path.join(graphs_dir, os.path.basename(output_filename))
    
    # Save the plot with minimal margins
    plt.tight_layout(pad=0.5)  # Reduce padding
    plt.savefig(output_path, format=format, bbox_inches='tight')
    plt.close()


def create_generalization_graph_from_csv(csv_filename: str, filters: dict, splits: list[str], metric_column: str = 'exact_match', 
                                         num_samples: int = 500,
                                         format: str = 'svg'):
    """
    Create a graph that shows the generalization of the model across different splits.
    If dataset name is 'cubes' or 'abcds', then compare splits using a line chart.
    If dataset name is 'house', then compare splits using a bar chart, sorted by task length.
    Use experiment where num_samples is equal to the specified number.
    """    
    # Reading data from CSV file
    df = pd.read_csv(csv_filename)

    # Apply the mask to filter the DataFrame - handle multiple seeds
    filtered_df = df.copy()
    for key, value in filters.items():
        if key == 'seed' and isinstance(value, list):
            # If seeds is a list, filter to include any of those seeds
            filtered_df = filtered_df[filtered_df[key].isin(value)]
        else:
            # Otherwise filter as before
            filtered_df = filtered_df[filtered_df[key] == value]

    # Filter for experiments with the specified number of samples
    filtered_df = filtered_df[filtered_df['num_samples'].isin([10,num_samples])]
    
    if filtered_df.empty:
        print(f"Warning: No data found with {num_samples} samples. Using all available data.")
        filtered_df = df
    
    df = filtered_df


    # Rest of the filtering code is the same
    main_target_exp_names = ['pp-cont-mse-rce-refeed-pf-fpi', 'pp-fpi']#, 'icl_prompting-gpt-4o-mini', 'icl_prompting-gpt-4o']
    secondary_target_exp_names = ['icl_prompting-gpt-4o-mini', 'icl_prompting-gpt-4o']
    
    # Filter experiments based on the specified patterns
    filtered_exp_names = []
    for exp_name in df['exp_name'].unique():
        components = exp_name.split('-')
        if len(components) >= 5:  # Ensure enough components to remove first 2 and last 2
            # Extract middle components (remove first 2 and last 2)
            components = components[2:-2]
            if 'dp' in components[-1]:
                components = components[:-1]
            middle_components = '-'.join(components)
            if middle_components in main_target_exp_names or middle_components in secondary_target_exp_names:
                filtered_exp_names.append(exp_name)
    
    # Now only use the filtered experiment names
    df = df[df['exp_name'].isin(filtered_exp_names)]

    # Determine dataset type from filename or data
    if 'cubes' in csv_filename.lower():
        dataset_type = 'cubes'
    elif 'abcds' in csv_filename.lower():
        dataset_type = 'abcds'
    elif 'house' in csv_filename.lower():
        dataset_type = 'house'
    else:
        dataset_type = 'unknown'
        splits = ['test', 'length+1', 'length+2', 'length+3', 'length+4', 'length+5']

    metric_shorthand = {
        'exact_match': 'em',
        'partial_match_f1': 'pmf1',
    }
    output_filename = f'{dataset_type}_generalization.{format}'#_{num_samples}_{metric_shorthand[metric_column]}'
    
    # Extract the basic experiment pattern without seed-specific parts
    df['exp_pattern'] = df['exp_name'].apply(lambda x: '-'.join(x.split('-')[2:-2]))
    
    # Create a dictionary to store data for plotting with means and std errors
    data = {
        'split': [],
        'metric': [],
        'exp_name': [],
        'exp_type': []  # Add type to distinguish main vs secondary
    }
    
    # For each experiment pattern, collect performance across splits and seeds
    for exp_pattern in df['exp_pattern'].unique():
        pattern_data = df[df['exp_pattern'] == exp_pattern]

        if dataset_type == 'cubes':
            exp_pattern = exp_pattern.replace('-dp128', '')
        if dataset_type == 'abcds':
            exp_pattern = exp_pattern.replace('-dp16', '')

        # Determine if this is a main or secondary experiment
        if exp_pattern in main_target_exp_names:
            exp_type = 'main'
        elif exp_pattern in secondary_target_exp_names:
            exp_type = 'secondary'
        else:
            continue  # Skip other patterns
            
        # Special handling for HOUSE dataset
        if dataset_type == 'house':
            # For each split, collect values across seeds
            for split in splits:
                split_col = f"{split}_{metric_column}"
                
                if split_col in pattern_data.columns:
                    # Get values for this split across all seeds
                    values = pattern_data[split_col].dropna()
                    
                    # Process each individual value
                    for value in values:
                        # Get the length for this split
                        length = HOUSE_COMP_SPLITS_LENGTHS.get(split, 0)
                        
                        # Create split name based on length
                        split_name = f'length+{length-5}' if length > 5 else 'test'

                        divisor = 10 if 'icl' in exp_pattern else 1000
                        
                        # Map experiment pattern to display name
                        if exp_pattern == 'pp-cont-mse-rce-refeed-pf-fpi':
                            display_name = "RESEED"
                        elif exp_pattern == 'pp-fpi':
                            display_name = "Text-Only"
                        elif exp_pattern in secondary_target_exp_names:
                            display_name = exp_pattern.replace('icl_prompting-', '').replace('gpt', 'GPT')
                        else:
                            display_name = exp_pattern
                        
                        # Add to data dictionary - one row per measurement
                        data['split'].append(split_name)
                        data['metric'].append(value / divisor)
                        data['exp_name'].append(display_name)
                        data['exp_type'].append(exp_type)
        else:
            # Original handling for other datasets
            for split in splits:
                split_col = f"{split}_{metric_column}"
                
                if split_col in pattern_data.columns:
                    # Get values for this split across all seeds
                    values = pattern_data[split_col].dropna()

                    divisor = 20 if 'icl' in exp_pattern else 2000

                    # Process each individual value
                    for value in values:
                        # Map experiment pattern to display name
                        if exp_pattern == 'pp-cont-mse-rce-refeed-pf-fpi':
                            display_name = "RESEED"
                        elif exp_pattern == 'pp-fpi':
                            display_name = "Text-Only"
                        elif exp_pattern in secondary_target_exp_names:
                            display_name = exp_pattern.replace('icl_prompting-', '').replace('gpt', 'GPT')
                        else:
                            display_name = exp_pattern
                        
                        # Add to data dictionary - one row per measurement
                        data['split'].append(split)
                        data['metric'].append(value / divisor)
                        data['exp_name'].append(display_name)
                        data['exp_type'].append(exp_type)
    
    # Create DataFrame for plotting
    plot_df = pd.DataFrame(data)
    
    # Define custom sort order for splits
    split_order = ['length+1', 'length+2', 'length+3', 'length+4', 'length+5']
    
    # Create a mapping from length+n format to numeric values
    split_display_mapping = {
        'length+1': '6',
        'length+2': '7', 
        'length+3': '8',
        'length+4': '9',
        'length+5': '10',
        'test': 'test'  # Keep test as is
    }
    
    # Convert split column to categorical with custom ordering
    plot_df['split'] = pd.Categorical(plot_df['split'], categories=split_order, ordered=True)
    # Sort by the categorical order
    plot_df = plot_df.sort_values('split')
    
    # Create a new column for display labels
    plot_df['display_split'] = plot_df['split'].map(split_display_mapping)
    
    # Check if there are exactly two experiments after filtering
    unique_experiments = plot_df['exp_name'].unique()
    show_improvement = len(unique_experiments) == 2
    
    # Create plot with error bars
    plt.figure(figsize=(9, 5))
    sns.set(style="whitegrid", font_scale=1.2, rc={'font.family': 'serif', 'font.serif': ['Nimbus Roman']})
    
    # Split data into main and secondary experiments
    main_df = plot_df[plot_df['exp_type'] == 'main']
    secondary_df = plot_df[plot_df['exp_type'] == 'secondary']

    # Define the order for the experiments to appear in the legend
    exp_order = ['Text-Only', 'RESEED', 'GPT-4o-mini', 'GPT-4o']
    
    # Determine the type of plot based on the dataset
    if dataset_type == 'house':
        # Combine main and secondary dataframes
        combined_df = pd.concat([main_df, secondary_df])
        
        # Filter to only include experiment names that actually exist in our data
        filtered_exp_order = [exp for exp in exp_order if exp in combined_df['exp_name'].unique()]
        
        # Create a custom palette dictionary with only the experiments that exist in the data
        custom_palette = {exp: EXP_COLORS[exp] for exp in filtered_exp_order if exp in EXP_COLORS}
        
        # Create a single barplot with hue to naturally group the bars
        plot = sns.barplot(
            x='display_split',  # Use the mapped labels 
            y='metric', 
            hue='exp_name', 
            hue_order=filtered_exp_order,  # Specify the order of experiments
            palette=custom_palette,  # Use custom colors
            data=combined_df, 
            errorbar='se' if 'seed' in filters and isinstance(filters['seed'], list) and len(filters['seed']) > 1 else None,
            width=0.7,
            saturation=1
        )
        
        # Add hatching to GPT model bars
        # ax = plt.gca()
        # # Get the bars and apply hatching to GPT models
        # for i, bar in enumerate(ax.patches):
        #     group_idx = i // 5  # Which group (split)
        #     if group_idx in [2, 3]:
        #         bar.set_hatch('oooo')  # Hatch pattern for GPT models
        #         bar.set_edgecolor('white')  # Make the hatch more visible
    else:
        # Line plot with error bars for other datasets
        combined_df = pd.concat([main_df, secondary_df])

        # Filter to only include experiment names that actually exist in our main data
        filtered_main_exp_order = [exp for exp in exp_order if exp in combined_df['exp_name'].unique()]
        
        # Create a custom palette dictionary with only the experiments that exist in the data
        main_custom_palette = {exp: EXP_COLORS[exp] for exp in filtered_main_exp_order if exp in EXP_COLORS}
        
        plot = sns.lineplot(
            x='display_split',  # Use the mapped labels
            y='metric', 
            hue='exp_name', 
            hue_order=filtered_main_exp_order,  # Specify the order of experiments
            palette=main_custom_palette,  # Use custom colors
            style='exp_name',
            markers=True, 
            dashes=False, 
            data=combined_df, 
            linewidth=4,  # Thicker lines for main experiments
            markersize=10,
            errorbar='se' if 'seed' in filters and isinstance(filters['seed'], list) and len(filters['seed']) > 1 else None
        )
    
    # Add percentage improvement annotations if there are exactly two main experiments
    main_exps = main_df['exp_name'].unique() if not main_df.empty else []
    show_improvement = len(main_exps) == 2
    
    if show_improvement:
        exp1, exp2 = main_exps
        
        # Ensure exp1 is 'Text-only' and exp2 is 'RESEED' for consistent improvement calculation
        if exp1 == "RESEED" and exp2 == "Text-Only":
            exp1, exp2 = exp2, exp1
        
        # Get data for each experiment - group by split to ensure one value per split
        exp1_df = plot_df[plot_df['exp_name'] == exp1].groupby('split')['metric'].mean().reset_index()
        exp2_df = plot_df[plot_df['exp_name'] == exp2].groupby('split')['metric'].mean().reset_index()
        
        # Convert to dictionaries for easier lookup
        exp1_data = dict(zip(exp1_df['split'], exp1_df['metric']))
        exp2_data = dict(zip(exp2_df['split'], exp2_df['metric']))
        
        # Find common splits
        common_splits = list(set(exp1_data.keys()) & set(exp2_data.keys()))
        
        # Add annotations for percentage improvement
        for split in common_splits:
            value1 = exp1_data[split]
            value2 = exp2_data[split]
            
            # Calculate improvement factor
            if value1 != 0:  # Avoid division by zero
                improvement_factor = value2 / value1
                
                # Get x position (index of the split in the plot)
                x_pos = list(plot.get_xticklabels())
                # Map the original split to its display version
                display_value = split_display_mapping.get(split, split)
                x_index = next((i for i, label in enumerate(x_pos) if label.get_text() == display_value), 0)
                
                # For barplots, calculate the actual x positions of the bars
                if dataset_type == 'house':
                    # Get information about the plot
                    ax = plt.gca()
                    
                    # Get all patches (bars) from the plot
                    bars = [p for p in ax.patches]
                    
                    # Find the specific bars for this split and the two experiments
                    text_only_bar = None
                    reseed_bar = None
                    
                    for bar in bars:
                        # Get the center x position of this bar
                        bar_x = bar.get_x() + bar.get_width()/2
                        # Check if this bar is for the current split
                        if abs(bar_x - x_index) < 0.4:  # Allow some tolerance
                            # Now determine which experiment this is for based on height
                            if abs(bar.get_height() - value1) < 0.001 and exp1 == "Text-Only":
                                text_only_bar = bar
                            elif abs(bar.get_height() - value2) < 0.001 and exp2 == "RESEED":
                                reseed_bar = bar
                    
                    # If we found both bars, place annotation between them
                    if text_only_bar and reseed_bar:
                        # Use the actual bar positions for the connecting line
                        bar1_x = text_only_bar.get_x() + text_only_bar.get_width()/2
                        bar2_x = reseed_bar.get_x() + reseed_bar.get_width()/2
                        
                        # Position the annotation between the two bars
                        x_mid = (bar1_x + bar2_x) / 2
                        y_pos = (value1 + value2) / 2
                        
                        plt.annotate(f"{improvement_factor:.2f}x", 
                                    xy=(x_mid, y_pos),
                                    textcoords='offset points',
                                    xytext=(0, 0),  # No offset
                                    ha='center', 
                                    va='center',
                                    fontsize=14,
                                    bbox=dict(facecolor='white', alpha=0.7, pad=3))
                        
                        # Just draw a single connecting line between the bars
                        plt.plot([bar1_x, bar2_x], [value1, value2], 'k--', alpha=0.6, linewidth=1.5)
                else:
                    # For line plots, keep the original positioning
                    y_pos = (value1 + value2) / 2
                    plt.annotate(f"{improvement_factor:.2f}x", 
                                xy=(x_index, y_pos),
                                textcoords='offset points',
                                xytext=(0, 0),  # No offset
                                ha='center', 
                                va='center',
                                fontsize=14,  # Larger font
                                bbox=dict(facecolor='white', alpha=0.7, pad=3))
                    
                    # Add a vertical line showing the gap
                    plt.plot([x_index, x_index], [value1, value2], 
                            'k--', alpha=0.6, linewidth=1.5)  # Slightly more visible

    # Add titles and labels - increased font sizes
    plt.title(f'{DATASET_RENAME_MAP[dataset_type]} Length Generalization', fontsize=18)
    plt.xlabel('Instruction Length', fontsize=16)
    plt.ylabel(f'{metric_column.replace("_", " ").title()}', fontsize=16)
    plt.legend(title='Legend', fontsize=12)
    
    # Improve x-axis readability with larger fonts
    plt.xticks(rotation=0, fontsize=14)
    plt.yticks(fontsize=14)
    
    # Create the graphs directory if it doesn't exist
    graphs_dir = os.path.join('./graphs/')
    os.makedirs(graphs_dir, exist_ok=True)
    
    # Update the output path to save in the graphs subfolder
    output_path = os.path.join(graphs_dir, os.path.basename(output_filename))
    
    # Save the plot with minimal margins
    plt.tight_layout(pad=0.5)  # Reduce padding
    plt.savefig(output_path, format=format, bbox_inches='tight')
    plt.close()
    
    print(f"Generalization graph saved to {output_path}")


if __name__ == "__main__":

    house_comp_splits = ['clean_and_dry_X', 'clean_large_X', 'water_plants_using_X', 'make_iced_coffee_in_X', 'brew_tea_in_X', 'stack_3', 'stack_4', 'cook_X', 'toast_X', 'cook_and_remove_X']
    
    cubes_comp_splits = ['length+1', 'length+2', 'length+3', 'length+4', 'length+5']
    abcds_comp_splits = ['length+1', 'length+2', 'length+3', 'length+4', 'length+5']

    filters = {
        'seed': [9590, 1282, 5742, 4674, 2921],  # Now a list of seeds
        # 'cls_method': 'refeed',
    }
    
    # Example usage
    create_efficiency_graph_from_csv('../results/cubes.csv', filters, cubes_comp_splits, 'exact_match')
    create_generalization_graph_from_csv('../results/cubes.csv', filters, cubes_comp_splits, 'exact_match', 262144)

    create_efficiency_graph_from_csv('../results/abcds.csv', filters, abcds_comp_splits, 'exact_match')
    create_generalization_graph_from_csv('../results/abcds.csv', filters, abcds_comp_splits, 'exact_match', 262144)

    create_efficiency_graph_from_csv('../results/house.csv', filters, house_comp_splits, 'exact_match')
    create_generalization_graph_from_csv('../results/house.csv', filters, house_comp_splits, 'exact_match', 262144)


