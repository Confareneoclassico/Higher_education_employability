"""
This script performs a Monte Carlo simulation using Sobol sequences to analyze the relationship
between university costs and employability rankings. It includes Sobol' first- and total-order
sensitivity indices computation using SALib.

ENHANCEMENT: Added analysis of correlation between randomized employability scores and 
share of public financing for European universities.
"""

import pandas as pd
from scipy.stats import qmc
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from SALib.sample.sobol import sample
from SALib.analyze import sobol
import warnings
import seaborn as sns
warnings.filterwarnings("ignore")
from cycler import cycler

# Custom configuration with 18 unique combinations
markers = ['o', 'v', '^', '<', '>', 's', 'p', 'P', '*', 
           'h', 'H', 'D', 'd', 'X', 'x', '+', '|', '_']
line_styles = ['-', '--', '-.', ':'] * 5  # Recycle 4 styles
colors = plt.cm.tab20.colors[:18]  # First 18 colors from tab20

# Create custom property cycler
custom_cycler = cycler(color=colors) + cycler(linestyle=line_styles[:18]) + cycler(marker=markers)

def generate_sobol_samples(num_dimensions, num_samples):
    """
    Generates Sobol sequence samples for Monte Carlo simulation.

    Args:
        num_dimensions (int): The number of dimensions for the Sobol sequence.
        num_samples (int): The number of samples to generate (must be a power of 2).

    Returns:
        numpy.ndarray: An array of Sobol sequence samples.
    """
    sampler = qmc.Sobol(d=num_dimensions, scramble=False)
    sample = sampler.random_base2(m=int(np.log2(num_samples)))
    return sample

def explore_data(file_path, funding_data=False):
    """
    Loads and explores the university dataset, converting relevant columns to numeric.

    Args:
        file_path (str): The path to the CSV data file.
        funding_data (bool): Whether this is the public funding dataset (different columns).
        
    Returns:
        pandas.DataFrame: The processed DataFrame.
    """
    df = pd.read_csv(file_path)
    
    # Common columns to convert for both datasets
    employability_cols = [
        'erscore', 'aoscore', 'pescore', 'ecscore', 'gescore'
    ]
    for col in employability_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    if not funding_data:
        # Columns specific to the cost dataset
        tuition_cols = [
            'bachelornational_min_usd', 'bachelornational_max_usd', 'bachelornational_avg_usd',
            'masternational_min_usd', 'masternational_max_usd', 'masternational_avg_usd',
            'bachelorinternational_min_usd', 'bachelorinternational_max_usd', 'bachelorinternational_avg_usd',
            'masterinternational_min_usd', 'masterinternational_max_usd', 'masterinternational_avg_usd'
        ]
        for col in tuition_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        housing_cols = [
            'housing_studio_city_min_usd', 'housing_studio_city_max_usd', 'housing_studio_city_avg_usd',
            'housing_1br_suburb_min_usd', 'housing_1br_suburb_max_usd', 'housing_1br_suburb_avg_usd',
            'housing_2br_city_min_usd', 'housing_2br_city_max_usd', 'housing_2br_city_avg_usd',
            'housing_2br_suburb_min_usd', 'housing_2br_suburb_max_usd', 'housing_2br_suburb_avg_usd'
        ]
        for col in housing_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    else:
        # Columns specific to the funding dataset
        df['pub_funding1'] = pd.to_numeric(df['pub_funding1'], errors='coerce')

    return df

# def filter_european_universities(df):
#     """
#     Filters the dataset to include only European universities with valid public funding data.
    
#     Args:
#         df (pandas.DataFrame): The full dataset.
        
#     Returns:
#         pandas.DataFrame: Filtered dataset with European universities.
#     """
#     # Define European countries (you may need to adjust this list based on your data)
#     european_countries = [
#         'Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czech Republic', 
#         'Denmark', 'Estonia', 'Finland', 'France', 'Germany', 'Greece', 
#         'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg', 
#         'Malta', 'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia', 
#         'Slovenia', 'Spain', 'Sweden', 'United Kingdom', 'Norway', 'Switzerland',
#         'Iceland', 'Liechtenstein', 'Monaco', 'Andorra', 'San Marino', 'Vatican City'
#     ]
    
#     # Filter for European universities with valid public funding data
#     european_df = df[
#         (df['country'].isin(european_countries)) & 
#         (df['pub_funding1'].notna()) &
#         (df['pub_funding1'] >= 0) &  # Ensure non-negative values
#         (df['pub_funding1'] <= 1)    # Ensure it's a proper share (0-1)
#     ].copy()
    
#     print(f"Filtered to {len(european_df)} European universities with valid public funding data")
#     print(f"Countries included: {sorted(european_df['country'].unique())}")
#     print(f"Public funding share range: {european_df['pub_funding1'].min():.3f} - {european_df['pub_funding1'].max():.3f}")
    
#     return european_df

def get_random_value_from_range(min_val, max_val, sobol_sample):
    """
    Maps a Sobol sample (0-1) to a value within a specified min-max range.

    Args:
        min_val (float): The minimum value of the range.
        max_val (float): The maximum value of the range.
        sobol_sample (float): A Sobol sequence sample between 0 and 1.

    Returns:
        float: The mapped value within the range.
    """
    return min_val + (max_val - min_val) * sobol_sample

def calculate_tuition_fee(row, student_type, degree_level, sobol_sample):
    """
    Calculates a randomized tuition fee based on student type, degree level, and a Sobol sample.

    Args:
        row (pandas.Series): The university row from the DataFrame.
        student_type (str): 'national' or 'international'.
        degree_level (str): 'bachelor' or 'master'.
        sobol_sample (float): A Sobol sequence sample for randomization.

    Returns:
        float: The randomized tuition fee.
    """
    if student_type == 'national' and degree_level == 'bachelor':
        min_col = 'bachelornational_min_usd'
        max_col = 'bachelornational_max_usd'
    elif student_type == 'national' and degree_level == 'master':
        min_col = 'masternational_min_usd'
        max_col = 'masternational_max_usd'
    elif student_type == 'international' and degree_level == 'bachelor':
        min_col = 'bachelorinternational_min_usd'
        max_col = 'bachelorinternational_max_usd'
    elif student_type == 'international' and degree_level == 'master':
        min_col = 'masterinternational_min_usd'
        max_col = 'masterinternational_max_usd'
    else:
        raise ValueError("Invalid student type or degree level")

    min_val = row[min_col]
    max_val = row[max_col]

    if pd.isna(min_val) or pd.isna(max_val):
        return 0

    return get_random_value_from_range(min_val, max_val, sobol_sample)

def calculate_living_cost(row, sobol_sample):
    """
    Calculates a randomized annual living cost based on a Sobol sample.

    Args:
        row (pandas.Series): The university row from the DataFrame.
        sobol_sample (float): A Sobol sequence sample for randomization.

    Returns:
        float: The randomized annual living cost.
    """
    min_col = 'absolute_col_usd_2023_min'
    max_col = 'absolute_col_usd_2023_max'

    min_val = row[min_col]
    max_val = row[max_col]

    if pd.isna(min_val) or pd.isna(max_val):
        return 0

    monthly_cost = get_random_value_from_range(min_val, max_val, sobol_sample)
    return monthly_cost * 12  # Annual cost

def calculate_housing_cost(row, housing_type, sobol_sample):
    """
    Calculates a randomized housing cost based on housing type and a Sobol sample.

    Args:
        row (pandas.Series): The university row from the DataFrame.
        housing_type (str): Type of housing (e.g., 'studio_city', '1br_suburb').
        sobol_sample (float): A Sobol sequence sample for randomization.

    Returns:
        float: The randomized housing cost.
    """
    if housing_type == 'studio_city':
        min_col = 'housing_studio_city_min_usd'
        max_col = 'housing_studio_city_max_usd'
    elif housing_type == '1br_suburb':
        min_col = 'housing_1br_suburb_min_usd'
        max_col = 'housing_1br_suburb_max_usd'
    elif housing_type == '2br_suburb':
        min_col = 'housing_2br_suburb_min_usd'
        max_col = 'housing_2br_suburb_max_usd'
    elif housing_type == '2br_city':
        min_col = 'housing_2br_city_min_usd'
        max_col = 'housing_2br_city_max_usd'
    else:
        raise ValueError("Invalid housing type")

    min_val = row[min_col]
    max_val = row[max_col]

    if pd.isna(min_val) or pd.isna(max_val):
        return 0

    return get_random_value_from_range(min_val, max_val, sobol_sample)

def calculate_employability_score(row, df_full, idx, mean_type='arithmetic',
                                  exclude_component=None, custom_weights=None,
                                  sobol_samples=None):
    """
    Computes an employability score, imputing missing component scores.

    Args:
        row: The current row from the dataframe (the university row).
        df_full: The full dataframe (used for imputation).
        idx: Index of the current university.
        mean_type: 'arithmetic' or 'geometric'.
        exclude_component: Optional component to exclude from the score.
        custom_weights: Optional custom weight dictionary.
        sobol_samples: List of 5 Sobol samples (used only if imputation_method == 'uniform').
    """
    scores = []
    current_weights = []

    components = {
        'erscore': 0.30,  # reputation among employers
        'aoscore': 0.20,  # alumni outcomes
        'pescore': 0.25,  # partnerships with employers
        'ecscore': 0.15,  # employers' presence on campus
        'gescore': 0.10   # graduate employment rate
    }

    max_value = {
        'erscore': 25.3,  # reputation among employers
        'aoscore': 24.5,  # alumni outcomes
        'pescore': 43.6,  # partnerships with employers
        'ecscore': 44.1,  # employers' presence on campus
        'gescore': 60.1   # graduate employment rate
    }

    if sum(custom_weights) > 0:
        # Normalize custom weights if they don't sum to 1
        total_weight = sum(custom_weights)
        custom_weights = dict(zip(components.keys(), custom_weights))
        if total_weight != 1.0:
            custom_weights = {k: v / total_weight for k, v in custom_weights.items()}
        weights = custom_weights
    else:
        weights = components

    for i, (comp, weight) in enumerate(weights.items()):
        # print(i, comp, weight)
        if exclude_component and comp.startswith(exclude_component[:2]):
            # print(exclude_component)
            continue

        score_col = comp[:2] + 'score'
        rank_col = comp[:2] + 'rank'

        if pd.isna(df_full.loc[idx, comp]):
            # print(idx, comp)
            current_rank = row[rank_col]
            if sobol_samples is None or i >= len(sobol_samples):
                raise ValueError("Five Sobol samples must be provided for 'uniform' imputation.")
            val = get_random_value_from_range(0, max_value[comp], sobol_samples[i])
            # df_full.loc[idx, score_col] = val
        try:
            scores.append(val)
        except UnboundLocalError: 
            scores.append(df_full.loc[idx, score_col])
        # print(scores)
        current_weights.append(weight)

    if mean_type == 'geometric':
        product = np.prod([s ** w for s, w in zip(scores, current_weights)])
        # print(product, current_weights)
        score = product ** (1 / sum(current_weights))
    else:
        weighted_sum = sum(s * w for s, w in zip(scores, current_weights))
        # print(weighted_sum, current_weights)
        score = weighted_sum / sum(current_weights)

    # print(mean_type, score)
    return score

def perform_sensitivity_analysis(X, y, feature_names):
    """
    Performs sensitivity analysis using a Random Forest Regressor to determine feature importance.

    Args:
        X (numpy.ndarray): Input features for the model.
        y (numpy.ndarray): Output variable for the model.
        feature_names (list): List of names for the input features.

    Returns:
        pandas.DataFrame: A DataFrame showing feature importance sorted in descending order.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    importances = model.feature_importances_
    
    sensitivity_results = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    return sensitivity_results

def perform_sobol_analysis(problem, Y, feature_names):
    """
    Performs Sobol sensitivity analysis to compute first- and total-order indices.
    
    Args:
        problem (dict): Problem definition for SALib with bounds and variable names.
        Y (numpy.ndarray): Output values corresponding to the sample matrix.
        feature_names (list): List of feature names for results formatting.
    
    Returns:
        tuple: (sobol_indices, formatted_results_df)
    """
    # Perform Sobol analysis
    sobol_indices = sobol.analyze(problem, Y, print_to_console=False)
    
    # Format results into DataFrame
    results_df = pd.DataFrame({
        'Feature': feature_names,
        'S1': sobol_indices['S1'],
        'S1_conf': sobol_indices['S1_conf'],
        'ST': sobol_indices['ST'],
        'ST_conf': sobol_indices['ST_conf']
    })
    
    # Sort by total-order indices (most important first)
    results_df = results_df.sort_values('ST', ascending=False)
    
    return sobol_indices, results_df

def model_function_for_sobol(X, df):
    """
    Model function that computes the correlation for given input parameters (for Sobol analysis).
    
    Args:
        X (numpy.ndarray): Input parameter matrix (n_samples x n_features).
        df (pandas.DataFrame): University dataset.
    
    Returns:
        numpy.ndarray: Array of correlation values.
    """
    correlations = []
    num_universities = len(df)
    
    mean_types = ['arithmetic', 'geometric']
    exclude_components = [None, 'erscore', 'aoscore', 'pescore', 'ecscore', 'gescore']
    housing_types = ['studio_city', '1br_suburb', '2br_suburb', '2br_city']
    student_types = ['national', 'international']
    degree_levels = ['bachelor', 'master']
    
    for isi, sample in enumerate(X):
        if isi % 128 == 0:
            print(f"Processing Sobol sample {isi}/{len(X)}")
        # Extract parameters from sample
        tuition_sample = sample[0]
        living_sample = sample[1]
        housing_sample = sample[2]
        student_type_idx = int(sample[3] * 2) % 2
        degree_level_idx = int(sample[4] * 2) % 2
        housing_type_idx = int(sample[5] * 4) % 4
        mean_type_idx = int(sample[6] * len(mean_types)) % len(mean_types)
        weights_choice = sample[7:12]
        exclude_idx = int(sample[12] * len(exclude_components)) % len(exclude_components)
        score_sobol_samples = sample[13:18]
        
        # Map indices to actual values
        student_type = student_types[student_type_idx]
        degree_level = degree_levels[degree_level_idx]
        housing_type = housing_types[housing_type_idx]
        mean_type_choice = mean_types[mean_type_idx]
        exclude_component_choice = exclude_components[exclude_idx]
        
        # Calculate costs and employability scores for all universities
        costs = []
        employability_scores = []
        
        df_copy = df.copy()  # Create a copy to avoid modifying original data
        
        for uni_idx in range(num_universities):
            uni_row = df_copy.iloc[uni_idx]
            
            # Calculate costs
            tuition = calculate_tuition_fee(uni_row, student_type, degree_level, tuition_sample)
            living = calculate_living_cost(uni_row, living_sample)
            housing = calculate_housing_cost(uni_row, housing_type, housing_sample)
            total_cost = tuition + living + housing
            costs.append(total_cost)
            
            # Calculate employability score
            employability_score = calculate_employability_score(
                uni_row, df_copy, uni_idx,
                mean_type=mean_type_choice,
                custom_weights=weights_choice,
                exclude_component=exclude_component_choice,
                sobol_samples=score_sobol_samples
            )
            employability_scores.append(employability_score)
            
        # pd.DataFrame(employability_scores).to_csv(str(isi)+'_employability_scores.csv', index=False)
        # pd.DataFrame(costs).to_csv(str(isi)+'_costs.csv', index=False)
        
        # Calculate correlation
        correlation = np.corrcoef(costs, employability_scores)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        correlations.append(correlation)
        
        # import pdb; pdb.set_trace()  # Debugging point to inspect variables if needed
    
    return np.array(correlations)

def model_function_for_sobol_funding(X, df):
    """
    Model function that computes the correlation between employability scores and public funding 
    share for given input parameters (for Sobol analysis on public funding).
    
    Args:
        X (numpy.ndarray): Input parameter matrix (n_samples x n_features).
        df (pandas.DataFrame): University dataset (European universities with public funding data).
    
    Returns:
        numpy.ndarray: Array of correlation values.
    """
    correlations = []
    num_universities = len(df)
    
    mean_types = ['arithmetic', 'geometric']
    exclude_components = [None, 'erscore', 'aoscore', 'pescore', 'ecscore', 'gescore']
    
    for isi, sample in enumerate(X):
        if isi % 128 == 0:
            print(f"Processing Sobol funding sample {isi}/{len(X)}")
        
        # Extract parameters from sample (only employability-related parameters)
        mean_type_idx = int(sample[0] * len(mean_types)) % len(mean_types)
        weights_choice = sample[1:6]
        exclude_idx = int(sample[6] * len(exclude_components)) % len(exclude_components)
        score_sobol_samples = sample[7:12]
        
        # Map indices to actual values
        mean_type_choice = mean_types[mean_type_idx]
        exclude_component_choice = exclude_components[exclude_idx]
        
        # Calculate employability scores for all universities
        employability_scores = []
        public_funding_shares = []
        
        df_copy = df.copy()  # Create a copy to avoid modifying original data
        
        for uni_idx in range(num_universities):
            uni_row = df_copy.iloc[uni_idx]
            
            # Get public funding share (deterministic - no randomization)
            public_funding_share = uni_row['pub_funding1']
            public_funding_shares.append(public_funding_share)
            
            # Calculate employability score (randomized)
            employability_score = calculate_employability_score(
                uni_row, df_copy, uni_idx,
                mean_type=mean_type_choice,
                custom_weights=weights_choice,
                exclude_component=exclude_component_choice,
                sobol_samples=score_sobol_samples
            )
            employability_scores.append(employability_score)
        
        # Calculate correlation between public funding share and employability scores
        correlation = np.corrcoef(public_funding_shares, employability_scores)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        correlations.append(correlation)
    
    return np.array(correlations)

def visualize_sobol_results(sobol_results_df, output_filename='./Figures/sobol_sensitivity.png'):
    """
    Creates a visualization of Sobol sensitivity analysis results.
    
    Args:
        sobol_results_df (pandas.DataFrame): Sobol sensitivity results.
        output_filename (str): Filename for saving the plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Sobol first-order indices
    axes[0].barh(sobol_results_df['Feature'], sobol_results_df['S1'], 
                xerr=sobol_results_df['S1_conf'], color='skyblue', alpha=0.7)
    axes[0].set_xlabel('First-order Sensitivity Index (S1)')
    axes[0].set_title('Sobol First-order Indices')
    axes[0].grid(True, alpha=0.3)
    
    # Sobol total-order indices
    axes[1].barh(sobol_results_df['Feature'], sobol_results_df['ST'], 
                xerr=sobol_results_df['ST_conf'], color='lightcoral', alpha=0.7)
    axes[1].set_xlabel('Total-order Sensitivity Index (ST)')
    axes[1].set_title('Sobol Total-order Indices')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()

def visualize_sensitivity_comparison(rf_results, sobol_results_df, output_filename='./Figures/sensitivity_comparison.png'):
    """
    Creates a comparison visualization of Random Forest and Sobol sensitivity results.
    
    Args:
        rf_results (pandas.DataFrame): Random Forest sensitivity results.
        sobol_results_df (pandas.DataFrame): Sobol sensitivity results.
        output_filename (str): Filename for saving the plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # Random Forest importance
    axes[0, 0].barh(rf_results['Feature'], rf_results['Importance'], color='green', alpha=0.7)
    axes[0, 0].set_xlabel('Random Forest Importance')
    axes[0, 0].set_title('Random Forest Feature Importance')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Sobol first-order indices
    axes[0, 1].barh(sobol_results_df['Feature'], sobol_results_df['S1'], 
                   xerr=sobol_results_df['S1_conf'], color='skyblue', alpha=0.7)
    axes[0, 1].set_xlabel('First-order Sensitivity Index (S1)')
    axes[0, 1].set_title('Sobol First-order Indices')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Sobol total-order indices
    axes[1, 0].barh(sobol_results_df['Feature'], sobol_results_df['ST'], 
                   xerr=sobol_results_df['ST_conf'], color='lightcoral', alpha=0.7)
    axes[1, 0].set_xlabel('Total-order Sensitivity Index (ST)')
    axes[1, 0].set_title('Sobol Total-order Indices')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Comparison plot: RF vs Sobol ST
    # Merge dataframes for comparison
    comparison_df = pd.merge(rf_results, sobol_results_df, on='Feature', how='inner')
    axes[1, 1].scatter(comparison_df['Importance'], comparison_df['ST'], alpha=0.7, s=60)
    axes[1, 1].set_xlabel('Random Forest Importance')
    axes[1, 1].set_ylabel('Sobol Total-order Index (ST)')
    axes[1, 1].set_title('Random Forest vs Sobol Total-order')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add feature labels to scatter plot
    for i, row in comparison_df.iterrows():
        axes[1, 1].annotate(row['Feature'], 
                           (row['Importance'], row['ST']), 
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=8, alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
# Add this function to create convergence plots
def plot_sobol_convergence(problem, df, max_samples=1024, min_samples=64, analysis_type="cost"):
    """
    Creates convergence plots for Sobol indices with confidence intervals.
    
    Args:
        problem: SALib problem definition
        df: DataFrame with university data
        max_samples: Maximum number of samples for convergence analysis
        min_samples: Minimum number of samples to start with
        analysis_type: "cost" or "funding" to determine parameter count
    """
    # Initialize tracking variables
    sample_sizes = []
    s1_history = {name: {'values': [], 'conf': []} for name in problem['names']}
    st_history = {name: {'values': [], 'conf': []} for name in problem['names']}
    
    # Calculate required evaluations per sample
    D = problem['num_vars']
    samples_multiplier = 2 * D + 2  # Since calc_second_order=True
    
    # Generate all samples at maximum size first
    print(f"\nGenerating maximum sample size first: {max_samples} (requiring {max_samples * samples_multiplier} evaluations)")
    max_param_values = sample(problem, max_samples, calc_second_order=True, scramble=False)
    
    # Choose appropriate model function
    model_func = model_function_for_sobol_funding if analysis_type == "funding" else model_function_for_sobol
    max_Y = model_func(max_param_values, df)
    
    current_size = min_samples
    while current_size <= max_samples:
        print(f"\nComputing Sobol indices for sample size: {current_size}")
        
        # Take correct subset
        required_evaluations = current_size * samples_multiplier
        param_values = max_param_values[:required_evaluations]
        Y = max_Y[:required_evaluations]
        
        # Compute Sobol indices
        sobol_indices = sobol.analyze(problem, Y, print_to_console=False)
        
        # Store results
        sample_sizes.append(current_size)
        for i, name in enumerate(problem['names']):
            s1_history[name]['values'].append(sobol_indices['S1'][i])
            s1_history[name]['conf'].append(sobol_indices['S1_conf'][i])
            st_history[name]['values'].append(sobol_indices['ST'][i])
            st_history[name]['conf'].append(sobol_indices['ST_conf'][i])
        
        current_size *= 2
    
    # Apply the style cycle
    plt.rc('axes', prop_cycle=custom_cycler)

    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # First-order indices plot
    for name in problem['names']:
        values = s1_history[name]['values']
        conf = s1_history[name]['conf']
        ax1.errorbar(sample_sizes, values, yerr=conf, 
                    capsize=3, capthick=1, elinewidth=1,
                    markersize=6, markeredgewidth=1, label=name)

    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('Number of samples')
    ax1.set_ylabel('First-order index (S1) ± 95% CI')
    title_suffix = "Public Funding" if analysis_type == "funding" else "Cost"
    ax1.set_title(f'First-order Sobol Indices Convergence - {title_suffix}')
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # Total-order indices plot
    for name in problem['names']:
        values = st_history[name]['values']
        conf = st_history[name]['conf']
        ax2.errorbar(sample_sizes, values, yerr=conf, 
                    capsize=3, capthick=1, elinewidth=1,
                    markersize=6, markeredgewidth=1, label=name)

    ax2.set_xscale('log', base=2)
    ax2.set_xlabel('Number of samples')
    ax2.set_ylabel('Total-order index (ST) ± 95% CI')
    ax2.set_title(f'Total-order Sobol Indices Convergence - {title_suffix}')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    filename_suffix = "funding" if analysis_type == "funding" else "cost"
    plt.savefig(f'./Figures/sobol_convergence_{filename_suffix}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Return the final results (for max_samples) with confidence intervals
    final_results = {
        'S1': {name: s1_history[name]['values'][-1] for name in problem['names']},
        'S1_conf': {name: s1_history[name]['conf'][-1] for name in problem['names']},
        'ST': {name: st_history[name]['values'][-1] for name in problem['names']},
        'ST_conf': {name: st_history[name]['conf'][-1] for name in problem['names']}
    }
    
    return sample_sizes, final_results

def perform_public_funding_analysis(df_european, num_simulations):
    """
    Performs Monte Carlo analysis on the relationship between public funding share 
    and employability scores for European universities.
    
    Args:
        df_european: Filtered DataFrame with European universities
        num_simulations: Number of Monte Carlo simulations to run
        
    Returns:
        tuple: (input_params_array, correlation_values, sensitivity_results, sobol_results_df)
    """
    # Validate input
    if 'pub_funding1' not in df_european.columns:
        raise ValueError("DataFrame must contain 'pub_funding1' column")
    print(f"\nStarting Public Funding Analysis with {num_simulations} simulations...")
    print(f"Analyzing {len(df_european)} European universities")
    
    # For public funding analysis, we only need employability-related parameters
    # No cost-related randomization needed since public funding share is deterministic
    num_dimensions_funding = 12  # Reduced dimensions for funding analysis
    
    # Generate Sobol samples for employability score randomization
    sobol_samples_funding = generate_sobol_samples(num_dimensions_funding, num_simulations)
    
    # Store input parameters and results
    all_input_params_funding = []
    correlation_values_funding = []
    
    # Define possible choices for employability score randomization
    mean_types = ['arithmetic', 'geometric']
    exclude_components = [
        None,  # No exclusion
        'erscore', 'aoscore', 'pescore', 'ecscore', 'gescore'  # Exclude each component
    ]
    
    num_universities = len(df_european)
    
    for i in range(num_simulations):
        if i % 128 == 0:
            print(f"Processing funding simulation {i}/{num_simulations}")
        
        # Employability score randomization with Sobol samples
        mean_type_idx = int(sobol_samples_funding[i][0] * len(mean_types)) % len(mean_types)
        mean_type_choice = mean_types[mean_type_idx]
        
        weights_choice = sobol_samples_funding[i][1:6]
        
        exclude_idx = int(sobol_samples_funding[i][6] * len(exclude_components)) % len(exclude_components)
        exclude_component_choice = exclude_components[exclude_idx]
        
        score_sobol_samples = sobol_samples_funding[i][7:12]  # One for each of the 5 scores
        
        # Store input parameters for sensitivity analysis
        inputs_funding = [
            mean_type_idx,
            weights_choice[0],
            weights_choice[1],
            weights_choice[2],
            weights_choice[3],
            weights_choice[4],
            exclude_idx,
            score_sobol_samples[0],
            score_sobol_samples[1],
            score_sobol_samples[2],
            score_sobol_samples[3],
            score_sobol_samples[4]
        ]
        
        all_input_params_funding.append(inputs_funding)
        
        # Calculate employability scores and collect public funding shares
        all_employability_scores = []
        all_public_funding_shares = []
        
        for uni_idx in range(num_universities):
            uni_row = df_european.iloc[uni_idx]
            
            # Get public funding share (deterministic)
            public_funding_share = uni_row['pub_funding1']
            all_public_funding_shares.append(public_funding_share)
            
            # Calculate employability score (randomized)
            employability_score = calculate_employability_score(
                uni_row, df_european, uni_idx,
                mean_type=mean_type_choice,
                custom_weights=weights_choice,
                exclude_component=exclude_component_choice,
                sobol_samples=score_sobol_samples
            )
            all_employability_scores.append(employability_score)
        
        # Calculate correlation between public funding share and employability scores
        correlation = np.corrcoef(all_public_funding_shares, all_employability_scores)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        correlation_values_funding.append(correlation)
    
    # Convert to arrays for analysis
    input_params_array_funding = np.array(all_input_params_funding)
    correlation_values_funding = np.array(correlation_values_funding)
    
    # Define feature names for funding analysis
    feature_names_funding = [
        'mean_type_idx', 'weights_er', 'weights_ao',
        'weights_pe', 'weights_ec', 'weights_ge',
        'exclude_idx', 'imputation_er', 'imputation_ao',
        'imputation_pe', 'imputation_ec', 'imputation_ge'
    ]
    
    # Random Forest sensitivity analysis
    sensitivity_funding = perform_sensitivity_analysis(
        input_params_array_funding, correlation_values_funding, feature_names_funding
    )
    
    print("\nRandom Forest Sensitivity Analysis for Public Funding:")
    print("=" * 60)
    print(sensitivity_funding)
    
    # Sobol sensitivity analysis
    print(f"\nStarting Sobol sensitivity analysis for Public Funding with {num_simulations} base samples...")
    
    problem_funding = {
        'num_vars': 12,  # Explicitly set for funding analysis
        'names': feature_names_funding,
        'bounds': [[0, 1] for _ in range(12)]
    }

    sample_sizes_funding, final_results_funding = plot_sobol_convergence(
        problem_funding, 
        df_european, 
        max_samples=num_simulations, 
        min_samples=2**6, 
        analysis_type="funding"  # Critical flag
    )

    
    # Extract the final results
    sobol_results_df_funding = pd.DataFrame({
        'Feature': problem_funding['names'],
        'S1': [final_results_funding['S1'][name] for name in problem_funding['names']],
        'S1_conf': [final_results_funding['S1_conf'][name] for name in problem_funding['names']],
        'ST': [final_results_funding['ST'][name] for name in problem_funding['names']],
        'ST_conf': [final_results_funding['ST_conf'][name] for name in problem_funding['names']]
    }).sort_values('ST', ascending=False)
    
    print("\nSobol Sensitivity Analysis Results for Public Funding:")
    print("=" * 60)
    print(f"{'Feature':<20} {'S1':<10} {'S1_conf':<10} {'ST':<10} {'ST_conf':<10}")
    print("-" * 60)
    for _, row in sobol_results_df_funding.iterrows():
        print(f"{row['Feature']:<20} {row['S1']:<10.4f} {row['S1_conf']:<10.4f} {row['ST']:<10.4f} {row['ST_conf']:<10.4f}")
    
    # Create funding-specific visualizations
    visualize_sobol_results(sobol_results_df_funding, './Figures/sobol_sensitivity_funding.png')
    visualize_sensitivity_comparison(sensitivity_funding, sobol_results_df_funding, './Figures/sensitivity_comparison_funding.png')
    
    # Save funding results
    sensitivity_funding.to_csv("random_forest_sensitivity_results_funding.csv", index=False)
    sobol_results_df_funding.to_csv("sobol_sensitivity_results_funding.csv", index=False)
    pd.DataFrame(correlation_values_funding).to_csv('correlation_values_funding.csv', index=False)
    pd.DataFrame(input_params_array_funding).to_csv('input_params_funding.csv', index=False)
    
    print(f"\nPublic Funding correlation statistics:")
    print(f"Mean correlation: {np.mean(correlation_values_funding):.4f}")
    print(f"Std correlation: {np.std(correlation_values_funding):.4f}")
    print(f"Min correlation: {np.min(correlation_values_funding):.4f}")
    print(f"Max correlation: {np.max(correlation_values_funding):.4f}")
    
    # Create histogram of funding correlation values
    plt.figure(figsize=(10, 6))
    plt.hist(correlation_values_funding, bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Correlation Values - Public Funding vs Employability')
    plt.xlabel('Correlation')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('./Figures/output_funding.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return input_params_array_funding, correlation_values_funding, sensitivity_funding, sobol_results_df_funding

        
# Define the number of simulations
NUM_SIMULATIONS = 2**13 #2**10 # Single simulation size for both analyses

if __name__ == "__main__":
    # ========================================================================
    # COST-EMPLOYABILITY ANALYSIS (Original dataset)
    # ========================================================================
    cost_file = "data_with_absolute_costs_fixed.csv"
    df_cost = explore_data(cost_file)
    
    # Run original Monte Carlo simulation (cost vs. employability)
    print("\n" + "="*80)
    print("RUNNING COST-EMPLOYABILITY ANALYSIS")
    print("="*80)
    # [Keep all existing cost analysis code using df_cost...]

    # ========================================================================
    # PUBLIC FUNDING-EMPLOYABILITY ANALYSIS (European dataset)
    # ========================================================================
    funding_file = "data_pub_funding_eu_inst.csv"
    df_funding = explore_data(funding_file)

    # Quick validation for funding data
    if 'pub_funding1' not in df_funding.columns:
        raise ValueError("Funding dataset must contain 'pub_funding1' column")

    print("\n" + "="*80)
    print("RUNNING PUBLIC FUNDING-EMPLOYABILITY ANALYSIS")
    print("="*80)
    print(f"Analyzing {len(df_funding)} European universities")
    print(f"Countries: {sorted(df_funding['country'].unique())}")
    print(f"Public funding range: {df_funding['pub_funding1'].min():.3f} to {df_funding['pub_funding1'].max():.3f}")

    # Run funding analysis (reuse existing function)
    (input_params_funding, correlation_values_funding, 
     sensitivity_funding, sobol_results_df_funding) = perform_public_funding_analysis(
        df_funding, NUM_SIMULATIONS
    )

    # ============================================================================
    # ORIGINAL MONTE CARLO SIMULATION WITH RANDOM FOREST SENSITIVITY
    # ============================================================================
    print("Starting Monte Carlo simulation with Random Forest sensitivity...")
    
    # Prepare for Monte Carlo Simulation
    num_universities = len(df_cost)
    num_dimensions_total = 18

    # Generate enough samples for all universities and all simulations
    sobol_samples_total = generate_sobol_samples(num_dimensions_total, NUM_SIMULATIONS)

    # Store input parameters for sensitivity analysis
    all_input_params = []

    # Define possible choices for employability score randomization
    mean_types = ['arithmetic', 'geometric']
    exclude_components = [
        None,  # No exclusion
        'erscore', 'aoscore', 'pescore', 'ecscore', 'gescore'  # Exclude each component
    ]
    
    crl = []

    for i in range(NUM_SIMULATIONS):
        if i % 128 == 0:
            print(f"Processing simulation {i}/{NUM_SIMULATIONS}")
        
        inputs = []
        
        all_simulated_costs = []
        all_simulated_employability_scores = []
        
        # Cost randomization with Sobol samples
        student_type_idx = int(sobol_samples_total[i][3] * 2) % 2  # 0 or 1
        student_type = ['national', 'international'][student_type_idx]

        degree_level_idx = int(sobol_samples_total[i][4] * 2) % 2  # 0 or 1
        degree_level = ['bachelor', 'master'][degree_level_idx]

        housing_type_idx = int(sobol_samples_total[i][5] * 4) % 4  # 0, 1, 2, or 3
        housing_type = ['studio_city', '1br_suburb', '2br_suburb', '2br_city'][housing_type_idx]
        
        # Employability score randomization with Sobol samples
        mean_type_idx = int(sobol_samples_total[i][6] * len(mean_types)) % len(mean_types)
        mean_type_choice = mean_types[mean_type_idx]
        
        weights_choice = sobol_samples_total[i][7:12]
        
        exclude_idx = int(sobol_samples_total[i][12] * len(exclude_components)) % len(exclude_components)
        exclude_component_choice = exclude_components[exclude_idx]

        score_sobol_samples = sobol_samples_total[i][13:18]  # One for each of the 5 scores
        
        # Store input parameters for sensitivity analysis
        inputs.append([
            sobol_samples_total[i][0],
            sobol_samples_total[i][1],
            sobol_samples_total[i][2],
            student_type_idx,
            degree_level_idx,
            housing_type_idx,
            mean_type_idx,
            weights_choice[0],
            weights_choice[1],
            weights_choice[2],
            weights_choice[3],
            weights_choice[4],
            exclude_idx,
            score_sobol_samples[0],
            score_sobol_samples[1],
            score_sobol_samples[2],
            score_sobol_samples[3],
            score_sobol_samples[4]
        ])
        
        all_input_params.append(inputs)
    
        for uni_idx in range(num_universities):
            uni_row = df_cost.iloc[uni_idx]  # Changed from df to df_cost
            
            tuition = calculate_tuition_fee(uni_row, student_type, degree_level, sobol_samples_total[i][0])
            living = calculate_living_cost(uni_row, sobol_samples_total[i][1])
            # ... rest of the cost calculations ...

            employability_score = calculate_employability_score(
                uni_row, df_cost,  # Changed from df to df_cost
                uni_idx,
                mean_type=mean_type_choice,
                custom_weights=weights_choice,
                exclude_component=exclude_component_choice,
                sobol_samples=score_sobol_samples
            )

        # Convert to numpy arrays for correlation and R-squared calculation
        simulated_costs_array = np.array(all_simulated_costs)
        # pd.DataFrame(simulated_costs_array).to_csv('simulated_costs.csv', index=False)
        simulated_employability_scores_array = np.array(all_simulated_employability_scores)
        # pd.DataFrame(simulated_employability_scores_array).to_csv('simulated_employability_scores.csv', index=False)

        # Calculate correlation
        correlation = np.corrcoef(simulated_costs_array, simulated_employability_scores_array)[0, 1]
        crl.append(correlation)


    # Random Forest sensitivity analysis on crl
    input_params_array = np.array(all_input_params)
    
    correlation_values = np.array(crl)
    pd.DataFrame(correlation_values).to_csv('correlation_values.csv', index=False)
    
    feature_names_rf = ['tuition', 'living', 'housing',
                        'student_type_idx', 'degree_level_idx', 'housing_type_idx',
                        'mean_type_idx', 'weights_er', 'weights_ao',
                        'weights_pe', 'weights_ec', 'weights_ge',
                        'exclude_idx', 'imputation_er', 'imputation_ao',
                        'imputation_pe', 'imputation_ec', 'imputation_ge']
    
    input_params_array = input_params_array.reshape(input_params_array.shape[0], -1)
    pd.DataFrame(input_params_array).to_csv('input_params.csv', index=False)
    sensitivity_rf = perform_sensitivity_analysis(input_params_array, crl, feature_names_rf)
    # import pdb; pdb.set_trace()  # Debugging point to inspect variables if needed
    
    print("\nRandom Forest Sensitivity Analysis for linear correlation:")
    print("=" * 60)
    print(sensitivity_rf)

    # ============================================================================
    # SOBOL SENSITIVITY ANALYSIS FOR COST
    # ============================================================================
    print(f"\nStarting Sobol sensitivity analysis for Cost with {NUM_SIMULATIONS} base samples...")
    
    # Define the problem for SALib
    num_dimensions = 18
    feature_names = ['tuition', 'living', 'housing',
                    'student_type_idx', 'degree_level_idx', 'housing_type_idx',
                    'mean_type_idx', 'weights_er', 'weights_ao',
                    'weights_pe', 'weights_ec', 'weights_ge',
                    'exclude_idx', 'imputation_er', 'imputation_ao',
                    'imputation_pe', 'imputation_ec', 'imputation_ge']
    
    problem = {
        'num_vars': num_dimensions,
        'names': feature_names,
        'bounds': [[0, 1] for _ in range(num_dimensions)]  # All variables are normalized to [0,1]
    }
    
    # Run convergence analysis
    sample_sizes, final_results = plot_sobol_convergence(
        problem, df_cost,  # Changed from df to df_cost
        max_samples=NUM_SIMULATIONS, 
        min_samples=2**6, 
        analysis_type="cost"
    )

    
    # Extract the final results (for max_samples=1024)
    final_size_index = len(sample_sizes) - 1
    sobol_results_df = pd.DataFrame({
        'Feature': problem['names'],
        'S1': [final_results['S1'][name] for name in problem['names']],
        'S1_conf': [final_results['S1_conf'][name] for name in problem['names']],
        'ST': [final_results['ST'][name] for name in problem['names']],
        'ST_conf': [final_results['ST_conf'][name] for name in problem['names']]
    }).sort_values('ST', ascending=False)
    
    print("\nSobol Sensitivity Analysis Results for Cost:")
    print("=" * 60)
    print(f"{'Feature':<20} {'S1':<10} {'S1_conf':<10} {'ST':<10} {'ST_conf':<10}")
    print("-" * 60)
    for _, row in sobol_results_df.iterrows():
        print(f"{row['Feature']:<20} {row['S1']:<10.4f} {row['S1_conf']:<10.4f} {row['ST']:<10.4f} {row['ST_conf']:<10.4f}")
    
    # ============================================================================
    # NEW: PUBLIC FUNDING ANALYSIS FOR EUROPEAN UNIVERSITIES
    # ============================================================================
    print("\n" + "="*80)
    print("STARTING PUBLIC FUNDING ANALYSIS FOR EUROPEAN UNIVERSITIES")
    print("="*80)
    
    # # Filter dataset for European universities
    # df_european = filter_european_universities(df)
    
    # if len(df_european) < 10:
    #     print("Warning: Very few European universities found. Check country names in the dataset.")
    #     print("Available countries:", sorted(df['country'].unique()))
    # else:
    #     # Perform public funding analysis
    #     (input_params_funding, correlation_values_funding, 
    #      sensitivity_funding, sobol_results_df_funding) = perform_public_funding_analysis(
    #         df_european, NUM_SIMULATIONS
    #     )
        
    #     print("\nTop 5 most influential parameters for Public Funding Analysis:")
    #     print("\nRandom Forest (by importance):")
    #     print("-" * 40)
    #     top_5_rf_funding = sensitivity_funding.head(5)
    #     for i, (_, row) in enumerate(top_5_rf_funding.iterrows(), 1):
    #         print(f"{i}. {row['Feature']}: {row['Importance']:.4f}")
        
    #     print("\nSobol (by total-order index):")
    #     print("-" * 40)
    #     top_5_sobol_funding = sobol_results_df_funding.head(5)
    #     for i, (_, row) in enumerate(top_5_sobol_funding.iterrows(), 1):
    #         print(f"{i}. {row['Feature']}: ST = {row['ST']:.4f} ± {row['ST_conf']:.4f}")

    # ============================================================================
    # COMPARISON AND VISUALIZATION FOR COST ANALYSIS
    # ============================================================================
    print("\nGenerating comparison visualizations for Cost analysis...")
    
    # Create individual Sobol visualization
    visualize_sobol_results(sobol_results_df)
    
    # Create comparison visualization
    visualize_sensitivity_comparison(sensitivity_rf, sobol_results_df)
    
    # Save results
    sensitivity_rf.to_csv("random_forest_sensitivity_results.csv", index=False)
    sobol_results_df.to_csv("sobol_sensitivity_results.csv", index=False)
    # np.save("correlation_values.npy", np.array(crl))
    # np.save("sobol_Y_values.npy", Y)
    
    print("\nCost Analysis complete!")
    print("Results saved to:")
    print("- random_forest_sensitivity_results.csv")
    print("- sobol_sensitivity_results.csv")
    # print("- correlation_values.npy")
    # print("- sobol_Y_values.npy")
    print("- sobol_sensitivity.png")
    print("- sensitivity_comparison.png")
    
    # Additional analysis: Print top 5 most influential parameters for both methods
    print("\nTop 5 most influential parameters for Cost Analysis:")
    print("\nRandom Forest (by importance):")
    print("-" * 40)
    top_5_rf = sensitivity_rf.head(5)
    for i, (_, row) in enumerate(top_5_rf.iterrows(), 1):
        print(f"{i}. {row['Feature']}: {row['Importance']:.4f}")
    
    print("\nSobol (by total-order index):")
    print("-" * 40)
    top_5_sobol = sobol_results_df.head(5)
    for i, (_, row) in enumerate(top_5_sobol.iterrows(), 1):
        print(f"{i}. {row['Feature']}: ST = {row['ST']:.4f} ± {row['ST_conf']:.4f}")
    
    print(f"\nMonte Carlo correlation statistics for Cost Analysis:")
    print(f"Mean correlation: {np.mean(crl):.4f}")
    print(f"Std correlation: {np.std(crl):.4f}")
    print(f"Min correlation: {np.min(crl):.4f}")
    print(f"Max correlation: {np.max(crl):.4f}")

    plt.figure(figsize=(10, 6))
    plt.hist(correlation_values, bins=30, color='skyblue', edgecolor='black')
    plt.title('Distribution of Correlation Values - Cost vs Employability')
    plt.xlabel('Correlation')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('./Figures/output.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE - SUMMARY")
    print("="*80)
    print("\nFiles generated:")
    print("Cost Analysis:")
    print("- random_forest_sensitivity_results.csv")
    print("- sobol_sensitivity_results.csv")
    print("- correlation_values.csv")
    print("- input_params.csv")
    print("- Various figures in ./Figures/ directory")
    
    # if len(df_european) >= 10:
    #     print("\nPublic Funding Analysis:")
    #     print("- random_forest_sensitivity_results_funding.csv")
    #     print("- sobol_sensitivity_results_funding.csv")
    #     print("- correlation_values_funding.csv")
    #     print("- input_params_funding.csv")
    #     print("- Various funding-specific figures in ./Figures/ directory")
    
    print("\nAnalysis complete!")
