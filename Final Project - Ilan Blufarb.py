#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#
#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$# Final Project - Ilan Blufarb #$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$
#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#$#

"""
Based on Newton, Paul K. and Aslam, Kamran (2009) "Monte Carlo Tennis: A Stochastic Markov Chain Model",
Journal of Quantitative Analysis in Sports: Vol. 5: Iss. 3, Article 7.

Files needed to run the code:
1. atp_matches_2007.csv
2. atp_matches_2025.csv
3. atp_matches_2026.csv
"""

import pandas as pd
import os
import numpy as np
from scipy.stats import truncnorm
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(seed=24) # For Novak Djokovic's 24 Grand Slam titles

target_players = ["Roger Federer", "Rafael Nadal", "Andy Roddick", "James Blake"] # Four core players of the original paper
original_head_to_head_results = { # For side-by-side comparison
    "Figure 16": {
        "player_A": "Federer",
        "player_B": "Roddick",
        "mu": 0.60427,
        "sigma": 0.029667
    },
    "Figure 17": {
        "player_A": "Federer",
        "player_B": "Nadal",
        "mu": 0.50337,
        "sigma": 0.025542
    },
    "Figure 18": {
        "player_A": "Federer",
        "player_B": "Blake",
        "mu": 0.63417,
        "sigma": 0.032326
    },
    "Figure 19": {
        "player_A": "Roddick",
        "player_B": "Nadal",
        "mu": 0.41367,
        "sigma": 0.029767
    },
    "Figure 20": {
        "player_A": "Roddick",
        "player_B": "Blake",
        "mu": 0.52363,
        "sigma": 0.027724
    },
    "Figure 21": {
        "player_A": "Nadal",
        "player_B": "Blake",
        "mu": 0.61583,
        "sigma": 0.024697
    }}
heights = [350, 250, 300, 350] # For plot_player_tournament_histogram
fig_key_hist = [26, 27, 28, 29] # For plot_player_tournament_histogram
tournaments = {'Australian Open': 'Hard', 'Roland Garros': 'Clay', 'Wimbledon': 'Grass', 'US Open': 'Hard'} # Surface mapping

#######################################################################
############### Part 1: Loading and Processing the Data ###############
#######################################################################

def create_player_stats_files(years):
    """
    Processes raw ATP match files for a list of specified years,
    computes Gaussian parameters (mean and std) per player (both overall and by surface),
    and saves a CSV file containing both surface and overall stats.
    """

    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    
    # Load and process raw data
    dfs = []
    for year in years:
        input_filename = os.path.join(script_dir, f"atp_matches_{year}.csv")
        df = pd.read_csv(input_filename)
    
        # Extract only required columns for entries with valid server statistics
        relevant_columns = ['tourney_name', 'surface', 'round',
        'winner_name', 'winner_seed', 'loser_name', 'loser_seed',
        'w_svpt', 'w_1stWon', 'w_2ndWon', 
        'l_svpt', 'l_1stWon', 'l_2ndWon']
        
        df_filtered = df.dropna(subset=['w_svpt', 'l_svpt'])[relevant_columns].copy()
    
        # Vectorized computation of total service points won per match
        df_filtered['w_svpt_won'] = df_filtered['w_1stWon'] + df_filtered['w_2ndWon']
        df_filtered['l_svpt_won'] = df_filtered['l_1stWon'] + df_filtered['l_2ndWon']
    
        # Derived return (receiving) metrics based on zero-sum match structure
        df_filtered['w_retpt_played'] = df_filtered['l_svpt']
        df_filtered['w_retpt_won'] = df_filtered['l_svpt'] - df_filtered['l_svpt_won']
    
        df_filtered['l_retpt_played'] = df_filtered['w_svpt']
        df_filtered['l_retpt_won'] = df_filtered['w_svpt'] - df_filtered['w_svpt_won']
        
        # Append to our list of DataFrames
        dfs.append(df_filtered)

    # Concatenate all match instances across the specified years
    df_combined = pd.concat(dfs, ignore_index=True)
            
    # Restructure data for players (Winners and Losers)
    winners_cols = ['winner_name', 'surface', 'w_svpt', 'w_svpt_won', 'w_retpt_played', 'w_retpt_won']
    df_winners = df_combined[winners_cols].copy()
    
    standard_cols = ['player_name', 'surface', 'svpt_played', 'svpt_won', 'retpt_played', 'retpt_won']
    df_winners.columns = standard_cols
    
    losers_cols = ['loser_name', 'surface', 'l_svpt', 'l_svpt_won', 'l_retpt_played', 'l_retpt_won']
    df_losers = df_combined[losers_cols].copy()
    df_losers.columns = standard_cols
    
    df_players = pd.concat([df_winners, df_losers], ignore_index=True)
        
    # Calculate the empirical probability of winning a point per individual match
    df_players['p_serve'] = df_players['svpt_won'] / df_players['svpt_played']
    df_players['p_return'] = df_players['retpt_won'] / df_players['retpt_played']
    
    aggregations = {
        'p_serve': ['mean', 'std'],
        'p_return': ['mean', 'std'],
        'player_name': ['count']
    }
    
    # Calculate Statistical Estimates
    # Calculate overall estimates
    df_overall = df_players.groupby('player_name').agg(aggregations)
    df_overall.columns = ['_'.join(col).strip() for col in df_overall.columns.values]
    df_overall.rename(columns={'player_name_count': 'matches_played'}, inplace=True)
    df_overall.reset_index(inplace=True)
    df_overall['surface'] = 'Overall' # Assign 'Overall' tag
    
    # Calculate surface-specific estimates
    df_surface = df_players.groupby(['player_name', 'surface']).agg(aggregations)
    df_surface.columns = ['_'.join(col).strip() for col in df_surface.columns.values]
    df_surface.rename(columns={'player_name_count': 'matches_played'}, inplace=True)
    df_surface.reset_index(inplace=True)
    
    # Handle mathematical edge cases
    df_overall.fillna({'p_serve_std': 0, 'p_return_std': 0}, inplace=True)
    df_surface.fillna({'p_serve_std': 0, 'p_return_std': 0}, inplace=True)
    
    # Combine and Export
    # Concatenate surface and overall dataframes vertically
    df_final = pd.concat([df_surface, df_overall], ignore_index=True)
    
    # Order columns
    cols_order = ['player_name', 'surface', 'p_serve_mean', 'p_serve_std', 'p_return_mean', 'p_return_std', 'matches_played']
    df_final = df_final[cols_order]
    
    # Sort alphabetically by player name, keeping their overall and surface stats grouped together
    df_final.sort_values(by=['player_name', 'surface'], inplace=True)
    
    # Export to a single CSV file
    years_suffix = "_".join(map(str, sorted(years)))
    output_filename = os.path.join(script_dir, f"player_stats_{years_suffix}.csv")
    
    df_final.to_csv(output_filename, index=False)
    
    print(f"Successfully processed match data and generated combined estimates for years: {years}")
    print(f"Saving unified file to: {os.path.abspath(output_filename)}")
    
    return output_filename

#######################################################################
########### Part 2: From a Single Point to a complete Match ###########
#######################################################################

def compute_game_win_probability(p_A_s):
    """
    Computes the analytic probability of the server winning a game given the probability of winning a single point (p_serve).
    """
    p = np.asarray(p_A_s, dtype=np.float64)
    q = 1.0 - p

    # Eq.5 
    p_game = (p**4)*(1+4*q+10*(q**2)) + 20*((p*q)**3)*(p**2)*((1-2*p*q)**(-1))
     
    return p_game

def compute_tiebreak_win_probability(p_A_s, p_B_s):
    p_A = np.asarray(p_A_s, dtype=np.float64)
    p_B = np.asarray(p_B_s, dtype=np.float64)
    q_A, q_B = 1.0 - p_A, 1.0 - p_B

    dp = [[None]*8 for _ in range(8)]
    dp[0][0] = np.ones_like(p_A)

    for i in range(8):
        for j in range(8):
            if i == 0 and j == 0:
                continue
            k = i + j - 1
            a_serves = (k % 4 == 0) or (k % 4 == 3)   
            term_i = term_j = 0.0
            if i > 0 and not (j == 7 and i <= 6):
                term_i = dp[i-1][j] * (p_A if a_serves else q_B)
            if j > 0 and not (i == 7 and j <= 6):
                term_j = dp[i][j-1] * (q_A if a_serves else p_B)
            dp[i][j] = term_i + term_j

    p_tiebreak_A = sum(dp[7][j] for j in range(6))          # 7-0 ... 7-5
    denom = 1.0 - p_A*p_B - q_A*q_B
    p_tiebreak_A = p_tiebreak_A + dp[6][6] * (p_A * q_B / denom)   # Eq. 11
    return p_tiebreak_A

def compute_set_win_probability(p_A_G, p_B_G, p_A_T):
    """
    Computes player A's probability of winning a set against player B 
    based on the Markov system model described by Newton and Aslam.              
    Returns total probability of player A winning the set.
    """
    q_A_G = 1.0 - p_A_G
    q_B_G = 1.0 - p_B_G
    
    # Initialize a 7x7 table to store probabilities
    # where i is games won by A, and j is games won by B
    dp = [[np.zeros_like(p_A_G) for _ in range(7)] for _ in range(7)]
    # Initial condition: the set starts at 0-0 
    dp[0][0] = np.ones_like(p_A_G)
    
    # Solve the system of recursion equations for 0 <= i, j <= 6 
    for i in range(7):
        for j in range(7):
            if i == 0 and j == 0:
                continue
                
            term_i_minus_1 = 0.0
            term_j_minus_1 = 0.0
            
            # Check the server of the previous game: 
            # (i + j - 1) determines if player A served initially in that game.
            is_even = ((i + j - 1) % 2 == 0)
            
            if is_even:
                # Player A served during the last game transition (Eq. 7) 
                # Omit i-1 term if j == 6 and i <= 5 (B already won the set)
                if i > 0 and not (j == 6 and i <= 5):
                    term_i_minus_1 = dp[i-1][j] * p_A_G
                # Omit j-1 term if i == 6 and j <= 5 (A already won the set) 
                if j > 0 and not (i == 6 and j <= 5):
                    term_j_minus_1 = dp[i][j-1] * q_A_G
            else:
                # Player B served during the last game transition (Eq. 8) 
                # Omit i-1 term if j == 6 and i <= 5 
                if i > 0 and not (j == 6 and i <= 5):
                    term_i_minus_1 = dp[i-1][j] * q_B_G
                # Omit j-1 term if i == 6 and j <= 5 
                if j > 0 and not (i == 6 and j <= 5):
                    term_j_minus_1 = dp[i][j-1] * p_B_G
                    
            dp[i][j] = term_i_minus_1 + term_j_minus_1

    # Calculate the probability of reaching a 7-5 score (Eq. 10) 
    # Player B serves when the score transitions from 6-5 to 7-5 (sum of games 11 is odd)
    pA_S_7_5 = dp[6][5] * q_B_G 
    
    # Sum up all distinct winning paths for player A (Eq. 6) 
    pA_S = 0.0
    
    # 1. Standard set wins: 6-0, 6-1, 6-2, 6-3, 6-4 
    for j in range(5):
        pA_S += dp[6][j]
        
    # 2. Extended set win: 7-5 
    pA_S += pA_S_7_5
    
    # 3. Tiebreaker win: reaching 6-6 and winning the tiebreaker
    pA_S += dp[6][6] * p_A_T 
    
    return pA_S
    
def compute_match_win_probability(p_set_win):
    """
    Computes the probability of winning a best-of-5 match given the probability of winning a single set.
    """
    p = np.asarray(p_set_win, dtype=np.float64)
    q = 1 - p

    # Eq. 15
    p_match = (p**3) + 3*(p**3)*q + 6*(p**3)*(q**2)
    
    return p_match

########################################################################
########### Part 3: From a Single Match to 1,000 Tournaments ###########
########################################################################

def get_truncated_normal(mean, std, clip_a=0.001, clip_b=0.999, size=None, random_state=None):
    std = np.maximum(std, 1e-6)
    a = (clip_a - mean) / std
    b = (clip_b - mean) / std
    return truncnorm.rvs(a, b, loc=mean, scale=std, size=size, random_state=random_state)

def simulate_single_match(player_A, player_B, field_return_mean=0.36684, size=None):
    """
    Simulates match day performances and returns the PROBABILITY of Player A winning.
    """

    # Apply Newton & Aslam adjustment 
    adj_mean_A_serve = player_A['p_serve_mean'] - (player_B['p_return_mean'] - field_return_mean)
    adj_mean_B_serve = player_B['p_serve_mean'] - (player_A['p_return_mean'] - field_return_mean)
    std_A_serve = player_A['p_serve_std']
    std_B_serve = player_B['p_serve_std']

    # Draw performance for this specific match 
    p_A_serve = get_truncated_normal(adj_mean_A_serve, std_A_serve, 0.001, 0.999, size=size, random_state=rng)
    p_B_serve = get_truncated_normal(adj_mean_B_serve, std_B_serve, 0.001, 0.999, size=size, random_state=rng)
    
    # Calculate analytical win probability using Markov Chains

    p_game_A_serve = compute_game_win_probability(p_A_serve)
    p_game_B_serve = compute_game_win_probability(p_B_serve)
    p_A_T = compute_tiebreak_win_probability(p_A_serve, p_B_serve)

    p_set_A = compute_set_win_probability(p_game_A_serve, p_game_B_serve, p_A_T)
    p_match_A = compute_match_win_probability(p_set_A)
    
    return p_match_A

def extract_players_data(years , player_names):
    """
    Loads player stats from a given CSV file and extracts data dicts 
    for the specified list of players.                         
    Returns a dictionary mapping player names to their statistics dictionary.
    """

    # Normalize input years to list format to build the file suffix
    years_suffix = "_".join(map(str, sorted(years)))
    filename = f"player_stats_{years_suffix}.csv"

    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    csv_path = os.path.join(script_dir, filename)

    df = pd.read_csv(csv_path)
    df = df[df['surface'] == 'Overall']
    df = df[df['player_name'].isin(player_names)]
    
    player_dicts = {}
    
    # Iterate over filtered rows and construct player data dictionaries
    for _, row in df.iterrows():
        name = row['player_name']
        
        player_data = {
            'name': name,
            'p_serve_mean': float(row['p_serve_mean']),
            'p_serve_std': float(row['p_serve_std']),
            'p_return_mean': float(row['p_return_mean']),
            'p_return_std': float(row['p_return_std'])
        }
        
        player_dicts[name] = player_data
        
    return player_dicts

def plot_head_to_head_histogram(player_A, player_B, title, num_simulations=30000, batch_size=300):
    """
    Simulates head-to-head matches, groups them into batches of 300,
    and plots the histogram of the sample means
    """
    # Run the simulations 
    raw_probabilities = simulate_single_match(player_A, player_B, size=num_simulations)

    # Group into ensembles (batches) and calculate sample means
    num_batches = num_simulations // batch_size
    
    # Reshape the 1D array into a 2D matrix of shape (100, 300)
    # Then calculate the mean across axis=1 (which means averaging across the columns for each row)
    batched_means = raw_probabilities.reshape(num_batches, batch_size).mean(axis=1)
        
    # Fit a normal distribution to the batched means
    mu, std = norm.fit(batched_means)
    
    # Create the histogram
    plt.figure(figsize=(10, 6))
    
    num_hist_bins = 15 
    
    plt.hist(batched_means, bins=num_hist_bins, density=True, alpha=0.6, color='skyblue', edgecolor='black')
    
    # Plot the original Gaussian (Normal) PDF
    original_mu = original_head_to_head_results[title]["mu"]
    original_sigma = original_head_to_head_results[title]["sigma"]
    x = np.linspace(original_mu - 4 * original_sigma, original_mu + 4 * original_sigma, 1000)
    y = norm.pdf(x, loc=original_mu, scale=original_sigma)
    plt.plot(x, y, color='grey', linewidth=2, label=f'Original Gaussian fit\n$\mu={original_mu:.4f}$, $\sigma={original_sigma:.4f}$')

    plt.xlim(0.25, 0.75)
    plt.ylim(0, 25)

    # Plot the Gaussian (Normal) PDF
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, linewidth=2, color="black", label=f'Gaussian fit\n$\mu={mu:.3f}$, $\sigma={std:.3f}$')
    
    # Add labels and title
    plt.title(f'Head-to-Head: {player_A["name"]} vs. {player_B["name"]}\n({title})')
    plt.xlabel('PmA')
    plt.ylabel('Bin Size')
    plt.legend()
    
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    file_path = os.path.join(script_dir, f"{title}.pdf")

    plt.savefig(file_path, bbox_inches='tight')
    plt.close()

def simulate_tournaments(df_players, num_sims=1000, field_return_mean=None):
    """
    Simulates 128-player knockout tournaments simultaneously
    """
    n_players = len(df_players)

    if field_return_mean is None:
        field_return_mean = df_players['p_return_mean'].mean()

    mean_serve_std = df_players['p_serve_std'].mean()
    mean_return_std = df_players['p_return_std'].mean()   
    df_players['p_serve_std'] = df_players['p_serve_std'].fillna(mean_serve_std)
    df_players['p_return_std'] = df_players['p_return_std'].fillna(mean_return_std)

    # Extract stats into flat 1D NumPy arrays for fast indexing
    mu_s = df_players['p_serve_mean'].values
    sig_s = df_players['p_serve_std'].values
    mu_r = df_players['p_return_mean'].values
    
    # result_matrix[i, j] will store how many matches player 'i' won in tournament 'j'
    results_matrix = np.zeros((n_players, num_sims), dtype=np.uint8)
    
    # Initialize the active players matrix of shape (128, num_sims)
    active_players = rng.random(size=(128, num_sims)).argsort(axis=0)
    
    num_rounds = 7 
    
    for round_num in range(1, num_rounds+1):
        # Extract pairs for the current round
        idx_A = active_players[0::2, :] # shape: (matches_in_round, num_sims)
        idx_B = active_players[1::2, :]
        
        # Compute adjusted means
        adj_mu_A_serve = mu_s[idx_A] - (mu_r[idx_B] - field_return_mean)
        adj_mu_B_serve = mu_s[idx_B] - (mu_r[idx_A] - field_return_mean)
    
        # Draw performance based on the adjusted means    
        p_A_serve = get_truncated_normal(adj_mu_A_serve, sig_s[idx_A], 0.001, 0.999, size=adj_mu_A_serve.shape, random_state=rng)
        p_B_serve = get_truncated_normal(adj_mu_B_serve, sig_s[idx_B], 0.001, 0.999, size=adj_mu_B_serve.shape, random_state=rng)
        
        # Mathematical analytical engine pipeline
        p_game_A_serve = compute_game_win_probability(p_A_serve)
        p_game_B_serve = compute_game_win_probability(p_B_serve)
        p_tie_break_A = compute_tiebreak_win_probability(p_A_serve, p_B_serve)
        
        p_set_A = compute_set_win_probability(
            p_game_A_serve, 
            p_game_B_serve, 
            p_tie_break_A, 
        )
        p_match_A = compute_match_win_probability(p_set_A)
        
        # Decide winners based on a single array of random uniform numbers
        random_draws = rng.random(size=p_match_A.shape)
        a_wins_mask = random_draws < p_match_A
        
        # Select winning player IDs using np.where
        winners = np.where(a_wins_mask, idx_A, idx_B)
        
        # Award 1 point (round won) in the results_matrix for the winners
        results_matrix[winners, np.arange(num_sims)] += 1
        
        # Update active players for the next round (size cuts in half)
        active_players = winners
        
    return results_matrix

########################################################################
########## Part 4: Monte Carlo Simulation of 2007 Grand Slams ##########
########################################################################

# Loading the necessary dataframes for the tournament simulations
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

def run_simulate_tournament(players_list, surface_stats_df, surface='Hard', num_sims=1000):
    """
    Simulates a single knockout tournament for a given list of players and surface.
    Returns dict:
        'players_df': 128-row DataFrame.
        'results_matrix': NumPy array of tournament rounds won.
        'summary_df': Processed DataFrame.
    """
    # 1. Filter surface-specific stats and extract overall baseline stats from the unified dataset
    df_surface = surface_stats_df[surface_stats_df['surface'] == surface].drop_duplicates(subset=['player_name']).copy()
    
    # Calculate baseline surface defaults as final fallback for completely unseen players
    default_s_mean = df_surface['p_serve_mean'].mean()
    default_s_std = df_surface['p_serve_std'].mean()
    default_r_mean = df_surface['p_return_mean'].mean()
    default_r_std = df_surface['p_return_std'].mean()
        
    # 2. Merge tournament players with surface-specific stats
    df_players = pd.DataFrame({'player_name': players_list}).merge(df_surface, on='player_name', how='left')
    df_players['surface'] = surface
        
    # 3. Fill remaining missing values with surface/field default averages
    df_players['p_serve_mean'] = df_players['p_serve_mean'].fillna(default_s_mean)
    df_players['p_serve_std'] = df_players['p_serve_std'].fillna(default_s_std)
    df_players['p_return_mean'] = df_players['p_return_mean'].fillna(default_r_mean)
    df_players['p_return_std'] = df_players['p_return_std'].fillna(default_r_std)
    
    # 3. Calculate tournament-specific baseline and run the core engine
    tournament_field_return = df_players['p_return_mean'].mean()
    results_matrix = simulate_tournaments(
        df_players=df_players,
        num_sims=num_sims,
        field_return_mean=tournament_field_return
    )

    # 4. Process tournament outcomes
    titles_won = np.sum(results_matrix == 7, axis=1)
    
    summary_df = pd.DataFrame({
        'player_name': df_players['player_name'],
        'win_probability': (titles_won / num_sims) * 100,
        'tournament_wins': titles_won,
    }).sort_values(by='win_probability', ascending=False).reset_index(drop=True)
    
    return {'players_df': df_players,
        'results_matrix': results_matrix,
        'summary_df': summary_df}

def generate_table_5(grand_slam_results, players_list):
    """
    Takes the raw simulation results dictionary and constructs Table 5 from the article.
    """
    analysis_dict = {player: [] for player in players_list}
    analysis_dict['Tournament'] = list(grand_slam_results.keys())
    
    for t_name, data in grand_slam_results.items():
        df_players = data['players_df']
        res_matrix = data['results_matrix']
        
        # Boolean mask where True means the player won 7 rounds (the tournament)
        champions_mask = (res_matrix == 7)
        
        for player in players_list:
            # Find the player's index in this specific tournament
            player_idx = df_players.index[df_players['player_name'] == player].tolist()
            
            if player_idx:
                # Sum the True values across the 1000 columns for this player
                wins = np.sum(champions_mask[player_idx[0], :])
            else:
                wins = 0
                
            analysis_dict[player].append(wins)
            
    # Format the table
    t5 = pd.DataFrame(analysis_dict)
    t5.set_index('Tournament', inplace=True)
    t5 = t5[players_list] # Enforce column order
    
    return t5

def plot_player_tournament_histogram(grand_slam_results, tournament_name, player_name, height, title):
    """
    Generates a histogram of the number of rounds won by a specific player
    in a specific tournament out of 1,000 simulations, similar to Figures 26-29 in the paper.
    """
        
    t_results = grand_slam_results[tournament_name]
    players_df = t_results['players_df']
    results_matrix = t_results['results_matrix']
    
    # Find the player's index in the DataFrame (to locate the corresponding row in the matrix)
    player_indices = players_df.index[players_df['player_name'] == player_name].tolist()
            
    player_idx = player_indices[0]
    
    # Extract the player's results vector (expected size is 1000)
    player_results = results_matrix[player_idx, :]
    
    # Count the frequency of each number of rounds won (0 to 7)
    rounds_won, counts = np.unique(player_results, return_counts=True)
    
    # Create full arrays from 0 to 7 in case the player didn't reach certain rounds in any simulation
    all_rounds = np.arange(8)
    all_counts = np.zeros(8, dtype=int)
    
    # Update the full array with the actual results
    for r, c in zip(rounds_won, counts):
        if r <= 7:
            all_counts[r] = c
            
    # Plot the graph
    plt.figure(figsize=(10, 6))
    
    # Use bar chart to simulate a histogram for discrete values
    plt.bar(all_rounds, all_counts, color='skyblue', edgecolor='black', alpha=0.8, width=0.8)

    plt.ylim(0, height)
    
    # Format the graph to match the paper's style
    plt.title(f'{player_name} in {len(player_results)} random draw {tournament_name} tournament\n(Figure {title})', fontsize=12)
    plt.xlabel('Rounds won', fontsize=12)
    plt.ylabel('Count', fontsize=12)
            
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    file_name = f"Figure {title}.pdf"
    file_path = os.path.join(script_dir, file_name)
    plt.savefig(file_path, bbox_inches='tight')
    plt.close()

#######################################################################
################### Part 5: US Open 2026 Prediction ###################
#######################################################################

us_open_2026_players = [
    "Alexander Zverev",
    "Lorenzo Sonego",
    "Quentin Halys",
    "Facundo Diaz Acosta",
    "Grigor Dimitrov",
    "Alexei Popyrin",
    "Yannick Hanfmann",
    "Alejandro Tabilo",
    "Luciano Darderi",
    "Harry Wendelken",
    "Dalibor Svrcina",
    "Valentin Royer",
    "Dane Sweeny",
    "Corentin Moutet",
    "Arthur Fery",
    "Lorenzo Musetti",
    "Rafael Jodar",
    "Thanasi Kokkinakis",
    "Fabian Marozsan",
    "Michael Zheng",
    "Zachary Svajda",
    "Daniel Altmaier",
    "Juan Manuel Cerundolo",
    "Casper Ruud",
    "Zizou Bergs",
    "Carlos Taberner",
    "Jesper De Jong",
    "Francesco Passaro",
    "Jan Choinski",
    "Botic Van De Zandschulp",
    "Andrea Guerrieri",
    "Alex De Minaur",
    "Felix Auger Aliassime",
    "Rinky Hijikata",
    "Roman Andres Burruchaga",
    "Karen Khachanov",
    "Alex Molcan",
    "Benjamin Bonzi",
    "Marcos Giron",
    "Ignacio Buse",
    "Jakub Mensik",
    "Shintaro Mochizuki",
    "Jurij Rodionov",
    "Giovanni Mpetshi Perricard",
    "Adolfo Daniel Vallejo",
    "Gael Monfils",
    "Nuno Borges",
    "Learner Tien",
    "Taylor Fritz",
    "Darwin Blanch",
    "Mattia Bellucci",
    "Zsombor Piros",
    "Camilo Ugo Carabelli",
    "Jan Lennard Struff",
    "Filip Misolic",
    "Francisco Cerundolo",
    "Alexander Blockx",
    "Tomas Barrios Vera",
    "Juncheng Shang",
    "Marco Trungelliti",
    "Nishesh Basavareddy",
    "Tristan Schoolkate",
    "Francisco Comesana",
    "Flavio Cobolli",
    "Daniil Medvedev",
    "Hugo Gaston",
    "Sebastian Gorzny",
    "Raphael Collignon",
    "Jaume Munar",
    "Terence Atmane",
    "Sho Shimabukuro",
    "Arthur Rinderknech",
    "Valentin Vacherot",
    "Aleksandar Kovacevic",
    "Kamil Majchrzak",
    "Hamad Medjedovic",
    "Aleksandar Vukic",
    "Rei Sakamoto",
    "Martin Damm",
    "Frances Tiafoe",
    "Brandon Nakashima",
    "Sebastian Baez",
    "Alex Michelsen",
    "Federico Cina",
    "Daniel Merida Aguilar",
    "Marton Fucsovics",
    "Marin Cilic",
    "Andrey Rublev",
    "Tomas Martin Etcheverry",
    "Vit Kopriva",
    "Martin Landaluce",
    "Jacob Fearnley",
    "Matteo Berrettini",
    "Stan Wawrinka",
    "Mariano Navone",
    "Novak Djokovic",
    "Ben Shelton",
    "Tallon Griekspoor",
    "Damir Dzumhur",
    "Hubert Hurkacz",
    "Miomir Kecmanovic",
    "Denis Shapovalov",
    "Luca Van Assche",
    "Cameron Norrie",
    "Jiri Lehecka",
    "Pablo Carreno Busta",
    "Toby Samuel",
    "Tomas Machac",
    "Lloyd Harris",
    "Jack Kennedy",
    "Stefanos Tsitsipas",
    "Arthur Fils",
    "Alexander Bublik",
    "J.J. Wolf",
    "Thiago Agustin Tirante",
    "Adrian Mannarino",
    "Dino Prizmic",
    "Alexander Shevchenko",
    "Coleman Wong",
    "Tommy Paul",
    "Matteo Arnaldi",
    "James Duckworth",
    "Yibing Wu",
    "Adam Walton",
    "Jaime Faria",
    "Jenson Brooksby",
    "Roman Safiullin",
    "Carlos Alcaraz"
]

#######################################################################
######################### We Are Ready to Go! #########################
#######################################################################

def main():
    print("=== Loading and Processing the Data ===")

    print("Processing 2007 season...")
    create_player_stats_files([2007])
    print("\nProcessing combined 2025-2026 seasons...")
    create_player_stats_files([2025, 2026])
    
    print("\n=== Head-to-Head Simulations (Figures 16-21) ===")
    # Extracting player stats based on the 2007 overall dataset
    players_stats = extract_players_data([2007], player_names=target_players)

    players_mapping = {
        "Federer": players_stats["Roger Federer"],
        "Nadal": players_stats["Rafael Nadal"],
        "Roddick": players_stats["Andy Roddick"],
        "Blake": players_stats["James Blake"]}

    # Running and plotting head-to-head simulations (Figures 16-21)
    for i in range(16, 22): # Original numbers of the figures
        fig_key = f'Figure {i}'
        fig_data = original_head_to_head_results[fig_key]
        name_A = fig_data["player_A"]
        name_B = fig_data["player_B"]
        player_obj_A = players_mapping[name_A]
        player_obj_B = players_mapping[name_B]
        
        plot_head_to_head_histogram(player_obj_A, player_obj_B, fig_key)
    print("\nFigures 16-21 saved successfully.")

    print("\n=== Grand Slam Tournaments Simulations (Tabel 5, Figures 26-29) ===")
    
    print("\nRunning 1000 Monte Carlo simulations for all 2007 Grand Slams...")
    matches_df = pd.read_csv(os.path.join(script_dir, 'atp_matches_2007.csv'))
    stats_df = pd.read_csv(os.path.join(script_dir, 'player_stats_2007.csv'))
    tournaments = {'Australian Open': 'Hard', 'Roland Garros': 'Clay', 'Wimbledon': 'Grass', 'US Open': 'Hard'}
    grand_slam_results = {}
    for t_name, surface in tournaments.items():
        t_matches = matches_df[matches_df['tourney_name'] == t_name]
        players_128 = sorted(set(t_matches['winner_name']).union(t_matches['loser_name']))

        grand_slam_results[t_name] = run_simulate_tournament(players_list=players_128, surface_stats_df=stats_df, surface=surface, num_sims=1000)
    
    print("Reproducing table 5...")
    table_5 = generate_table_5(grand_slam_results, target_players)
    print(table_5)

    # Plotting specific tournament histograms (Figures 26-29)
    for i in range(len(target_players)):
        plot_player_tournament_histogram(grand_slam_results, 'Wimbledon', target_players[i], heights[i], fig_key_hist[i])
    print("\nFigures 26-29 saved successfully.")
    
    print("\n=== US Open 2026 Prediction ===")

    stats_2026_df = pd.read_csv(os.path.join(script_dir, 'player_stats_2025_2026.csv'))
    US_open_26_prediction = run_simulate_tournament(players_list=us_open_2026_players, surface_stats_df=stats_2026_df, surface='Hard', num_sims=10000)

    print("\nTop 10 Favorites to win US Open 2026:")
    print(US_open_26_prediction['summary_df'].head(10).to_string(index=False))
    
    print("\n=== Pipeline Execution Completed Successfully! ===")

if __name__ == "__main__":
    main()