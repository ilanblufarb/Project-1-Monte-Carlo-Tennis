# Monte Carlo Tennis: A Stochastic Markov Chain Model

**Author:** Ilan Blufarb  
**Context:** Final Project – Advanced Programming Course (taught by Dr. Amit Moscovich)  

## Overview
This project replicates and extends the stochastic tennis modeling framework introduced by Newton and Aslam (2009), *"Monte Carlo Tennis: A Stochastic Markov Chain Model"* (*Journal of Quantitative Analysis in Sports*, Vol. 5, Iss. 3, Article 7).

Instead of simulating matches on a point-by-point basis, the pipeline combines empirical point-level performance distributions with exact analytical Markov chain equations to compute game, set, and match win probabilities. The project includes:
1. **Model Validation (2007 Season):** Reproducing the original study's head-to-head match distributions (Figures 16–21) and 1,000-realization simulations of all four 2007 Grand Slam tournaments (Table 5, Figures 26–29).
2. **Forecast Extension (2026 US Open):** Extending the pipeline using 2025–2026 ATP hard-court statistics across 10,000 simulated tournaments to forecast title probabilities for the 2026 US Open.

---

## Methodology & Code Architecture
The entire workflow is implemented in `Final Project - Ilan Blufarb.py` and organized into five sequential modules:

1. **Data Processing (`create_player_stats_files`):** Cleans raw ATP match logs and derives match-level point-win probabilities on serve ($p_{\text{serve}}$) and return ($p_{\text{return}}$), computing player-specific Gaussian parameters ($\mu, \sigma$) both globally and by court surface (`Hard`, `Clay`, `Grass`).
2. **Analytical Markov Engine (`compute_*_win_probability`):** Computes exact closed-form and dynamic-programming probabilities for winning a game, tiebreak, set, and best-of-five match given single-point win probabilities.
3. **Vectorized Monte Carlo Engine (`simulate_single_match`, `simulate_tournaments`):** Adjusts match-day serve probabilities relative to opponent return strength, draws point probabilities from a truncated normal distribution (`scipy.stats.truncnorm`), and simulates $128 \times N$ knockout tournament matrices simultaneously using vectorized NumPy arrays and Boolean masks.
4. **2007 Grand Slam Replication (`run_simulate_tournament`, `generate_table_5`):** Runs 1,000 random-draw simulations for the 2007 Australian Open, Roland Garros, Wimbledon, and US Open, generating Table 5 and round-progression histograms.
5. **2026 US Open Prediction:** Applies the simulation engine (`num_sims=10000`) to the 2026 US Open player draw using combined 2025–2026 hard-court statistics.

---

## Repository Contents & Data Requirements
* `Final Project - Ilan Blufarb.py` – Complete Python pipeline (data preprocessing, analytical Markov functions, vectorized tournament simulator, and plotting).
* `Final Project - Ilan Blufarb.pdf` – Detailed project report and side-by-side comparison against Newton & Aslam (2009).

### Input Data
To run the script locally, place the following raw ATP match CSV files (from [Jeff Sackmann's ATP Match Archive](https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive/tree/main/atp)) in the same directory as the Python script:
* `atp_matches_2007.csv`
* `atp_matches_2025.csv`
* `atp_matches_2026.csv`

---

## Installation & Usage

### Prerequisites
* Python 3.9+
* Required libraries: `numpy`, `pandas`, `scipy`, `matplotlib`

```bash
pip install numpy pandas scipy matplotlib

```

### Running the Pipeline

```bash
python "Final Project - Ilan Blufarb.py"

```

### Outputs Generated

Running the script automatically generates:

**Processed Statistics:** `player_stats_2007.csv` and `player_stats_2025_2026.csv`

**Head-to-Head Plots:** `Figure 16.pdf` through `Figure 21.pdf`

**Wimbledon Round Histograms:** `Figure 26.pdf` through `Figure 29.pdf`

**Console Summary:** Reproduced Table 5 championship counts (2007 Grand Slams) and Top 10 win probabilities for the 2026 US Open.
