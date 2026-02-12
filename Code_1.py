
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 1: DATA PREPARATION
# ============================================================================

def prepare_persona_data(historical_data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate historical data by persona to compute baseline metrics.
    
    Parameters:
    -----------
    historical_data : DataFrame with columns
        - persona_id
        - num_quotes
        - num_policies (conversions)
        - baseline_premium
        - NPR (Normalized Price Response)
        - DES (Direct Elasticity Score)
    
    Returns:
    --------
    DataFrame with persona-level aggregated metrics
    """
    
    persona_agg = historical_data.groupby('persona_id').agg({
        'num_quotes': 'sum',
        'num_policies': 'sum',
        'baseline_premium': 'mean',
        'NPR': 'mean',
        'DES': 'mean'
    }).reset_index()
    
    # Rename for clarity
    persona_agg.columns = ['persona_id', 'N_q', 'N_pol', 'P0', 'NPR', 'DES']
    
    return persona_agg


# ============================================================================
# STEP 2: PARAMETER ESTIMATION - BASELINE CONVERSION c0
# ============================================================================

def estimate_baseline_conversion(persona_data: pd.DataFrame, 
                                 shrinkage_param: float = 1000.0,
                                 clip_bounds: Tuple[float, float] = (0.01, 0.99)) -> pd.DataFrame:
    """
    Estimate baseline conversion rate c0 with empirical Bayes shrinkage.
    
    Parameters:
    -----------
    persona_data : DataFrame with N_q (quotes) and N_pol (policies)
    shrinkage_param : m parameter for shrinkage (higher = more shrinkage)
    clip_bounds : (min, max) bounds for clipping conversion rates
    
    Returns:
    --------
    DataFrame with added c0 column
    """
    
    # Raw conversion rate per persona
    persona_data['c0_raw'] = persona_data['N_pol'] / persona_data['N_q']
    
    # Global conversion rate
    c0_global = persona_data['N_pol'].sum() / persona_data['N_q'].sum()
    
    # Shrinkage weight (lambda)
    persona_data['lambda'] = persona_data['N_q'] / (persona_data['N_q'] + shrinkage_param)
    
    # Shrunk conversion rate
    persona_data['c0'] = (persona_data['lambda'] * persona_data['c0_raw'] + 
                          (1 - persona_data['lambda']) * c0_global)
    
    # Clip to avoid extreme values
    persona_data['c0'] = persona_data['c0'].clip(*clip_bounds)
    
    print(f"Global baseline conversion: {c0_global:.4f}")
    print(f"Persona c0 range: [{persona_data['c0'].min():.4f}, {persona_data['c0'].max():.4f}]")
    
    return persona_data


# ============================================================================
# STEP 3: PARAMETER ESTIMATION - SENSITIVITY PARAMETER k
# ============================================================================

def estimate_sensitivity_parameter(persona_data: pd.DataFrame,
                                   NPR_clip: float = 15.0,
                                   k_clip: float = 100.0) -> pd.DataFrame:
    """
    Estimate sensitivity parameter k from NPR and DES.
    
    Parameters:
    -----------
    persona_data : DataFrame with NPR, DES, and c0 columns
    NPR_clip : maximum absolute value for NPR (winsorization)
    k_clip : maximum absolute value for k parameter
    
    Returns:
    --------
    DataFrame with added k_p column
    """
    
    # Clip NPR to avoid extreme values
    persona_data['NPR_clipped'] = persona_data['NPR'].clip(-NPR_clip, NPR_clip)
    
    # Compute effective NPR
    persona_data['NPR_eff'] = persona_data['DES'] * persona_data['NPR_clipped']
    
    # Compute k parameter
    # k_p = -NPR_eff / (1 - c0)
    persona_data['k_p'] = -persona_data['NPR_eff'] / (1 - persona_data['c0'])
    
    # Clip k to avoid extreme sensitivities
    persona_data['k_p'] = persona_data['k_p'].clip(-k_clip, k_clip)
    
    print(f"\nNPR_eff range: [{persona_data['NPR_eff'].min():.4f}, {persona_data['NPR_eff'].max():.4f}]")
    print(f"k_p range: [{persona_data['k_p'].min():.4f}, {persona_data['k_p'].max():.4f}]")
    
    return persona_data


# ============================================================================
# STEP 4: CONVERSION CURVE COMPUTATION
# ============================================================================

def logit(p: np.ndarray) -> np.ndarray:
    """Compute logit transformation: log(p/(1-p))"""
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute sigmoid (logistic) function: 1/(1+exp(-z))"""
    return 1 / (1 + np.exp(-z))


def compute_conversion(c0: float, k: float, discount: np.ndarray) -> np.ndarray:
    """
    Compute conversion probability using logistic form.
    
    c(d) = sigmoid(logit(c0) + k * d)
    
    Parameters:
    -----------
    c0 : baseline conversion at d=0
    k : sensitivity parameter
    discount : array of discount values (e.g., 0.0, 0.01, ..., 0.05)
    
    Returns:
    --------
    Array of conversion probabilities
    """
    
    logit_c0 = logit(c0)
    z = logit_c0 + k * discount
    conversion = sigmoid(z)
    
    return conversion


# ============================================================================
# STEP 5: REVENUE COMPUTATION AND OPTIMIZATION
# ============================================================================

def compute_revenue_grid(persona_data: pd.DataFrame,
                        discount_grid: np.ndarray) -> pd.DataFrame:
    """
    Compute revenue for each persona across discount grid.
    
    Parameters:
    -----------
    persona_data : DataFrame with persona parameters (c0, k_p, N_q, P0)
    discount_grid : array of discount values to evaluate
    
    Returns:
    --------
    DataFrame with revenues for each persona-discount combination
    """
    
    results = []
    
    for _, row in persona_data.iterrows():
        persona_id = row['persona_id']
        c0 = row['c0']
        k = row['k_p']
        N_q = row['N_q']
        P0 = row['P0']
        
        for d in discount_grid:
            # Compute conversion at this discount
            c_d = compute_conversion(c0, k, np.array([d]))[0]
            
            # Compute revenue: R(d) = N_q * P0 * (1-d) * c(d)
            revenue = N_q * P0 * (1 - d) * c_d
            
            results.append({
                'persona_id': persona_id,
                'discount': d,
                'conversion': c_d,
                'revenue': revenue,
                'baseline_conversion': c0,
                'baseline_revenue': N_q * P0 * c0
            })
    
    revenue_df = pd.DataFrame(results)
    return revenue_df


def find_optimal_discounts(revenue_df: pd.DataFrame) -> pd.DataFrame:
    """
    Find optimal discount for each persona that maximizes revenue.
    
    Parameters:
    -----------
    revenue_df : DataFrame from compute_revenue_grid
    
    Returns:
    --------
    DataFrame with optimal discount per persona
    """
    
    # Find discount that maximizes revenue for each persona
    idx_max = revenue_df.groupby('persona_id')['revenue'].idxmax()
    optimal_df = revenue_df.loc[idx_max].copy()
    
    # Compute revenue lift
    optimal_df['revenue_lift'] = (optimal_df['revenue'] / optimal_df['baseline_revenue'] - 1) * 100
    optimal_df['conversion_lift'] = (optimal_df['conversion'] / optimal_df['baseline_conversion'] - 1) * 100
    
    # Select key columns
    optimal_df = optimal_df[['persona_id', 'discount', 'conversion', 'revenue', 
                             'revenue_lift', 'conversion_lift']].reset_index(drop=True)
    
    return optimal_df


# ============================================================================
# STEP 6: DEPLOYMENT READY FUNCTION
# ============================================================================

def get_optimal_discount_for_quote(persona_id: int, 
                                   optimal_discounts: pd.DataFrame) -> float:
    """
    Lookup optimal discount for a given persona at quote time.
    
    Parameters:
    -----------
    persona_id : persona identifier for the quote
    optimal_discounts : DataFrame from find_optimal_discounts
    
    Returns:
    --------
    Optimal discount as a float (e.g., 0.03 for 3%)
    """
    
    result = optimal_discounts[optimal_discounts['persona_id'] == persona_id]
    
    if len(result) == 0:
        print(f"Warning: Persona {persona_id} not found. Returning 0% discount.")
        return 0.0
    
    return result['discount'].values[0]


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_discount_optimization_pipeline(historical_data: pd.DataFrame,
                                      discount_grid: np.ndarray = None,
                                      shrinkage_param: float = 1000.0,
                                      NPR_clip: float = 15.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete pipeline for persona-based discount optimization.
    
    Parameters:
    -----------
    historical_data : DataFrame with historical quote/conversion data
    discount_grid : array of discounts to evaluate (default: 0% to 5% in 0.5% steps)
    shrinkage_param : shrinkage parameter for conversion estimation
    NPR_clip : clipping threshold for NPR values
    
    Returns:
    --------
    Tuple of (persona_parameters, optimal_discounts)
    """
    
    if discount_grid is None:
        discount_grid = np.arange(0, 0.051, 0.005)  # 0% to 5% in 0.5% steps
    
    print("="*70)
    print("DISCOUNT OPTIMIZATION PIPELINE")
    print("="*70)
    
    # Step 1: Prepare data
    print("\nSTEP 1: Preparing persona data...")
    persona_data = prepare_persona_data(historical_data)
    print(f"Number of personas: {len(persona_data)}")
    
    # Step 2: Estimate baseline conversion
    print("\nSTEP 2: Estimating baseline conversion rates...")
    persona_data = estimate_baseline_conversion(persona_data, shrinkage_param)
    
    # Step 3: Estimate sensitivity parameter
    print("\nSTEP 3: Estimating sensitivity parameters...")
    persona_data = estimate_sensitivity_parameter(persona_data, NPR_clip)
    
    # Step 4 & 5: Compute revenue grid and find optimal discounts
    print("\nSTEP 4-5: Computing revenue across discount grid and optimizing...")
    revenue_df = compute_revenue_grid(persona_data, discount_grid)
    optimal_discounts = find_optimal_discounts(revenue_df)
    
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE")
    print("="*70)
    print(f"\nOptimal discount summary:")
    print(f"  Mean discount: {optimal_discounts['discount'].mean()*100:.2f}%")
    print(f"  Median discount: {optimal_discounts['discount'].median()*100:.2f}%")
    print(f"  Discount range: [{optimal_discounts['discount'].min()*100:.1f}%, "
          f"{optimal_discounts['discount'].max()*100:.1f}%]")
    print(f"  Mean revenue lift: {optimal_discounts['revenue_lift'].mean():.2f}%")
    
    return persona_data, optimal_discounts


print("✓ All functions defined successfully!")
print("\nTo use this code, provide a DataFrame 'historical_data' with columns:")
print("  - persona_id")
print("  - num_quotes")
print("  - num_policies")
print("  - baseline_premium")
print("  - NPR")
print("  - DES")