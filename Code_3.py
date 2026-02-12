
# ============================================================================
# ADDITIONAL UTILITIES AND VISUALIZATIONS
# ============================================================================

def apply_business_constraints(optimal_discounts: pd.DataFrame,
                               max_avg_discount: float = None,
                               max_discount_per_persona: float = None,
                               min_revenue_lift: float = None) -> pd.DataFrame:
    """
    Apply business constraints to optimal discounts.
    
    Parameters:
    -----------
    optimal_discounts : DataFrame from find_optimal_discounts
    max_avg_discount : maximum average discount across portfolio (e.g., 0.025 for 2.5%)
    max_discount_per_persona : cap on individual persona discount (e.g., 0.03 for 3%)
    min_revenue_lift : minimum required revenue lift to offer discount
    
    Returns:
    --------
    DataFrame with constrained discounts
    """
    
    constrained = optimal_discounts.copy()
    
    print("\nAPPLYING BUSINESS CONSTRAINTS:")
    print("="*70)
    
    # Cap individual persona discounts
    if max_discount_per_persona is not None:
        before = constrained['discount'].mean()
        constrained['discount'] = constrained['discount'].clip(upper=max_discount_per_persona)
        after = constrained['discount'].mean()
        print(f"✓ Capped persona discounts at {max_discount_per_persona*100:.1f}%")
        print(f"  Mean discount changed: {before*100:.2f}% → {after*100:.2f}%")
    
    # Ensure minimum revenue lift
    if min_revenue_lift is not None:
        before_count = len(constrained)
        mask = constrained['revenue_lift'] >= min_revenue_lift
        constrained.loc[~mask, 'discount'] = 0.0
        after_count = mask.sum()
        print(f"✓ Required minimum revenue lift: {min_revenue_lift:.2f}%")
        print(f"  Personas with positive discount: {before_count} → {after_count}")
    
    # Scale down if average exceeds budget
    if max_avg_discount is not None:
        current_avg = constrained['discount'].mean()
        if current_avg > max_avg_discount:
            scale_factor = max_avg_discount / current_avg
            constrained['discount'] = constrained['discount'] * scale_factor
            print(f"✓ Scaled discounts to meet avg budget of {max_avg_discount*100:.1f}%")
            print(f"  Scale factor applied: {scale_factor:.3f}")
            print(f"  New average discount: {constrained['discount'].mean()*100:.2f}%")
    
    return constrained


def create_conversion_curves_table(persona_params: pd.DataFrame,
                                  selected_personas: list = None) -> pd.DataFrame:
    """
    Generate conversion rate predictions across discount range for selected personas.
    
    Parameters:
    -----------
    persona_params : DataFrame with persona parameters
    selected_personas : list of persona_ids to show (default: first 5)
    
    Returns:
    --------
    DataFrame with conversion rates across discount grid
    """
    
    if selected_personas is None:
        selected_personas = persona_params['persona_id'].head(5).tolist()
    
    discount_range = np.arange(0, 0.051, 0.01)  # 0%, 1%, 2%, 3%, 4%, 5%
    
    results = []
    
    for pid in selected_personas:
        persona = persona_params[persona_params['persona_id'] == pid].iloc[0]
        c0 = persona['c0']
        k = persona['k_p']
        
        row = {'persona_id': pid, 'c0': c0, 'k_p': k}
        
        for d in discount_range:
            conv = compute_conversion(c0, k, np.array([d]))[0]
            row[f'{int(d*100)}%'] = conv
        
        results.append(row)
    
    return pd.DataFrame(results)


def generate_deployment_lookup_table(optimal_discounts: pd.DataFrame) -> pd.DataFrame:
    """
    Create a clean lookup table for deployment.
    
    Parameters:
    -----------
    optimal_discounts : DataFrame from find_optimal_discounts
    
    Returns:
    --------
    Simple lookup table with persona_id and optimal_discount_pct
    """
    
    lookup = optimal_discounts[['persona_id', 'discount']].copy()
    lookup['optimal_discount_pct'] = (lookup['discount'] * 100).round(2)
    lookup = lookup[['persona_id', 'optimal_discount_pct']]
    
    return lookup


# Example: Apply business constraints
print("\n" + "="*70)
print("BUSINESS CONSTRAINTS EXAMPLE")
print("="*70)

constrained_discounts = apply_business_constraints(
    optimal_discounts,
    max_avg_discount=0.03,      # Average portfolio discount ≤ 3%
    max_discount_per_persona=0.04,  # No persona gets > 4%
    min_revenue_lift=5.0        # Must lift revenue by at least 5%
)

print("\nCONSTRAINED DISCOUNTS (First 10):")
print(constrained_discounts[['persona_id', 'discount', 'revenue_lift']].head(10))

# Show conversion curves for selected personas
print("\n" + "="*70)
print("CONVERSION CURVES FOR SELECTED PERSONAS")
print("="*70)

conv_curves = create_conversion_curves_table(persona_params, selected_personas=[1, 2, 3, 4, 5])
print(conv_curves.to_string(index=False))

# Generate deployment table
print("\n" + "="*70)
print("DEPLOYMENT LOOKUP TABLE (All 16 Personas)")
print("="*70)

lookup_table = generate_deployment_lookup_table(constrained_discounts)
print(lookup_table.to_string(index=False))

# Save to CSV
lookup_table.to_csv('optimal_discount_lookup.csv', index=False)
print("\n✓ Lookup table saved to 'optimal_discount_lookup.csv'")