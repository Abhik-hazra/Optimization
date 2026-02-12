
# ============================================================================
# EXAMPLE USAGE WITH SYNTHETIC DATA
# ============================================================================

# Create synthetic example data for 16 personas
np.random.seed(42)

n_personas = 16

synthetic_data = pd.DataFrame({
    'persona_id': range(1, n_personas + 1),
    'num_quotes': np.random.randint(5000, 50000, n_personas),
    'num_policies': None,  # Will compute based on conversion
    'baseline_premium': np.random.uniform(15000, 50000, n_personas),
    'NPR': np.random.uniform(-8, -2, n_personas),  # Negative: higher price → lower conversion
    'DES': np.random.uniform(0.3, 1.0, n_personas)  # Reliability score
})

# Generate policies based on realistic conversion rates (5-25%)
base_conversion = np.random.uniform(0.05, 0.25, n_personas)
synthetic_data['num_policies'] = (synthetic_data['num_quotes'] * base_conversion).astype(int)

print("SYNTHETIC DATA FOR DEMONSTRATION:")
print("="*70)
print(synthetic_data.head(10))
print(f"\nTotal quotes: {synthetic_data['num_quotes'].sum():,}")
print(f"Total policies: {synthetic_data['num_policies'].sum():,}")

# Run the complete pipeline
persona_params, optimal_discounts = run_discount_optimization_pipeline(
    historical_data=synthetic_data,
    discount_grid=np.arange(0, 0.051, 0.005),  # 0% to 5% in 0.5% steps
    shrinkage_param=1000.0,
    NPR_clip=15.0
)

print("\n" + "="*70)
print("PERSONA PARAMETERS (First 5 personas):")
print("="*70)
print(persona_params[['persona_id', 'c0', 'k_p', 'NPR_eff', 'P0']].head())

print("\n" + "="*70)
print("OPTIMAL DISCOUNTS (First 10 personas):")
print("="*70)
print(optimal_discounts.head(10))

# Example: Get discount for a specific quote
print("\n" + "="*70)
print("STEP 6: DEPLOYMENT EXAMPLE")
print("="*70)
print("\nScenario: New quote comes in for Persona 5")
optimal_discount = get_optimal_discount_for_quote(5, optimal_discounts)
print(f"Recommended discount: {optimal_discount*100:.1f}%")

# Show distribution of optimal discounts
print("\n" + "="*70)
print("DISCOUNT DISTRIBUTION ACROSS PERSONAS:")
print("="*70)
discount_counts = optimal_discounts['discount'].value_counts().sort_index()
for disc, count in discount_counts.items():
    print(f"  {disc*100:4.1f}%: {count:2d} personas {'█'*count}")