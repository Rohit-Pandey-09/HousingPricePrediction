import matplotlib.pyplot as plt

# Mean RMSE scores extracted from cross-validation in priceprediction.py
models = ['Linear Regression', 'Decision Tree', 'Random Forest']
rmse_scores = [192380.35, 188044.39, 129454.06]

# Set up the figure size
plt.figure(figsize=(8, 6))

# Create the bar chart with distinct colors
bars = plt.bar(models, rmse_scores, color=['#ff9999', '#66b3ff', '#99ff99'], edgecolor='black')

# Add labels and title
plt.xlabel('Predictive Models', fontsize=12, fontweight='bold')
plt.ylabel('Mean RMSE (Lower is Better)', fontsize=12, fontweight='bold')
plt.title('Model Performance Comparison (10-Fold CV)', fontsize=14, fontweight='bold')

# Add the exact values on top of each bar for clarity
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 2000, 
             f'{round(yval):,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Adjust the y-axis limit to give the labels room to breathe
plt.ylim(100000, 210000)

# Save the plot as an image file for Overleaf
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300)

# Display the plot
plt.show()