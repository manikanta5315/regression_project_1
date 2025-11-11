import matplotlib.pyplot as plt

models = ['Linear Regression', 'Decision Tree']
r2_scores = [0.62, 0.85]   # replace with your actual results

plt.bar(models, r2_scores, color=['skyblue', 'lightgreen'])
plt.title('Model Comparison - R² Score')
plt.ylabel('R² Score')
plt.ylim(0, 1)
plt.savefig('results/model_comparison.png')  # saves the image
plt.show()
