"""
**********************************************

                BAR GRAPH
          ML1 - Logistic Regression

**********************************************
"""

import pandas as pd
import matplotlib.pyplot as plt

# ML1 results
data_lr = { 
    'Model': ['Logistic Regression'], 
    'Accuracy': [0.930405019965773], 
    'Precision': [0.946031746031746], 
    'Recall': [0.956661316211878], 
    'F1 Score': [0.951316839584996] 
}

df_plot_lr = pd.DataFrame(data_lr)

# Plot a bar chart 
df_plot_lr.plot.bar(x='Model', y=['Accuracy', 'Precision', 'Recall', 'F1 Score'], rot=0) 

plt.title('Machine Learning 1 Performance')
plt.ylabel('Score')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
