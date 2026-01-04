"""
**********************************************

                 BAR GRAPH
      ML2 - K-Nearest Neighbors Classifier 

**********************************************
"""

import pandas as pd
import matplotlib.pyplot as plt

# ML2 results
data_knn = { 
    'Model': ['K-Nearest Neighbors Classifier'], 
    'Accuracy': [0.8100399315459212], 
    'Precision': [0.8359087564385578], 
    'Recall': [0.9117174959871589], 
    'F1 Score': [0.872168905950096] 
}

df_plot_knn = pd.DataFrame(data_knn)

# Plot a bar chart 
df_plot_knn.plot.bar(x='Model', y=['Accuracy', 'Precision', 'Recall', 'F1 Score'], rot=0)

plt.title('Machine Learning 2 Performance')
plt.ylabel('Score')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()