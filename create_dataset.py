import os
import numpy as np
import pickle

data_dir = './data'
data = []
labels = []

for label in os.listdir(data_dir):
    for file in os.listdir(os.path.join(data_dir, label)):
        filepath = os.path.join(data_dir, label, file)
        data.append(np.load(filepath))
        labels.append(label)

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("✅ Dataset created and saved to 'data.pickle'")
