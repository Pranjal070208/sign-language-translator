import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the data
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Get raw data and labels
raw_data = data_dict['data']
raw_labels = data_dict['labels']

# Filter out data entries that don't have the same length
expected_length = len(raw_data[0])
filtered_data = []
filtered_labels = []

for item, label in zip(raw_data, raw_labels):
    if isinstance(item, (list, np.ndarray)) and len(item) == expected_length:
        filtered_data.append(item)
        filtered_labels.append(label)

# Convert to numpy arrays
data = np.asarray(filtered_data)
labels = np.asarray(filtered_labels)

# Split the data
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Train the model
model = RandomForestClassifier()
model.fit(x_train, y_train)

# Make predictions
y_predict = model.predict(x_test)

# Evaluate the model
score = accuracy_score(y_predict, y_test)
print('{}% of samples were classified correctly!'.format(score * 100))

# Save the model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)
