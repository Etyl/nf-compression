import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA



embeddings = np.load("outputs/2026-04-12_21-38-44/chb01_03/embeddings.npy")
labels = np.zeros(embeddings.shape[0])
labels[16976:27216] = 1
reducer = PCA(n_components=2)
embedding_2d = reducer.fit_transform(embeddings)

plt.figure(figsize=(8, 6))
plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=labels, cmap="coolwarm", s=5)
plt.colorbar(label="Label")
plt.tight_layout()
plt.show()