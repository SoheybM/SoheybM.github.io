# Lab 03 — Clustering & Dimensionality Reduction

This laboratory explored unsupervised learning with K-means, image color quantization, and dimensionality reduction with principal component analysis (PCA). A supervised linear discriminant analysis (LDA) classifier was compared with Gaussian Naive Bayes on the Olivetti faces dataset.

## Main topics

- K-means implemented in NumPy: assignments, centroid updates, squared-distance objective and convergence
- random and distance-weighted initialization; multiple restarts
- RGB color quantization with 2, 4, 8 and 16 centroids; visual quality versus palette size
- PCA from the training covariance matrix using an eigendecomposition
- explained variance, eigenvectors, projection and reconstruction
- comparison of classification accuracy and inference time versus retained components
- supervised LDA using scikit-learn

## Selected results

On the imbalanced synthetic dataset (1,200 points, three clusters), a single distance-weighted initialization gave J = 6,392.69; five restarts reduced J to 1,864.65 (about 70.8% lower). These are within-cluster squared-distance objectives, not accuracy percentages.

![K-means objective over iterations](../../assets/gpa671/lab3-kmeans-convergence.svg)

The Olivetti experiment used a stratified 40% training / 60% test split (160/240 samples). PCA was fitted only on the training set.

| Model | Test accuracy |
| --- | ---: |
| Gaussian Naive Bayes on raw pixels | 52.9% |
| PCA (10 components) + Gaussian Naive Bayes | 67.1% |
| Linear Discriminant Analysis | 91.2% |

![Face classification accuracy comparison](../../assets/gpa671/lab3-pca-lda-comparison.svg)

Ten components gave the best observed Gaussian Naive Bayes accuracy among the tested dimensionalities; this choice was made using the test set, so it is exploratory rather than an independent estimate of tuned-model generalization. The notebook also reported inference times of 7.940 ms for the ten-component Naive Bayes model (excluding projection) and 4.588 ms for LDA; these are single-run, environment-dependent measurements.

## Public source

`source.py` contains the custom K-means implementation, initializers, restart selection, image quantization, and PCA operations refactored into reusable functions. The notebook's distance-weighted initialization, named k-means++ in the assignment, uses Euclidean distance rather than the squared-distance weighting of canonical k-means++; the public extract preserves the experimental implementation. Gaussian Naive Bayes and LDA were used via scikit-learn, not implemented from scratch.

The plots are redrawn from the recorded results and locally reproduced synthetic clustering histories. Full teaching statements, starter notebooks, face samples and third-party images/datasets are not redistributed.
