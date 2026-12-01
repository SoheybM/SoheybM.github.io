"""Core implementations extracted from GPA671 Laboratory 3.
ÉTS Montréal — GPA671 — Fall 2026.
Student coursework by Soheyb Mebarbeche.
Public portfolio extract; course statements and datasets are not redistributed.
"""
import numpy as np


def random_init(X: np.ndarray, k: int) -> np.ndarray:
    indices = np.random.choice(len(X), size=k, replace=False)
    return X[indices].copy()


def kmeans_plusplus(X: np.ndarray, k: int) -> np.ndarray:
    """Distance-weighted seeding used in the submitted notebook.

    This variant weights by Euclidean distance, not squared distance as
    in canonical k-means++. It assumes nonzero total distance.
    """
    premier = np.random.choice(len(X))
    centres = [X[premier]]

    for _ in range(1, k):
        centres_array = np.array(centres)
        distances = np.linalg.norm(
            X[:, None, :] - centres_array[None, :, :], axis=2
        )
        distance_min = np.min(distances, axis=1)
        probabilites = distance_min / np.sum(distance_min)
        indice = np.random.choice(len(X), p=probabilites)
        centres.append(X[indice])

    return np.array(centres)


class Kmeans:
    inits = {"random": random_init, "kmeans++": kmeans_plusplus}

    def __init__(self, K: int, init: str = "random"):
        self.K = K
        self.init = init

    @staticmethod
    def J(X: np.ndarray, centers: np.ndarray) -> float:
        distances = np.sum(
            (X[:, None, :] - centers[None, :, :]) ** 2, axis=2
        )
        return np.sum(np.min(distances, axis=1))

    @staticmethod
    def closest_center(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        distances = np.sum(
            (X[:, None, :] - centers[None, :, :]) ** 2, axis=2
        )
        return np.argmin(distances, axis=1)

    def fit(self, X: np.ndarray) -> np.ndarray:
        self.centers = self.inits[self.init](X, self.K)
        historique = [self.J(X, self.centers)]

        for _ in range(300):
            groupes = self.closest_center(X, self.centers)
            nouveaux_centres = self.centers.copy()
            for k in range(self.K):
                points = X[groupes == k]
                if len(points) > 0:
                    nouveaux_centres[k] = np.mean(points, axis=0)

            nouvelle_J = self.J(X, nouveaux_centres)
            historique.append(nouvelle_J)
            self.centers = nouveaux_centres

            if np.isclose(historique[-1], historique[-2]):
                break

        return np.array(historique)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.closest_center(X, self.centers)

    def fit_restart(self, X: np.ndarray, n_restart: int = 1) -> float:
        meilleur_J = np.inf
        meilleurs_centres = None
        for _ in range(n_restart):
            historique = self.fit(X)
            J_final = historique[-1]
            if J_final < meilleur_J:
                meilleur_J = J_final
                meilleurs_centres = self.centers.copy()

        self.centers = meilleurs_centres
        return meilleur_J


def compresser_image(image: np.ndarray, K: int) -> np.ndarray:
    """Quantize an H x W x 3 floating-point RGB image to at most K colors."""
    hauteur, largeur, canaux = image.shape
    pixels = image.reshape(-1, canaux)
    modele = Kmeans(K=K, init="kmeans++")
    modele.fit(pixels)
    groupes = modele.predict(pixels)
    pixels_compresses = modele.centers[groupes]
    return pixels_compresses.reshape(hauteur, largeur, canaux)


def fit_pca(X_train: np.ndarray):
    """Fit PCA using only training data; adapted from the notebook cells."""
    moyenne_train = np.mean(X_train, axis=0)
    X_train_centre = X_train - moyenne_train
    covariance = (X_train_centre.T @ X_train_centre) / (len(X_train_centre) - 1)
    valeurs_propres, vecteurs_propres = np.linalg.eigh(covariance)
    ordre = np.argsort(valeurs_propres)[::-1]
    valeurs_propres = valeurs_propres[ordre]
    vecteurs_propres = vecteurs_propres[:, ordre]
    valeurs_propres_pos = np.maximum(valeurs_propres, 0)
    variance_cumulee = np.cumsum(valeurs_propres_pos) / np.sum(valeurs_propres_pos)
    return moyenne_train, vecteurs_propres, variance_cumulee


def project_pca(X, moyenne_train, vecteurs_propres, n):
    Phi = vecteurs_propres[:, :n]
    return (X - moyenne_train) @ Phi


def reconstruct_pca(Z, moyenne_train, vecteurs_propres):
    Phi = vecteurs_propres[:, :Z.shape[1]]
    return Z @ Phi.T + moyenne_train
