"""
Clustering routines for TopoSUB

S. Filhol, Oct 2021

TODO:
- explore other clustering methods available in scikit-learn: https://scikit-learn.org/stable/modules/clustering.html
- look into DBSCAN and its relative
"""

import rasterio
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
from sklearn import cluster
import pandas as pd
from matplotlib.colors import LightSource
from matplotlib import pyplot as plt
import numpy as np
import time
from typing import Union, Optional
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from TopoPyScale import topo_utils as tu
import logging

logger = logging.getLogger(__name__)


def ds_to_indexed_dataframe(ds, dim_order=None):
    '''
    Function to convert dataset to dataframe

    See definition of function in topo_utils.py
    Args:
        ds (dataset): xarray dataset N * 2D Dataarray
        dim_order (list): order of the dimensions in the rows, e.g. ['y', 'x']. Default: the order of ds.dims

    Returns:

    '''
    return tu.ds_to_indexed_dataframe(ds, dim_order=dim_order)


def scale_df(df_param,
             scaler=StandardScaler(),
             features={'x': 1, 'y': 1, 'elevation': 4, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1}):
    """
    Function to scale features of a pandas dataframe

    Args:
        df_param (dataframe): features to scale
        scaler (scaler object): Default is StandardScaler()
        features (dict): dictionnary of features to use as predictors with their respect importance. {'x':1, 'y':1}

    Returns:
        dataframe: scaled data
    """
    feature_list = features.keys()
    logger.info('---> Scaling data prior to clustering')
    df_scaled = pd.DataFrame(scaler.fit_transform(df_param[feature_list].values),
                             columns=df_param[feature_list].columns,
                             index=df_param[feature_list].index)
    for fe in feature_list:
        df_scaled[fe] *= features.get(fe)

    return df_scaled, scaler


def inverse_scale_df(df_scaled,
                     scaler,
                     features={'x': 1, 'y': 1, 'elevation': 4, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1}):
    """
    Function to inverse feature scaling of a pandas dataframe
    
    Args:
        df_scaled (dataframe): scaled data to transform back to original (inverse transfrom)
        scaler (scaler object): original scikit learn scaler
        features (dict): dictionnary of features to use as predictors with their respect importance. {'x':1, 'y':1}

    Returns:
        dataframe: data in original format
    """
    feature_list = features.keys()
    for fe in feature_list:
        df_scaled[fe] /= features.get(fe)

    df_inv = pd.DataFrame(scaler.inverse_transform(df_scaled.values),
                          columns=df_scaled.columns,
                          index=df_scaled.index)
    return df_inv


def fuzzy_memberships(ds_param, df_centroids, features, exponent=1.4, neighbours=8, block=500_000):
    """
    Fuzzy membership of the DEM cells to the clusters (Fiddes and Gruber, 2012, Sect. 2.2): each clustered cell takes
    its `neighbours` nearest cluster centroids, in the scaled feature space of the clustering, with weights
    proportional to d^(-2/(M-1)), d the distance and M the fuzzy exponent, summing to 1. With clustering groups,
    only the clusters of the cell's group are its neighbours. The scaling is that of the clustering: standardized
    over the cells of the group, times the feature weights.

    Args:
        ds_param (dataset): DEM parameters with the cluster map point_ind (and cluster_group if groups were used)
        df_centroids (dataframe): the clusters, with point_ind and the features
        features (dict): clustering features and their weights (sampling.toposub.clustering_features)
        exponent (float): fuzzy exponent M > 1. Larger: smoother (1.4 in Fiddes and Gruber, 2012)
        neighbours (int): clusters kept per cell
        block (int): cells processed at a time

    Returns:
        (array, array): point_ind of the neighbours of each cell (y, x, neighbours), -1 where none, and their
        weights (0 where none)
    """
    from sklearn.neighbors import NearestNeighbors
    if exponent <= 1:
        raise ValueError(f'fuzzy exponent {exponent}: it must be above 1')
    names = list(features)
    label_map = ds_param['point_ind'].transpose('y', 'x')
    ny, nx = label_map.shape
    yy, xx = np.meshgrid(ds_param.y.values, ds_param.x.values, indexing='ij')
    columns = []
    for f in names:
        if f in ('x', 'y'):
            columns.append((xx if f == 'x' else yy).ravel().astype('float64'))
        else:
            columns.append(np.asarray(ds_param[f].transpose('y', 'x').values, dtype='float64').ravel())
    X = np.column_stack(columns)
    label = np.asarray(label_map.values).ravel()
    label = np.where(np.isfinite(label.astype('float64')), label, -1).astype('int64')
    group = (np.asarray(ds_param['cluster_group'].transpose('y', 'x').values).ravel() if 'cluster_group' in ds_param
             else np.zeros(label.size))
    weights = np.array([features[f] for f in names], dtype='float64')
    centroids = df_centroids.set_index(df_centroids.point_ind.astype(int))
    k = int(neighbours)
    ind = np.full((label.size, k), -1, dtype='int32')
    wt = np.zeros((label.size, k), dtype='float32')
    clustered = label >= 0
    for g in np.unique(group[clustered]):
        cells = np.flatnonzero(clustered & (group == g))
        pids = np.unique(label[cells])
        pids = pids[np.isin(pids, centroids.index)]
        scaler = StandardScaler().fit(X[cells])
        nn = NearestNeighbors(n_neighbors=min(k, pids.size)).fit(scaler.transform(centroids.loc[pids, names].values)
                                                                  * weights)
        for a in range(0, cells.size, block):
            c = cells[a:a + block]
            d, j = nn.kneighbors(scaler.transform(X[c]) * weights)
            # d^(-2/(M-1)) in logarithms, so that a cell on a centroid (d = 0) or a small M do not overflow
            logu = -2. / (exponent - 1.) * np.log(np.maximum(d, 1e-12))
            u = np.exp(logu - logu.max(axis=1, keepdims=True))
            ind[c, :j.shape[1]] = pids[j]
            wt[c, :j.shape[1]] = u / u.sum(axis=1, keepdims=True)
    return ind.reshape(ny, nx, k), wt.reshape(ny, nx, k)


def kmeans_clustering(df_param,
                      n_clusters=100,
                      features={'x': 1, 'y': 1, 'elevation': 4, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1},
                      seed=None,
                      **kwargs):
    """
    Function to perform K-mean clustering

    Args:
        df_param (dataframe): features
        features (dict): dictionnary of features to use as predictors with their respect importance. {'x':1, 'y':1}
        n_clusters (int): number of clusters
        seed (int): None or int for random seed generator
        kwargs:

    Returns:
        dataframe: df_centers
        kmean object: kmeans
        dataframe: df_param

    """
    feature_list = features.keys()
    X = df_param[feature_list].to_numpy()
    col_names = df_param[feature_list].columns
    logger.info('---> Clustering with K-means in {} clusters'.format(n_clusters))
    start_time = time.time()
    kmeans = cluster.KMeans(n_clusters=n_clusters, random_state=seed, **kwargs).fit(X)
    logger.info('---> Kmean finished in {}s'.format(np.round(time.time() - start_time), 0))
    df_centers = pd.DataFrame(kmeans.cluster_centers_, columns=col_names)
    cluster_labels = kmeans.labels_
    return df_centers, kmeans, cluster_labels


def minibatch_kmeans_clustering(df_param,
                                n_clusters=100,
                                features={'x': 1, 'y': 1, 'elevation': 4, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1},
                                n_cores=4,
                                seed=None,
                                **kwargs):
    """
    Function to perform mini-batch K-mean clustering
    
    Args:
        df_param (dataframe): features
        n_clusters (int):  number of clusters
        features (dict): dictionnary of features to use as predictors with their respect importance. {'x':1, 'y':1}
        n_cores (int): number of processor core
        kwargs:

    Returns: 
        dataframe: centroids
        kmean object: kmean model
        dataframe: labels of input data
    """
    feature_list = features.keys()
    X = df_param[feature_list].to_numpy()
    col_names = df_param.columns
    logger.info('---> Clustering with Mini-Batch K-means in {} clusters'.format(n_clusters))
    start_time = time.time()
    miniBkmeans = cluster.MiniBatchKMeans(n_clusters=n_clusters, batch_size=256 * n_cores, random_state=seed,
                                          **kwargs).fit(X)
    logger.info('---> Mini-Batch Kmean finished in {}s'.format(np.round(time.time() - start_time), 0))
    df_centers = pd.DataFrame(miniBkmeans.cluster_centers_, columns=col_names)
    df_param['cluster_labels'] = miniBkmeans.labels_
    return df_centers, miniBkmeans, df_param['cluster_labels']


def _evaluate_n_clusters(args):
    """
    Worker function to evaluate a single n_clusters value.
    Used by search_number_of_clusters for parallel execution.
    """
    n_clusters, df_param, method, features, scaler_type, scaler, seed = args
    feature_list = list(features.keys())

    # Scale data
    if scaler_type is not None:
        df_scaled, scaler_l = scale_df(df_param[feature_list], scaler=scaler_type, features=features)
    else:
        df_scaled = df_param[feature_list]
        scaler_l = None

    # Run clustering
    if method.lower() in ['minibatchkmean', 'minibatchkmeans']:
        df_centroids, kmeans_obj, cluster_labels = minibatch_kmeans_clustering(df_scaled,
                                                                               n_clusters,
                                                                               features=features,
                                                                               seed=seed)
    elif method.lower() in ['kmean', 'kmeans']:
        df_centroids, kmeans_obj, cluster_labels = kmeans_clustering(df_scaled,
                                                                     n_clusters,
                                                                     features=features,
                                                                     seed=seed)

    labels = kmeans_obj.labels_

    # Compute RMSE
    if scaler_type is not None and scaler_l is not None:
        cluster_elev = inverse_scale_df(df_centroids[feature_list], scaler_l, features=features).elevation.loc[
            cluster_labels].values
        rmse = (((df_param.elevation - cluster_elev) ** 2).mean()) ** 0.5
    elif scaler is not None:
        cluster_elev = inverse_scale_df(df_centroids[feature_list], scaler, features=features).elevation.loc[
            cluster_labels].values
        rmse = (((df_param.elevation - cluster_elev) ** 2).mean()) ** 0.5
    else:
        rmse = 0

    # Compute cluster size stats
    df_tmp = df_param.copy()
    df_tmp['cluster_labels'] = cluster_labels
    pix_count = df_tmp.groupby('cluster_labels').count()['x']

    return {
        'n_clusters': n_clusters,
        'wcss_score': kmeans_obj.inertia_,
        'db_score': davies_bouldin_score(df_param, labels),
        'ch_score': calinski_harabasz_score(df_param, labels),
        'rmse_elevation': rmse,
        'n_pixels_min': pix_count.min(),
        'n_pixels_max': pix_count.max(),
        'n_pixels_mean': pix_count.mean(),
        'n_pixels_median': pix_count.median(),
    }


def search_number_of_clusters(df_param,
                              method='minibatchkmean',
                              cluster_range=np.arange(100, 1000, 200),
                              features={'x': 1, 'y': 1, 'elevation': 4, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1},
                              scaler_type=StandardScaler(),
                              scaler=None,
                              seed=2,
                              plot=True,
                              n_workers=None):
    '''
    Function to help identify an optimum number of clusters using the elbow method
    Args:
        df_param (dataframe): pandas dataframe containing input variable to the clustering method
        method (str): method for clustering. Currently available: ['minibatchkmean', 'kmeans']
        range_n_clusters (array int): array of number of clusters to derive scores for
        features (dict): dictionnary of features to use as predictors with their respect importance. {'x':1, 'y':1}
        scaler_type (scikit_learn obj): type of scaler to use: e.g. StandardScaler() or RobustScaler()
        scaler (scikit_learn obj): fitted scaler to dataset. Implies that df_param is already scaled
        seed (int): random seed for kmeans clustering
        plot (bool): plot results or not
        n_workers (int): number of parallel workers. None = sequential, 0 or negative = all CPUs

    Returns:
        dataframe: wcss score, Davies Boulding score, Calinsky Harabasz score

    '''
    import os

    # Build argument list for parallel execution
    args_list = [
        (n_clusters, df_param, method, features, scaler_type, scaler, seed)
        for n_clusters in cluster_range
    ]

    # Parallel or sequential execution
    if n_workers is None or len(cluster_range) < 3:
        # Sequential execution
        results = [_evaluate_n_clusters(args) for args in args_list]
    else:
        # Parallel execution
        if n_workers <= 0:
            n_workers = os.cpu_count()
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(_evaluate_n_clusters, args_list))

    # Sort results by n_clusters (parallel execution may return out of order)
    results = sorted(results, key=lambda x: x['n_clusters'])

    df = pd.DataFrame(results)

    if plot:
        fig, ax = plt.subplots(4, 1, sharex=True)
        # ------ Elbow method ------
        ax[0].plot(df.n_clusters, df.wcss_score, label="Within-Cluster-Sum-of-Squares (WCSS)")
        ax[0].set_ylabel("Score")
        ax[0].legend()
        ax[1].plot(df.n_clusters, df.db_score, label='Davies-Bouldin')
        ax[1].set_ylabel("Score")
        ax[1].legend()
        ax[2].plot(df.n_clusters, df.ch_score, label='Calinski-Harabasz')
        ax[2].set_ylabel("Score")
        ax[2].legend()
        ax[3].plot(df.n_clusters, df.rmse_elevation, label='Elevation RMSE')
        ax[3].set_xlabel("Number of clusters")
        ax[3].set_ylabel("RMSE [m]")
        ax[3].legend()
        plt.show()

    return df


def _numeric_labels(da):
    """
    Cluster labels as numbers: ds_param stores them as point names ('00', '01'... and '-9999' outside the mask),
    which become NaN outside the mask.
    """
    if da.dtype.kind in 'USO':
        da = da.astype(float)
        da = da.where(da >= 0)
    return da


def plot_center_clusters(dem_file, ds_param, df_centers, var='elevation', cmap=plt.cm.viridis, figsize=(14, 10)):
    """
    Function to plot the location of the cluster centroids over the DEM

    Args:
        dem_file (str): path to dem raster file
        ds_param (dataset): topo_param parameters ['elev', 'slope', 'aspect_cos', 'aspect_sin', 'svf']
        df_centers(dataframe): containing cluster centroid parameters ['x', 'y', 'elev', 'slope', 'aspect_cos', 'aspect_sin', 'svf']
        var (str): variable to plot as background
        cmap (pyplot cmap): pyplot colormap to represent the variable.

    """
    ls = LightSource(azdeg=315, altdeg=45)

    dx = np.diff(ds_param.x.values)[0]
    dy = np.diff(ds_param.y.values)[0]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
    shade = ls.hillshade(ds_param.elevation.values, vert_exag=0.5, dx=dx, dy=dy, fraction=1.0)
    rgb = (_numeric_labels(ds_param[var]) * shade).plot(cmap=cmap)
    ax.scatter(df_centers.x, df_centers.y, c='r', edgecolors='k')
    # cb = plt.colorbar(rgb)
    # cb.set_label(var)
    ax.set_title('Cluster Centroids')
    ax.set_ylabel('y-coordinate')
    ax.set_xlabel('x-coordinate')
    plt.show()


def write_landform(dem_file, df_param, project_directory='./', out_dir: Optional[Union[str, Path]] = None,
                   out_name: Optional[str] = None) -> Union[str, Path]:
    """
    Function to write a landform file which maps cluster ids to dem pixels
    
    Args:
        dem_file (str): path to dem raster file
        ds_param (dataset): topo_param parameters ['elev', 'slope', 'aspect_cos', 'aspect_sin', 'svf']
    """
    # derive output path
    if out_name is None:
        out_name = 'landform.tif'
    if out_dir is None:
        out_dir = Path(project_directory) / 'outputs'
        out_name = 'landform.tif'
    else:
        if isinstance(out_dir, str):
            out_dir = Path(out_dir)

    out_path = out_dir / out_name

    # read dem
    with rasterio.open(dem_file) as dem:
        shape = dem.shape
        profile = dem.profile
    myarray = np.reshape(_numeric_labels(df_param.cluster_labels).values, shape)

    # replace nan with number
    nodata = -1
    myarray = np.nan_to_num(myarray, nan=-1)

    # Register GDAL format drivers and configuration options with a
    # context manager.
    with rasterio.Env():
        # Write an array as a raster band to a new 8-bit file. For
        profile.update(
            dtype=rasterio.int16,
            count=1,
            nodata=nodata,
            compress='lzw')

        with rasterio.open(out_path, 'w', **profile) as dst:
            dst.write(myarray.astype(rasterio.int16), 1)

    # At the end of the ``with rasterio.Env()`` block, context
    # manager exits and all drivers are de-registered.

    return out_path
