import numpy as np
import plotly.graph_objects as go
from plotly.offline import plot
from sklearn.cluster import DBSCAN

from modules.processing.helper import calculate_median_set, calculate_width

MIN_SAMPLES = 6
RENDER_OUTLIERS = False
RENDER_CLUSTERS = True

SHOW_TREE_EDGES = False


def format_time_minute_second(seconds):
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes:02d}:{seconds:02d}"

if __name__ == "__main__":
    tree_locations = np.loadtxt('tree_locations.csv', delimiter=',')
    camera_locations = np.loadtxt('camera_location.csv', delimiter=',')
    camera_location_timestamps = np.loadtxt('camera_location_timestamps.csv', delimiter=',')

    # Mirror the x-axis to match the video
    tree_locations[:, 0] = -tree_locations[:, 0]
    camera_locations[:, 0] = -camera_locations[:, 0]

    # Fit DBSCAN to the tree locations
    dbscan = DBSCAN(eps=1.5, min_samples=MIN_SAMPLES)
    labels = dbscan.fit_predict(tree_locations)

    # Adjust labels in pairs of 2
    for i in range(0, len(labels) - 1, 2):
        if labels[i] != labels[i + 1]:
            labels[i] = -1
            labels[i + 1] = -1

    # Reapply MIN_SAMPLES threshold
    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label != -1:  # Don't count noise as a cluster
            cluster_mask = (labels == label)
            cluster_size = np.sum(cluster_mask)
            if cluster_size < MIN_SAMPLES:
                labels[cluster_mask] = -1


    amount_clusters = max(labels)
    tree_locations_grouped = []
    for cluster in range(amount_clusters + 1):
        elements_in_cluster = []
        for i in range(0, len(labels) - 1, 2):
            if labels[i] == cluster:
                elements_in_cluster.append([tree_locations[i], tree_locations[i + 1]])
        if elements_in_cluster:
            tree_locations_grouped.append(elements_in_cluster)

    mediated_trees = calculate_median_set(tree_locations_grouped)
    trees_width = calculate_width(mediated_trees)

    # Create Plotly 3D scatter plot
    fig = go.Figure()

    # Add camera locations to the plot
    timestamps = ["" for _ in range(len(camera_locations))]
    step = 100  # Set the step for every 100 dots
    for i in range(0, len(camera_locations), step):
        if i < len(camera_location_timestamps):
            timestamps[i] = str(f'{format_time_minute_second(camera_location_timestamps[i])}')

    fig.add_trace(go.Scatter3d(
        x=camera_locations[:, 0],
        y=camera_locations[:, 1],
        z=camera_locations[:, 2],
        mode='markers+text',
        marker=dict(size=2, color='blue'),
        name='Camera Locations',
        text=timestamps,
        textposition='middle right'

    ))

    if RENDER_CLUSTERS:
        # Add tree locations, colored by cluster
        unique_labels = set(labels)
        for k in unique_labels:
            col = 'black' if k == -1 else None
            if not RENDER_OUTLIERS and k == -1:
                continue

            class_member_mask = (labels == k)
            xyz = tree_locations[class_member_mask]
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                                       mode='markers', marker=dict(size=5, color=col), name=f'Cluster {k}'))

    if SHOW_TREE_EDGES:
        # Add median tree locations
        for i in range(mediated_trees.shape[0]):
            x = mediated_trees[i, :, 0]
            y = mediated_trees[i, :, 1]
            z = mediated_trees[i, :, 2]
            width_label = trees_width[i]
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode='markers',
                                       marker=dict(size=10, color='green'),
                                       name=f'Width {width_label:.2f} m'))

    # add median tree location, but center of the 2 points
    for i in range(mediated_trees.shape[0]):
        x = np.mean(mediated_trees[i, :, 0])
        y = np.mean(mediated_trees[i, :, 1])
        z = np.mean(mediated_trees[i, :, 2])
        width_label = trees_width[i]
        fig.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], mode='markers+text',
                                   marker=dict(size=10, color='red'),
                                   name=f'Center of tree {i} Width {width_label:.2f} m',
                                   text=[f'Width {width_label:.2f} m'],
                                   textposition='top center'  # Position the text to be always visible
                                   ))

    # Set plot layout
    fig.update_layout(scene=dict(
        xaxis_title='Horizontaal (m)',
        yaxis_title='Verticaal (m)',
        zaxis_title='Diepte (m)'),
        title='3D Tree and Camera Locations',
        scene_aspectmode='auto')

    # Show the figure
    plot(fig, filename='Tree_and_Camera_Locations.html', auto_open=True)



