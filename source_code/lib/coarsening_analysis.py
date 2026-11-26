"""Visualise and persist MNIST coarsenings without training a model."""
from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
import scipy.sparse as sp
from IPython.display import display, HTML


from . import graph, coarsening
import numpy as np
import hashlib
import contextlib
import io

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / 'checkpoints' / 'mnist'


def hierarchy_hash(graphs, permutation):
    """Fingerprint graph weights, ordering and pixel membership."""
    h = hashlib.sha256()
    h.update(np.asarray(permutation, dtype='<i8').tobytes())
    for adjacency in graphs:
        a = sp.csr_matrix(adjacency, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        for values, dtype in [(a.shape, '<i8'), (a.indptr, '<i8'),
                              (a.indices, '<i8'), (a.data, '<f8')]:
            h.update(np.asarray(values, dtype=dtype).tobytes())
    return h.hexdigest()


def write_csv(path, records):
    if records:
        with Path(path).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def load_hierarchy(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'metadata.json').read_text())
    graphs = [sp.load_npz(directory / f'adjacency_level_{i}.npz')
              for i in range(metadata['levels'] + 1)]
    permutation = np.load(directory / 'permutation.npy', allow_pickle=False)
    digest = hierarchy_hash(graphs, permutation)
    if 'hierarchy_sha256' in metadata and metadata['hierarchy_sha256'] != digest:
        raise ValueError(f'Hierarchy files changed: {directory}')
    return graphs, permutation, digest


def save_coarsening_views(graphs, perm, coarsening_seed, training_seed, *,
                          side=28, number_edges=8, metric='euclidean',
                          show=False, output_root=DEFAULT_ROOT):
    """Export three figures, statistics and actual graph matrices. No RNG side effects."""
    assert len(graphs) > 1, "Il faut au moins un niveau de coarsening."
    n_pixels = side ** 2
    permutation = np.asarray(perm, dtype=np.int64)
    assert np.array_equal(np.sort(permutation), np.arange(graphs[0].shape[0]))

    # Same directory convention as common['dir_name']; fit only clears its model subdirectory.
    visualisation_dir = (
        Path(output_root)
        / f'training_{training_seed}' / f'coarsening_{coarsening_seed}' / 'coarsening_views'
    )
    visualisation_dir.mkdir(parents=True, exist_ok=True)
    digest = hierarchy_hash(graphs, permutation)
    if (visualisation_dir / 'metadata.json').exists():
        _, _, previous = load_hierarchy(visualisation_dir)
        if previous != digest:
            raise ValueError(f'Refusing to replace a different hierarchy: {visualisation_dir}')

    level_info = []
    summary_rows = []
    node_rows = []
    for level, adjacency in enumerate(graphs):
        A_level = sp.csr_matrix(adjacency, copy=True)
        A_level.setdiag(0)
        A_level.eliminate_zeros()
        asymmetry = A_level - A_level.T
        tolerance = 1e-6 * max(1.0, abs(A_level).max())
        assert asymmetry.nnz == 0 or np.max(np.abs(asymmetry.data)) <= tolerance, "Adjacence non symétrique."
        block_size = 2 ** level
        assert len(permutation) == A_level.shape[0] * block_size
        groups = [
            block[block < n_pixels]
            for block in permutation.reshape(-1, block_size)
        ]
        assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(n_pixels))
        sizes = np.array([len(g) for g in groups])
        real = sizes > 0
        degree = np.diff(A_level.indptr)
        weighted_degree = np.asarray(A_level.sum(axis=1)).ravel()
        assert np.all(degree[~real] == 0), "Un sommet fictif possède une arête."

        positions = np.full((len(groups), 2), np.nan)
        labels = np.full(n_pixels, -1, dtype=int)
        for node, pixels in enumerate(groups):
            if len(pixels):
                rows, cols = np.divmod(pixels, side)
                positions[node] = (cols.mean(), -rows.mean())
                labels[pixels] = node
            node_rows.append(dict(
                level=level, node=node, is_fictitious=not bool(real[node]),
                group_size=int(sizes[node]), degree=int(degree[node]),
                weighted_degree=float(weighted_degree[node]),
            ))
        assert np.all(labels >= 0)
        summary_rows.append(dict(
            level=level, coarsening_seed=coarsening_seed, training_seed=training_seed,
            nodes_total=len(groups), nodes_real=int(real.sum()),
            nodes_fictitious=int((~real).sum()), edges=sp.triu(A_level, k=1).nnz,
            real_degree_mean=float(degree[real].mean()),
            real_degree_max=int(degree[real].max()),
            real_weighted_degree_mean=float(weighted_degree[real].mean()),
            group_size_min=int(sizes[real].min()),
            group_size_mean=float(sizes[real].mean()), group_size_max=int(sizes.max()),
        ))
        # Local RNG: plotting must not consume the RNG used by the experiment.
        colors = np.random.default_rng(2026 + level).uniform(.15, .9, (len(groups), 3))
        level_info.append(dict(A=A_level, groups=groups, sizes=sizes, real=real,
                               positions=positions, labels=labels.reshape(side, side),
                               degree=degree, weighted_degree=weighted_degree, colors=colors))

    for filename, records in [('summary.csv', summary_rows), ('nodes.csv', node_rows)]:
        with (visualisation_dir / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    # Save the actual hierarchy and membership for later cross-seed comparisons.
    np.save(visualisation_dir / 'permutation.npy', permutation)
    for level, info in enumerate(level_info):
        sp.save_npz(visualisation_dir / f'adjacency_level_{level}.npz', info['A'])
    with (visualisation_dir / 'metadata.json').open('w') as f:
        json.dump(dict(coarsening_seed=coarsening_seed, training_seed=training_seed,
                       side=side, number_edges=number_edges, metric=metric, hierarchy_sha256=digest,
                       levels=len(graphs)-1, self_connections=False), f, indent=2)

    headers = list(summary_rows[0])
    html = '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>'
    for row in summary_rows:
        html += '<tr>' + ''.join(f'<td>{v:.3f}</td>' if isinstance(v, float) else f'<td>{v}</td>' for v in row.values()) + '</tr>'
    if show:
        display(HTML(html + '</tbody></table>'))


    # Pixel groups: no plot for level 0.
    levels_to_plot = range(1, len(graphs))
    fig, axes = plt.subplots(1, len(graphs)-1, figsize=(4.6*(len(graphs)-1), 4.8), squeeze=False)
    for level, ax in zip(levels_to_plot, axes[0]):
        info = level_info[level]
        labels = info['labels']
        cmap = ListedColormap(info['colors'])
        norm = BoundaryNorm(np.arange(len(info['groups'])+1)-.5, cmap.N)
        ax.imshow(labels, cmap=cmap, norm=norm, interpolation='nearest', origin='upper')
        # Boundaries remain legible even when colors look similar.
        boundaries = []
        for r, c in np.argwhere(labels[:, :-1] != labels[:, 1:]):
            boundaries.append([(c+.5, r-.5), (c+.5, r+.5)])
        for r, c in np.argwhere(labels[:-1, :] != labels[1:, :]):
            boundaries.append([(c-.5, r+.5), (c+.5, r+.5)])
        ax.add_collection(LineCollection(boundaries, colors='black', linewidths=.35, alpha=.65))
        ax.set_title(f'Niveau {level} — {info["real"].sum()} groupes réels')
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Groupes sur la grille MNIST | coarsening {coarsening_seed}, training {training_seed}')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(visualisation_dir / 'pixel_groups.png', dpi=220, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)

    # Reduced graphs: barycenters of original pixels, fixed spatial scale.
    fig, axes = plt.subplots(1, len(graphs)-1, figsize=(4.6*(len(graphs)-1), 4.8), squeeze=False)
    max_group_size = max(info['sizes'].max() for info in level_info[1:])
    size_scale = 160 / max_group_size  # Same node area per pixel at every level.
    for level, ax in zip(range(1, len(graphs)), axes[0]):
        info = level_info[level]
        edges = sp.triu(info['A'], k=1).tocoo()
        segments = np.stack([info['positions'][edges.row], info['positions'][edges.col]], axis=1)
        ax.add_collection(LineCollection(segments, colors='gray', linewidths=.6, alpha=.45))
        real = info['real']
        xy = info['positions'][real]
        ax.scatter(xy[:, 0], xy[:, 1], s=size_scale*info['sizes'][real],
                   c=info['colors'][real], edgecolors='black', linewidths=.25, zorder=3)
        ax.set_title(f'Niveau {level} — {edges.nnz} arêtes\n{(~real).sum()} fictifs masqués')
        ax.set_xlim(-1, side); ax.set_ylim(-side, 1); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Graphes réduits | coarsening {coarsening_seed}, training {training_seed}\n'
                 'Aire des sommets proportionnelle au nombre de pixels ; couleurs identiques à la grille')
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(visualisation_dir / 'reduced_graphs.png', dpi=220, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)

    # Distributions over real supernodes only (padding counted separately in the table).
    fig, axes = plt.subplots(len(graphs)-1, 3, figsize=(13, 3*(len(graphs)-1)), squeeze=False)
    max_degree = max(info['degree'][info['real']].max() for info in level_info[1:])
    max_weighted_degree = max(info['weighted_degree'][info['real']].max() for info in level_info[1:])
    weighted_bins = np.linspace(0, max(max_weighted_degree, 1), 21)
    for level, row_axes in zip(range(1, len(graphs)), axes):
        info = level_info[level]; real = info['real']
        row_axes[0].hist(info['degree'][real], bins=np.arange(max_degree+2)-.5, color='steelblue')
        row_axes[1].hist(info['weighted_degree'][real], bins=weighted_bins, color='darkorange')
        row_axes[2].hist(info['sizes'][real], bins=np.arange(1, max_group_size+2)-.5, color='seagreen')
        for ax, label in zip(row_axes, ['Nombre de voisins', 'Somme des poids incidents', 'Pixels réels par groupe']):
            ax.set_xlabel(label); ax.set_ylabel(f'Niveau {level}\nNombre de sommets réels')
            ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'Distributions | coarsening {coarsening_seed}, training {training_seed}', y=1.01)
    fig.tight_layout()
    fig.savefig(visualisation_dir / 'distributions.png', dpi=220, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)

    return summary_rows


def prepare_seed_sweep(seeds, training_seed, *, side=28, number_edges=8,
                       metric='euclidean', levels=4, output_root=DEFAULT_ROOT):
    """Generate/reload fixed hierarchies; preserve existing ones and global RNG state."""
    seeds = [int(s) for s in seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Provide a nonempty list of distinct coarsening seeds.')
    root = Path(output_root).resolve()
    manifest, summaries = [], []
    expected = dict(side=side, number_edges=number_edges, metric=metric,
                    levels=levels, self_connections=False)
    # The grid adjacency is identical for all seeds.
    dist, idx = graph.distance_sklearn_metrics(graph.grid(side), k=number_edges, metric=metric)
    base = graph.adjacency(dist, idx)
    for seed in seeds:
        directory = root / f'training_{training_seed}' / f'coarsening_{seed}' / 'coarsening_views'
        if (directory / 'metadata.json').exists():
            metadata = json.loads((directory / 'metadata.json').read_text())
            for key, value in {**expected, 'training_seed': training_seed, 'coarsening_seed': seed}.items():
                if metadata.get(key) != value:
                    raise ValueError(f'Existing hierarchy has different {key}: {directory}')
            graphs, perm, digest = load_hierarchy(directory)
        else:
            state = np.random.get_state()
            try:
                np.random.seed(seed)
                # Even at noise=0 this consumes random numbers: keep the original notebook sequence.
                adjacency = graph.replace_random_edges(base.copy(), 0)
                with contextlib.redirect_stdout(io.StringIO()):
                    graphs, perm = coarsening.coarsen(adjacency, levels=levels, self_connections=False)
            finally:
                np.random.set_state(state)
            digest = hierarchy_hash(graphs, perm)
        summary = save_coarsening_views(graphs, perm, seed, training_seed, side=side,
                                       number_edges=number_edges, metric=metric, output_root=root)
        summaries.extend(summary)
        manifest.append(dict(coarsening_seed=seed, training_seed=training_seed,
                             hierarchy_sha256=digest, views_dir=str(directory.relative_to(root))))
        print(f'Coarsening {seed}: {graphs[0].shape[0]} -> {graphs[-1].shape[0]} nodes; figures saved.')
    destination = root / f'training_{training_seed}' / 'coarsening_comparison'
    destination.mkdir(parents=True, exist_ok=True)
    # Name the seed set, so a later subset does not replace this manifest.
    tag = '-'.join(map(str, seeds))
    manifest_path = destination / f'manifest_{tag}.json'
    manifest_path.write_text(json.dumps(dict(training_seed=training_seed, seeds=seeds,
        graph_settings=expected, hierarchies=manifest), indent=2)+'\n')
    write_csv(destination / f'summary_{tag}.csv', summaries)
    return manifest_path
