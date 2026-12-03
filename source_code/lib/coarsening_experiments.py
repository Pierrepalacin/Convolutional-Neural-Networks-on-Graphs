"""Train original MNIST configurations on the exact saved coarsening hierarchies."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

from . import coarsening_analysis as analysis
from . import graph, coarsening


CONFIGURATIONS = (
    'softmax', 'fgconv_softmax', 'sgconv_softmax', 'cgconv_softmax',
    'fgconv_fgconv_fc_softmax', 'sgconv_sgconv_fc_softmax', 'cgconv_cgconv_fc_softmax',
)


def _save_result(path, identity, metrics):
    """Convert NumPy scalars to JSON numbers and publish a complete file atomically."""
    def numpy_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')

    payload = json.dumps(dict(identity=identity, metrics=metrics),
                         indent=2, default=numpy_scalar)
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(payload + '\n')
    temporary.replace(path)
    return json.loads(payload)['metrics']


def experiment_params(name, laplacians, training_seed, train_size, classes=10,
                      num_epochs=20, batch_size=100):
    """Original notebook settings, independent of the mutable common dictionary."""
    if name not in CONFIGURATIONS:
        raise ValueError(f'Unknown configuration: {name}')
    params = dict(seed=training_seed, num_epochs=num_epochs, batch_size=batch_size,
                  decay_steps=train_size / batch_size, eval_frequency=30 * num_epochs,
                  brelu='b1relu', pool='mpool1', learning_rate=.02,
                  decay_rate=.95, momentum=.9)
    if name == 'softmax':
        params.update(F=[], K=[], p=[], M=[classes], regularization=5e-4, dropout=1)
    else:
        deep = name.endswith('_fc_softmax')
        params.update(F=[32, 64] if deep else [10], K=[25, 25] if deep else [20],
                      p=[4, 4] if deep else [1], M=[512, classes] if deep else [classes],
                      regularization=5e-4 if deep else 0, dropout=.5 if deep else 1)
        params['filter'] = {'f': 'fourier', 's': 'spline', 'c': 'chebyshev5'}[name[0]]
        if params['filter'] == 'fourier':
            params['K'] = [laplacians[0].shape[0]]
            if deep:
                params['K'].append(laplacians[2].shape[0])
    return params


def load_raw_mnist(path):
    """Always start from unpermuted images; fixed original train/validation split."""
    with np.load(path, allow_pickle=False) as data:
        images = data['x_train'].reshape(-1, 784).astype(np.float32) / 255
        labels = data['y_train'].astype(np.int64)
        test = data['x_test'].reshape(-1, 784).astype(np.float32) / 255
        test_labels = data['y_test'].astype(np.int64)
    if len(images) != 60000 or len(test) != 10000:
        raise ValueError('Expected the standard 60,000/10,000 MNIST archive.')
    return images[5000:], labels[5000:], images[:5000], labels[:5000], test, test_labels


def run_seed_experiments(manifest_path, mnist_path, *, configurations=CONFIGURATIONS,
                         run_tag='seed_sweep_v1', num_epochs=20, chebyshev_k=None):
    """Explicit long-running entry point. Never overwrite unfinished or incompatible runs.

    Reuses completed matching runs. Interrupted runs need a new run_tag; this does
    not resume optimizers from a checkpoint. Evaluates the final checkpoint,
    matching the authors' original protocol rather than selecting the best one.
    """
    if not run_tag or Path(run_tag).name != run_tag:
        raise ValueError('run_tag must be a single nonempty directory name.')
    configurations = tuple(configurations)
    if not configurations or len(set(configurations)) != len(configurations):
        raise ValueError('Choose distinct configuration names.')
    if any(name not in CONFIGURATIONS for name in configurations):
        raise ValueError('Unknown configuration.')
    if chebyshev_k is not None:
        if isinstance(chebyshev_k, bool) or not isinstance(chebyshev_k, (int, np.integer)) or chebyshev_k < 1:
            raise ValueError('chebyshev_k must be a positive integer.')
        chebyshev_k = int(chebyshev_k)
        if any(not name.startswith('cgconv') for name in configurations):
            raise ValueError('chebyshev_k only applies to Chebyshev configurations.')
    from . import models
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parents[2]
    if root != analysis.DEFAULT_ROOT.resolve():
        raise ValueError('Manifest must be inside this repository checkpoints/mnist directory.')
    arrays = load_raw_mnist(mnist_path)
    dataset_hash = hashlib.sha256(Path(mnist_path).read_bytes()).hexdigest()
    model_hash = hashlib.sha256(Path(models.__file__).read_bytes()).hexdigest()
    results, by_level = [], []
    summary_dir = manifest_path.parent / run_tag
    if chebyshev_k is not None:
        summary_dir = root / 'k_var' / f'K_{chebyshev_k}' / run_tag
    summary_dir.mkdir(parents=True, exist_ok=True)
    histories = []

    for entry in manifest['hierarchies']:
        seed = entry['coarsening_seed']
        training_seed = entry['training_seed']
        view_dir = root / entry['views_dir']
        graphs, perm, digest = analysis.load_hierarchy(view_dir)
        if digest != entry['hierarchy_sha256']:
            raise ValueError(f'Hierarchy differs from manifest for seed {seed}.')
        laplacians = [graph.laplacian(a, normalized=True) for a in graphs]
        # Fresh arrays for each hierarchy: never permute already permuted features.
        train = coarsening.perm_data(arrays[0], perm).astype(np.float32)
        val = coarsening.perm_data(arrays[2], perm).astype(np.float32)
        test = coarsening.perm_data(arrays[4], perm).astype(np.float32)
        graph_rows = list(csv.DictReader((view_dir / 'summary.csv').open()))
        for name in configurations:
            params = experiment_params(name, laplacians, training_seed,
                                       len(train), num_epochs=num_epochs)
            params['dir_name'] = f'mnist/training_{training_seed}/coarsening_{seed}/{run_tag}/{name}'
            if chebyshev_k is not None:
                params['K'] = [chebyshev_k] * len(params['F'])
                params['dir_name'] = (
                    f'mnist/k_var/K_{chebyshev_k}/{run_tag}/'
                    f'training_{training_seed}/coarsening_{seed}/{name}'
                )
            run_dir = root.parent / params['dir_name']
            result_file = run_dir / 'result.json'
            identity = dict(params=params, hierarchy_sha256=digest,
                            dataset_sha256=dataset_hash, models_sha256=model_hash)
            if result_file.exists():
                saved = json.loads(result_file.read_text())
                if saved['identity'] != identity:
                    raise ValueError(f'Configuration/code/data changed; choose another run_tag: {run_dir}')
                row = saved['metrics']
                print(f'Reusing completed run: coarsening {seed}, {name}')
            else:
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise FileExistsError(f'Unfinished/existing run preserved; choose another run_tag: {run_dir}')
                print(f'Training coarsening {seed}, training seed {training_seed}, {name}')
                model = models.cgcnn(laplacians, **params)
                model.fit(train, arrays[1], val, arrays[3])
                with model._get_session() as session:
                    _, train_acc, train_f1, train_loss = model.evaluate(train, arrays[1], session)
                    _, test_acc, test_f1, test_loss = model.evaluate(test, arrays[5], session)
                last = model.history[-1]
                elapsed_batch = 0.
                previous = 0
                for record in model.history:
                    elapsed_batch += (record['step'] - previous) * record['batch_time_s']
                    previous = record['step']
                row = dict(coarsening_seed=seed, training_seed=training_seed,
                           configuration=name, hierarchy_sha256=digest, run_tag=run_tag,
                           final_step=last['step'], val_accuracy=last['val_accuracy'],
                           best_val_accuracy=max(r['val_accuracy'] for r in model.history),
                           val_loss=last['val_loss'], train_accuracy=train_acc,
                           test_accuracy=test_acc, test_f1=test_f1, test_loss=test_loss,
                           fit_wall_s=last['elapsed_wall_s'], fit_cpu_s=last['elapsed_cpu_s'],
                           batch_time_s=elapsed_batch / last['step'],
                           history_csv=str((run_dir / 'history.csv').relative_to(root)),
                           views_dir=entry['views_dir'])
                row = _save_result(result_file, identity, row)
                del model
            if chebyshev_k is not None:
                row = {**row, 'K': chebyshev_k}
                with (run_dir / 'history.csv').open(newline='') as history_file:
                    histories.extend(dict(record, K=chebyshev_k, coarsening_seed=seed,
                                          training_seed=training_seed, configuration=name)
                                     for record in csv.DictReader(history_file))
            results.append(row)
            for graph_row in graph_rows:
                by_level.append({**row, **{k: v for k, v in graph_row.items()
                                          if k not in ('coarsening_seed', 'training_seed')}})
            # Persist after each configuration, so a later interruption loses no completed result.
            tag = manifest_path.stem.removeprefix('manifest_')
            if chebyshev_k is not None:
                tag = f'K_{chebyshev_k}_{tag}'
                analysis.write_csv(summary_dir / f'history_{tag}.csv', histories)
            analysis.write_csv(summary_dir / f'results_{tag}.csv', results)
            analysis.write_csv(summary_dir / f'results_by_level_{tag}.csv', by_level)
    return results


def run_k_experiments(manifest_path, mnist_path, *,
                      k_values=(1, 2, 3, 5, 10, 15, 20, 25),
                      run_tag='k_sweep_v1', num_epochs=20):
    """Sweep equal K in both Chebyshev layers, reusing the seed-sweep runner.

    Checkpoints and per-seed histories live under mnist/k_var/K_<K>/<run_tag>.
    Each K also gets a combined history CSV (all original columns plus identifiers)
    and final-result CSVs, updated after each completed seed. Existing incomplete
    runs are preserved, as in run_seed_experiments.
    """
    k_values = tuple(k_values)
    if not k_values or any(isinstance(k, bool) or not isinstance(k, (int, np.integer))
                           or k < 1 for k in k_values):
        raise ValueError('Provide positive integer K values.')
    if len(set(k_values)) != len(k_values):
        raise ValueError('Provide distinct K values.')
    results = []
    for k in k_values:
        print(f'Chebyshev sweep: K = {k} in both layers')
        results.extend(run_seed_experiments(
            manifest_path, mnist_path, configurations=('cgconv_cgconv_fc_softmax',),
            run_tag=run_tag, num_epochs=num_epochs, chebyshev_k=k,
        ))
    return results
