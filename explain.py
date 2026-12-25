"""CPU smoke test and node-feature Integrated Gradients for the original Devign GGNN."""

import argparse
import gzip
import json
from pathlib import Path

import ijson
import torch

from Vuld_SySe.graph_network.ggnn_dataset import GGNNDataset
from Vuld_SySe.graph_network.models import GGNNSumClassifier


ROOT = Path(__file__).resolve().parent


def read_graph(path, index):
    if index < 0:
        raise ValueError('Graph index must be nonnegative')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as stream:
        for number, graph in enumerate(ijson.items(stream, 'item', use_float=True)):
            if number == index:
                return graph
    raise IndexError(f'Graph {index} is absent from {path}')


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = GGNNSumClassifier(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint['model_config']


def make_batch(graph, config):
    dataset = GGNNDataset(1, config['input_dim'], config['num_edge_types'])
    dataset.add_data_entry(graph, 'test')
    return dataset.prepare_data(dataset.entries['test'], 'cpu')


def explain(model, batch, steps):
    # Integrate the class-1 logit over a zero-to-input path, holding edges fixed.
    features = batch.features
    total = torch.zeros_like(features)
    try:
        for i in range(steps):
            batch.features = (features * ((i + .5) / steps)).detach().requires_grad_(True)
            logits, _ = model(batch)
            total += torch.autograd.grad(logits.sum(), batch.features)[0]
        with torch.no_grad():
            batch.features = torch.zeros_like(features)
            baseline = model(batch)[0].item()
    finally:
        batch.features = features
    with torch.no_grad():
        logits, embedding = model(batch)
    attribution = (features * total / steps).sum(dim=1)
    if not torch.isfinite(attribution).all():
        raise ValueError('Non-finite attribution')
    return {'logit': logits.item(), 'probability': logits.sigmoid().item(),
            'embedding_dim': embedding.shape[1], 'baseline_logit': baseline,
            'completeness_error': logits.item() - baseline - attribution.sum().item(),
            'node_scores': attribution.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', type=Path, default=ROOT / 'artifacts/examples.json')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'artifacts/ggnn.pt')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Use at least one integration step')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    graph = read_graph(args.graphs, args.index)
    model, config = load_model(args.checkpoint)
    result = explain(model, make_batch(graph, config), args.steps)
    result.update(id=graph.get('id'), target=graph['targets'][0][0], steps=args.steps)
    if 'node_metadata' in graph:
        if len(graph['node_metadata']) != len(result['node_scores']):
            raise ValueError('Node metadata length does not match the graph')
        result['node_metadata'] = graph['node_metadata']
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print('id:', result['id'], 'logit:', result['logit'], 'probability:', result['probability'])
    print('IG completeness error:', result['completeness_error'])
    for i in sorted(range(len(result['node_scores'])), key=lambda i: -abs(result['node_scores'][i]))[:10]:
        metadata = graph.get('node_metadata')
        print(i, result['node_scores'][i], metadata[i] if metadata else '')


if __name__ == '__main__':
    main()
