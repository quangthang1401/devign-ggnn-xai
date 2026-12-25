"""Train the local GGNN and export graph features for ReVeal."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn

from Vuld_SySe.graph_network.ggnn_dataset import GGNNDataset, PARTS
from Vuld_SySe.graph_network.models import GGNNSumClassifier


@torch.no_grad()
def evaluate(model, dataset, part, device, criterion, export=False):
    model.eval()
    targets, predictions, features = [], [], []
    total_loss = 0.0
    for batch in dataset.iter_batches(part, device):
        logits, embeddings = model(batch)
        total_loss += criterion(logits, batch.targets).item() * len(batch.entries)
        labels = batch.targets.long().cpu().tolist()
        targets.extend(labels)
        predictions.extend((logits >= 0).long().cpu().tolist())
        if export:
            for entry, label, vector in zip(batch.entries, labels, embeddings.cpu().tolist()):
                features.append(dict(entry.metadata, target=label, graph_feature=vector))
    metrics = {
        'loss': total_loss / len(targets),
        'accuracy': 100 * accuracy_score(targets, predictions),
        'precision': 100 * precision_score(targets, predictions, zero_division=0),
        'recall': 100 * recall_score(targets, predictions, zero_division=0),
        'f1': 100 * f1_score(targets, predictions, zero_division=0),
        'samples': len(targets),
    }
    return metrics, features


def train(args):
    if min(args.epochs, args.patience, args.num_steps) <= 0:
        raise ValueError('Epochs, patience and propagation steps must be positive')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = GGNNDataset.from_directory(args.input_dir, args.batch_size, args.num_edge_types)
    for part in PARTS:
        if {entry.label for entry in dataset.entries[part]} != {0, 1}:
            raise ValueError(f'{part} must contain both classes')
    for key in ('id', 'file_name'):
        seen = set()
        for part in PARTS:
            values = {entry.metadata[key] for entry in dataset.entries[part] if key in entry.metadata}
            if seen.intersection(values):
                raise ValueError(f'Overlapping {key} between dataset partitions')
            seen.update(values)

    config = dict(input_dim=dataset.hdim, hidden_size=args.hidden_size,
                  num_edge_types=args.num_edge_types, num_steps=args.num_steps)
    model = GGNNSumClassifier(**config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_score = None
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in dataset.iter_batches('train', device, shuffle=True):
            optimizer.zero_grad()
            logits, _ = model(batch)
            loss = criterion(logits, batch.targets)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite GGNN training loss')
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch.entries)
        valid, _ = evaluate(model, dataset, 'valid', device, criterion)
        train_loss = total_loss / len(dataset.entries['train'])
        history.append({'epoch': epoch, 'train_loss': train_loss, 'valid': valid})
        print(f"Epoch {epoch}: train loss={train_loss:.4f}, valid F1={valid['f1']:.2f}", flush=True)
        score = (valid['f1'], -valid['loss'])
        if best_score is None or score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'model_config': config, 'state_dict': model.cpu().state_dict(),
                'best_epoch': best_epoch, 'seed': args.seed}, args.output_dir / 'ggnn.pt')
    model.to(device)
    results = {'best_epoch': best_epoch, 'history': history}
    for part in PARTS:
        metrics, features = evaluate(model, dataset, part, device, criterion, export=True)
        results[part] = metrics
        with (args.output_dir / f'{part}_GGNNinput_graph.json').open('w', encoding='utf-8') as fp:
            json.dump(features, fp, allow_nan=False)
    with (args.output_dir / 'metrics.json').open('w', encoding='utf-8') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
    print('Test metrics:', results['test'])
    print('Checkpoint and graph embeddings saved to', args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--hidden-size', type=int, default=200)
    parser.add_argument('--num-edge-types', type=int, default=12)
    parser.add_argument('--num-steps', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight-decay', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
