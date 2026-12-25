import torch
from torch import nn

from Vuld_SySe.graph_network.gnn import GatedGraphNeuralNetwork


class GGNNSumClassifier(nn.Module):
    """GGNN with sum readout, following the GGNNSum model linked in README."""

    def __init__(self, input_dim, hidden_size, num_edge_types, num_steps):
        super().__init__()
        if hidden_size < input_dim:
            raise ValueError('Hidden size must be at least the input feature dimension')
        self.ggnn = GatedGraphNeuralNetwork(
            hidden_size, num_edge_types, [num_steps], {},
            state_to_message_dropout=0.0, rnn_dropout=0.0,
        )
        self.classifier = nn.Linear(hidden_size, 1)
        self.hidden_size = hidden_size

    def forward(self, batch):
        node_states = self.ggnn(batch.features, batch.adjacency_lists)
        embeddings = node_states.new_zeros((len(batch.entries), self.hidden_size))
        embeddings.index_add_(0, batch.graph_indices, node_states)
        logits = self.classifier(embeddings).squeeze(-1)
        return logits, embeddings
