import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphAttentionLayer(nn.Module):
    """Single GAT layer."""
    def __init__(self, in_features, out_features, dropout=0.3, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h):
        batch_size = h.size(0)
        Wh = torch.matmul(h, self.W)
        
        # Prepare for attention
        Wh1 = torch.matmul(h, self.W)
        Wh2 = torch.matmul(h, self.W)
        e = self._attention(Wh1, Wh2)
        
        # Mask self-attention for link prediction
        mask = torch.eye(2, device=h.device).unsqueeze(0)
        e = e.masked_fill(mask == 1, -1e9)
        
        attention = F.softmax(e, dim=-1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        h_prime = torch.matmul(attention, Wh)
        return h_prime, attention

    def _attention(self, Wh1, Wh2):
        # Wh1: (batch, 2, out_features)
        # Wh2: (batch, 2, out_features)
        Wh = torch.cat([Wh1, Wh2], dim=-1)  # (batch, 2, 2*out_features)
        e = self.leakyrelu(torch.matmul(Wh, self.a).squeeze(-1))  # (batch, 2)
        return e.unsqueeze(1)  # (batch, 1, 2) for broadcasting

class EGATLinkPredictor(nn.Module):
    """Explainable GAT for link prediction with direct node IDs."""
    def __init__(self, num_nodes=64719, embedding_dim=128, hidden_dim=256, 
                 n_heads=4, dropout=0.3, use_node_features=False, node_feature_dim=0):
        super(EGATLinkPredictor, self).__init__()
        self.num_nodes = num_nodes
        self.use_node_features = use_node_features
        
        # Node embedding layer
        self.node_embedding = nn.Embedding(num_nodes, embedding_dim)
        
        # Node feature encoder (optional)
        if use_node_features and node_feature_dim > 0:
            self.feature_encoder = nn.Sequential(
                nn.Linear(node_feature_dim, embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.embedding_dim = embedding_dim * 2
        else:
            self.embedding_dim = embedding_dim
        
        # GAT layers
        self.gat_layers = nn.ModuleList([
            GraphAttentionLayer(self.embedding_dim, hidden_dim // n_heads, dropout)
            for _ in range(n_heads)
        ])
        
        # Multi-head aggregation
        self.head_aggregation = nn.Linear(n_heads * (hidden_dim // n_heads), hidden_dim)
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Explanation projection
        self.explanation_proj = nn.Linear(n_heads, 1)
        
    def forward(self, node_pairs, node_features=None):
        """
        node_pairs: (batch_size, 2) - indices of node pairs
        node_features: optional (batch_size, 2, feature_dim)
        Returns: predictions, attention_weights
        """
        batch_size = node_pairs.size(0)
        
        # Get node embeddings
        node_embeds = self.node_embedding(node_pairs)  # (batch, 2, embedding_dim)
        
        # Add node features if available
        if self.use_node_features and node_features is not None:
            feat_embeds = self.feature_encoder(node_features)
            node_embeds = torch.cat([node_embeds, feat_embeds], dim=-1)
        
        # Apply multi-head GAT
        gat_outputs = []
        attentions = []
        
        for gat_layer in self.gat_layers:
            out, attn = gat_layer(node_embeds)
            gat_outputs.append(out)
            attentions.append(attn.unsqueeze(1))  # (batch, 1, 2, 2)
        
        # Concatenate heads
        h_gat = torch.cat(gat_outputs, dim=-1)  # (batch, 2, n_heads * hidden_per_head)
        h_gat = self.head_aggregation(h_gat)  # (batch, 2, hidden_dim)
        
        # Aggregate attention for explanation
        attention_weights = torch.cat(attentions, dim=1)  # (batch, n_heads, 2, 2)
        aggregated_attention = torch.mean(attention_weights, dim=1)  # (batch, 2, 2)
        
        # Concatenate node representations for prediction
        h_concat = h_gat.view(batch_size, -1)  # (batch, 2 * hidden_dim)
        
        # Predict link probability
        pred = self.predictor(h_concat)  # (batch, 1)
        
        return pred, aggregated_attention
    
    def get_attention_weights(self, node_pairs, node_features=None):
        """Extract attention weights for explanation."""
        with torch.no_grad():
            _, attention = self.forward(node_pairs, node_features)
            return attention.cpu().numpy()