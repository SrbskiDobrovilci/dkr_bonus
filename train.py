import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.metrics import roc_auc_score
import sys
import os

from model import EGATLinkPredictor
from feature_extractor import NetworkFeatureExtractor

class Science4CastDataset(Dataset):
    """Dataset for Science4Cast preprocessed data."""
    
    def __init__(self, pkl_path, extract_features=True, current_year=2018):
        """
        Load preprocessed data and optionally extract network features.
        """
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        # Unpack data
        self.train_graph = data[0]  # train_dynamic_graph_sparse
        self.node_pairs = data[1]   # train_edges_for_checking
        self.labels = data[2]       # train_edges_solution
        self.year_start = data[3]
        self.delta = data[4]
        self.cutoff = data[5]
        self.min_edges = data[6]
        
        print(f"Loaded dataset: {len(self.node_pairs)} node pairs")
        print(f"Positive examples: {self.labels.sum()} ({self.labels.sum()/len(self.labels)*100:.2f}%)")
        
        self.extract_features = extract_features
        
        if extract_features:
            print("Extracting network features...")
            self.feature_extractor = NetworkFeatureExtractor(self.train_graph, current_year)
            self.features = self.feature_extractor.extract_features_batch(self.node_pairs)
            print(f"Features shape: {self.features.shape}")
    
    def __len__(self):
        return len(self.node_pairs)
    
    def __getitem__(self, idx):
        if self.extract_features:
            # Return node indices and precomputed features
            node_pair = self.node_pairs[idx]
            features = self.features[idx].reshape(2, -1)  # Reshape to (2, 15)
            label = self.labels[idx]
            
            return {
                'node_pair': torch.tensor(node_pair, dtype=torch.long),
                'features': torch.tensor(features, dtype=torch.float32),
                'label': torch.tensor(label, dtype=torch.float32)
            }
        else:
            # Return only node indices (model will use embeddings only)
            return {
                'node_pair': torch.tensor(self.node_pairs[idx], dtype=torch.long),
                'label': torch.tensor(self.labels[idx], dtype=torch.float32)
            }

def collate_fn(batch):
    """Custom collate function for batching."""
    node_pairs = torch.stack([item['node_pair'] for item in batch])
    labels = torch.stack([item['label'] for item in batch]).unsqueeze(1)
    
    if 'features' in batch[0]:
        features = torch.stack([item['features'] for item in batch])
        return node_pairs, features, labels
    else:
        return node_pairs, labels

def train_epoch(model, dataloader, optimizer, criterion, device, use_features=True):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        if use_features:
            node_pairs, features, labels = batch
            node_pairs, features, labels = node_pairs.to(device), features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            preds, _ = model(node_pairs, features)
            loss = criterion(preds, labels)
        else:
            node_pairs, labels = batch
            node_pairs, labels = node_pairs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            preds, _ = model(node_pairs)
            loss = criterion(preds, labels)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate_auc(model, dataloader, device, use_features=True):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            if use_features:
                node_pairs, features, labels = batch
                node_pairs, features, labels = node_pairs.to(device), features.to(device), labels.to(device)
                preds, _ = model(node_pairs, features)
            else:
                node_pairs, labels = batch
                node_pairs, labels = node_pairs.to(device), labels.to(device)
                preds, _ = model(node_pairs)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    auc = roc_auc_score(all_labels, all_preds)
    return auc

def train_model(model, train_loader, val_loader, epochs=50, lr=3e-4, 
                use_features=True, device='cuda'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    
    best_auc = 0
    history = {'train_loss': [], 'val_auc': []}
    
    for epoch in range(epochs):
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, use_features)
        
        # Validation
        val_auc = evaluate_auc(model, val_loader, device, use_features)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_auc)
        
        print(f"Epoch {epoch+1:03d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val AUC: {val_auc:.4f}")
        
        # Save best model
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'train_loss': train_loss,
            }, 'best_egat_model.pth')
            print(f"  -> Saved best model (AUC: {val_auc:.4f})")
    
    print(f"\nTraining finished. Best Val AUC: {best_auc:.4f}")
    return model, history

def main(pkl_file_path, use_features=True):
    """
    Main training pipeline.
    
    Args:
        pkl_file_path: Path to preprocessed .pkl file
        use_features: Whether to use network features (True) or embeddings only (False)
    """
    print(f"Loading data from: {pkl_file_path}")
    
    # Load dataset
    dataset = Science4CastDataset(pkl_file_path, extract_features=use_features)
    
    # Split into train/val
    n_samples = len(dataset)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * 0.9)
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    # Create dataloaders
    batch_size = 400
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, collate_fn=collate_fn)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Initialize model
    if use_features:
        model = EGATLinkPredictor(
            num_nodes=64719,
            embedding_dim=64,
            hidden_dim=128,
            n_heads=4,
            dropout=0.3,
            use_node_features=True,
            node_feature_dim=15  # 15 network features
        )
    else:
        model = EGATLinkPredictor(
            num_nodes=64719,
            embedding_dim=128,
            hidden_dim=256,
            n_heads=4,
            dropout=0.3,
            use_node_features=False
        )
    
    print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    trained_model, history = train_model(
        model, train_loader, val_loader,
        epochs=50,
        lr=3e-4,
        use_features=use_features,
        device=device
    )
    
    # Plot training history
    if True:  # Set to True to plot
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(history['train_loss'])
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        
        ax2.plot(history['val_auc'])
        ax2.set_title('Validation AUC')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('AUC')
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
    
    return trained_model, history

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python train.py <path_to_preprocessed_pkl_file>")
        sys.exit(1)
    
    pkl_path = sys.argv[1]
    if not os.path.exists(pkl_path):
        print(f"File not found: {pkl_path}")
        sys.exit(1)
    
    # Train with features (recommended for best performance)
    model, history = main(pkl_path, use_features=False)
    
    print("\nTraining completed successfully!")
    print(f"Final validation AUC: {history['val_auc'][-1]:.4f}")