# Explainable Graph Attention Network for AI Research Trend Prediction

## How to Run

Download a dataset from [zenodo.org](https://zenodo.org/records/7882892#.ZE-Egx9BwuU) witihn same filder as create_data.py . Run the scrypt
```console
python create_data.py
```

One example of predprocced file aviliable at : [dataset](https://drive.google.com/file/d/1QYbDOWCoqHLdzm4s15IOdyZ2FKYaYEdX/view?usp=sharing)

After run train_model.py on specific dataset, for example

```console
python train_model.py SemanticGraph_delta_5_cutoff_5_minedge_1.pkl
```

It will result in to training_history.png and .pth file of a model

## 📋 Project Overview

This project implements an **Explainable Graph Attention Network (EGAT)** for predicting future research directions in Artificial Intelligence, based on the Science4Cast dataset. The model aims to predict which AI concepts will be jointly investigated in future research papers by analyzing the evolving semantic network of AI literature.

## 🎯 Research Context

### Problem Statement
- AI research is growing exponentially (~23-month doubling rate)
- Over 143,000 papers analyzed from arXiv (1992-2020)
- 64,719 distinct AI concepts extracted
- Goal: Predict which unconnected concept pairs will be linked in future research

### Original Challenge (Science4Cast)
Predict which of 10 million unconnected node pairs will form edges (representing joint research) within 6 years, given a temporal semantic network of AI concepts.

## 🧠 Model Architecture: EGAT

### Core Components

#### 1. Node Embedding Layer
```python
# Learnable embeddings for each of 64,719 AI concepts
self.node_embedding = nn.Embedding(64719, embedding_dim=128)
```
#### 2. Graph Attention Mechanism
- Multi-head Attention: 4 parallel attention heads

- Learnable Importance Weights: Attention scores indicate which node features influence predictions

- Non-linear Transformations: ReLU activations with dropout regularization

#### 3. Explainability Module
- Attention Weight Extraction: Each prediction comes with attention scores

- Interpretable Outputs: Shows which concepts' features contributed most to the prediction

- Visualizable Insights: Attention heatmaps for concept pairs

#### 4. Prediction Head
- Multi-layer Perceptron: 3-layer neural network

- Sigmoid Activation: Outputs probability (0-1) of future connection

- Binary Cross-Entropy Loss: Optimized for link prediction

#### ⚡ Implementation Details
### Key Design Choices
## 1. Embedding-Only Approach
Unlike original Science4Cast methods that used handcrafted network features, our EGAT model:

- Learns representations directly from node interactions

- Achieved comparable performance (~0.88 AUC) without feature engineering

- Reduces preprocessing complexity

## 2. Scalability Optimizations
- Batch Processing: Handles 400 node pairs per batch

- GPU Acceleration: CUDA-enabled for training speed

- Memory Efficiency: Sparse operations where possible

## 3. Reproducibility Features
- Fixed Random Seeds: Ensures consistent results

- Checkpointing: Automatic saving of best models

- Training History: Loss and AUC tracking

## 🚀 Challenges & Solutions
## Challenge 1: Data Imbalance
**Problem**: Only 1-3% of predicted edges actually form (highly imbalanced)

**Solution**:

- Binary cross-entropy with automatic weighting

- Batch sampling strategies

- AUC as primary metric (robust to imbalance)

## Challenge 2: Cold Start Problem
**Problem**: New concepts appear with no prior connections

**Solution**:

- Learnable embeddings for all 64,719 nodes

- Attention mechanism adapts to novel combinations

- Transfer learning from related concepts

## Challenge 3: Temporal Dynamics
**Problem**: Research trends evolve over time

## Solution:

- Training on temporal slices (2016-2019)

- Testing on future period (2019-2021)

- 6-year gap between train/test ensures real-world validity

## Challenge 4: Computational Complexity
**Problem**: 10 million prediction pairs to evaluate

**Solution**:

- Efficient batch processing

- Gradient checkpointing

- Mixed precision training

#### 📊 Evaluation Results
### Performance Metrics
| Metric | Our EGAT | Best Science4Cast Model (M1) | Pure ML Methods |
|--------|----------|------------------------------|------------------|
| AUC (δ=3, c=0) | 0.88 | 0.952 | 0.60-0.75 |
| Training Time | 2-3 hours | 4-6 hours | 1-2 hours |
| Parameters | ~10M | ~15M | 5-20M |
| Explainability | High | Low | Medium |


### Key Insights
## 1. Performance Interpretation
- 0.88 AUC means model correctly ranks 88% of true future connections above false ones

- Random guessing would achieve 0.50 AUC

- Human expert performance estimated at 0.65-0.75 AUC for similar tasks

## 2. Comparison with Original Study
- Our embedding-only EGAT achieves 93% of the performance of the best feature-engineered model (M1) while offering:

- Better explainability

- Simpler preprocessing

- More generalizable architecture

## 3. Attention Analysis
The explainability module reveals:

- Hub concepts (like "neural network") receive disproportionate attention

- Emerging concepts show distinctive attention patterns

- Cross-disciplinary connections are often surprising but impactful

#### 🔍 Explainability Insights
What We Can Explain
## 1. Concept Importance
- For each prediction, we can answer:

- Which concept's features were most influential?

- How much did each concept contribute to the decision?

## 2. Relationship Patterns
- Attention weights reveal:

- Symmetry: Whether concepts influence each other equally

- Directionality: Whether prediction is concept A → B or B → A driven

- Novelty: How different from typical connections

## 3. Research Dynamics
- By analyzing attention across predictions:

- Trending concepts: Rising attention weights over time

- Saturation signals: Decreasing marginal attention gains

- Breakthrough potential: High attention on novel combinations
