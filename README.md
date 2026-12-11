# 🧠 Neural Network Memory Augmentation
### A Differentiable External Memory Framework for Intelligent Retrieval, Conversational Recall, and Memory-Augmented Deep Learning

<p align="center">

  **Extending Neural Networks with Trainable External Memory**

  ![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
  ![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
  ![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
  ![Gemini](https://img.shields.io/badge/Google%20Gemini-Embeddings-4285F4?style=for-the-badge&logo=google&logoColor=white)

</p>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Project Objectives](#-project-objectives)
4. [Core Concept](#-core-concept)
5. [Key Features](#-key-features)
6. [System Architecture](#-system-architecture)
7. [Technology Stack](#-technology-stack)
8. [Project Structure](#-project-structure)
9. [Core Machine Learning Components](#-core-machine-learning-components)
10. [Differentiable Memory Mechanism](#-differentiable-memory-mechanism)
11. [Memory Read Mechanism](#-memory-read-mechanism)
12. [Memory Write Mechanism](#-memory-write-mechanism)
13. [Conversational Recall Workflow](#-conversational-recall-workflow)
14. [Gemini Embedding Integration](#-gemini-embedding-integration)
15. [Backend Architecture](#-backend-architecture)
16. [Frontend Architecture](#-frontend-architecture)
17. [Database Design](#-database-design)
18. [API Documentation](#-api-documentation)
19. [Installation and Setup](#-installation-and-setup)
20. [Environment Configuration](#-environment-configuration)
21. [Running the Application](#-running-the-application)
22. [Testing](#-testing)
23. [Performance Optimization](#-performance-optimization)
24. [Security Considerations](#-security-considerations)
25. [Limitations](#-limitations)
26. [Future Enhancements](#-future-enhancements)
27. [Learning Outcomes](#-learning-outcomes)
28. [Use Cases](#-use-cases)
29. [References](#-references)
30. [Author](#-author)

---

# 🚀 Project Overview

Neural Network Memory Augmentation is a machine learning and deep learning project designed to extend conventional neural networks with an external differentiable memory mechanism.

Traditional neural networks learn patterns from training data through their internal parameters. However, they do not inherently provide a persistent, dynamically addressable memory that can independently store and retrieve individual pieces of information during inference.

This project explores an alternative architecture in which a neural network interacts with an external memory bank.

The memory bank stores vector representations of information and provides differentiable read and write operations. An attention-based retrieval mechanism allows the network to access relevant memory locations based on incoming queries.

The system combines:

- Neural network representations.
- External differentiable memory.
- Attention-based memory addressing.
- Cosine similarity retrieval.
- Differentiable memory read/write operations.
- Semantic text embeddings.
- Neural memory augmentation.
- Persistent memory storage.
- Training and evaluation monitoring.

Google Gemini embedding services are integrated to transform textual information into semantic vector representations.

A React-based dashboard provides an interactive environment for inspecting memory slots, submitting queries, observing retrieval results, and monitoring model training.

The backend is implemented using Python, PyTorch, and FastAPI, while SQLite provides persistent application storage.

**Primary goal:** Demonstrate how neural networks can be augmented with an external, dynamically accessible memory system while maintaining differentiability in the trainable memory operations.

---

# 🎯 Problem Statement

Conventional neural networks have several limitations when dealing with information that must be stored and retrieved dynamically.

### 1. Limited Persistent Memory

Most conventional feedforward networks do not maintain an explicit external memory that can be updated independently of their learned parameters.

### 2. Information Retrieval

A standard neural network does not automatically provide an efficient mechanism for locating a particular previously stored observation based on semantic similarity.

### 3. Knowledge Retention

When a model needs to access information encountered earlier, relying exclusively on its parameters may be insufficient.

### 4. Dynamic Memory Updates

Traditional model architectures do not necessarily support explicit, content-addressable memory updates during execution.

### 5. Interpretability

Understanding which stored information influenced a prediction can be difficult without an explicit retrieval mechanism.

### Proposed Solution

This project introduces an external memory architecture that enables a neural network to:

1. Encode incoming information into vector representations.
2. Store representations in an external memory matrix.
3. Generate query vectors for retrieval.
4. Calculate similarity between queries and stored memory.
5. Compute attention weights over memory slots.
6. Retrieve relevant information through weighted aggregation.
7. Update memory using differentiable write operations.
8. Monitor memory utilization and retrieval behavior.

---

# 🎯 Project Objectives

The primary objectives are:

- Design an external memory bank using PyTorch tensors.
- Implement differentiable memory reading.
- Implement differentiable memory writing.
- Develop attention-based memory addressing.
- Integrate an embedding generation service.
- Build a memory-augmented neural network.
- Develop a training pipeline.
- Implement semantic memory retrieval.
- Expose functionality through REST APIs.
- Persist application data using SQLite.
- Build an interactive React dashboard.
- Visualize memory utilization and training metrics.
- Evaluate retrieval quality and model performance.

---

# 🧩 Core Concept

The architecture consists of two primary systems:

### 1. Neural Network

The neural network processes incoming information and generates representations used for memory interaction.

### 2. External Memory

The external memory stores information independently of the network's ordinary parameter matrices.

The network interacts with this memory through read and write operations.

### High-Level Architecture

```text
                 USER INPUT
                     |
                     v
            TEXT PREPROCESSING
                     |
                     v
             GEMINI EMBEDDING
                     |
                     v
              QUERY ENCODING
                     |
                     v
           MEMORY ADDRESSING
                     |
                     v
          SIMILARITY COMPUTATION
                     |
                     v
             ATTENTION WEIGHTS
                     |
                     v
              MEMORY READER
                     |
                     v
             RETRIEVED VECTOR
                     |
                     v
           MEMORY-AUGMENTED NN
                     |
                     v
              MODEL OUTPUT
                     |
                     v
             API RESPONSE
                     |
                     v
              REACT DASHBOARD
```

The memory writing process operates alongside the retrieval process:

```text
          NEW INFORMATION
                 |
                 v
          EMBEDDING SERVICE
                 |
                 v
          MEMORY WRITE HEAD
                 |
                 v
          ERASE AND ADD GATES
                 |
                 v
          EXTERNAL MEMORY BANK
                 |
                 v
          PERSISTENT SNAPSHOT
```

---

# ✨ Key Features

## 1. External Differentiable Memory

A dedicated memory matrix stores vector representations of information.

Each memory slot represents an addressable location.

## 2. Attention-Based Memory Reading

The system calculates similarity between a query and memory slots, then uses softmax attention to generate a weighted memory representation.

## 3. Differentiable Memory Writing

Memory updates use erase and add operations inspired by Neural Turing Machines.

## 4. Semantic Retrieval

Text embeddings allow the system to retrieve semantically related information instead of relying only on exact keyword matching.

## 5. Gemini API Integration

Google Gemini embedding services provide text-to-vector conversion.

## 6. Neural Memory-Augmented Model

A neural network combines input representations with retrieved memory information to generate predictions.

## 7. Interactive Memory Visualization

The dashboard provides visual representations of:

- Memory slot utilization.
- Memory embeddings.
- Retrieval similarity scores.
- Attention distributions.
- Memory write operations.

## 8. Training Monitoring

Training information includes:

- Epoch number.
- Training loss.
- Validation loss.
- Accuracy, where applicable.
- Training status.
- Execution duration.

## 9. Persistent Storage

SQLite stores sessions, memory records, training runs, snapshots, and query logs.

## 10. REST API Integration

FastAPI provides endpoints for training, memory operations, prediction, and monitoring.

---

# 🏗️ System Architecture

The application follows a modular architecture.

```text
                    CLIENT APPLICATION
                           |
                           v
                  REACT + VITE FRONTEND
                           |
                           v
                     AXIOS CLIENT
                           |
                           v
                    FASTAPI BACKEND
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
         TRAINING       MEMORY        PREDICTION
          ROUTES         ROUTES          ROUTES
             |             |             |
             +-------------+-------------+
                           |
                           v
                    SERVICE LAYER
                           |
              +------------+------------+
              |            |            |
              v            v            v
          GEMINI       MODEL CACHE    METRICS
          SERVICE       SERVICE       SERVICE
              |            |
              v            v
          GOOGLE       PYTORCH
          GEMINI       ML ENGINE
                           |
             +-------------+-------------+
             |                           |
             v                           v
       MEMORY BANK                 BASE NETWORK
             |                           |
             +-------------+-------------+
                           |
                           v
                    SQLITE DATABASE
                           |
                           v
                    LOCAL CHECKPOINTS
```

### Architectural Layers

| Layer | Responsibility |
|---|---|
| Presentation | React dashboard and visualizations |
| API | FastAPI REST endpoints |
| Service | Embeddings, training, model management |
| ML | Memory bank, attention, neural network |
| Persistence | SQLite and model checkpoints |
| Integration | Gemini embedding API |

---

# 🛠️ Technology Stack

## Backend

| Technology | Purpose |
|---|---|
| Python 3.11+ | Primary programming language |
| PyTorch | Neural networks and differentiable memory |
| FastAPI | REST API framework |
| Uvicorn | ASGI server |
| Pydantic | Request and response validation |
| SQLAlchemy | Database ORM |
| SQLite | Persistent application storage |
| Google GenAI SDK | Gemini embedding integration |
| NumPy | Numerical operations |
| Pandas | Metrics and data processing |
| Matplotlib | Training visualization |
| Pytest | Automated testing |

## Frontend

| Technology | Purpose |
|---|---|
| React | User interface |
| Vite | Frontend development server |
| JavaScript | Application logic |
| Tailwind CSS | Styling |
| Axios | API communication |
| Recharts | Data visualization |
| React Router | Page navigation |
| Lucide React | Icons |

## Machine Learning

| Component | Purpose |
|---|---|
| PyTorch Tensors | Memory representation |
| MLP | Base neural network |
| Attention | Memory addressing |
| Cosine Similarity | Semantic matching |
| Softmax | Attention normalization |
| Erase Gate | Memory removal |
| Add Gate | Memory updates |
| Backpropagation | Gradient optimization |

---

# 📁 Project Structure

```text
neural-memory-augmentation/
│
├── README.md
├── .gitignore
├── .env.example
│
├── backend/
│   ├── requirements.txt
│   ├── run.py
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── database.py
│   │   │
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── routes_training.py
│   │   │   ├── routes_memory.py
│   │   │   ├── routes_prediction.py
│   │   │   ├── routes_metrics.py
│   │   │   ├── routes_sessions.py
│   │   │   └── routes_embeddings.py
│   │   │
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── session.py
│   │   │   ├── memory_slot.py
│   │   │   ├── memory_snapshot.py
│   │   │   ├── training_run.py
│   │   │   ├── training_metric.py
│   │   │   └── query_log.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── session_schema.py
│   │   │   ├── memory_schema.py
│   │   │   ├── training_schema.py
│   │   │   ├── prediction_schema.py
│   │   │   └── metrics_schema.py
│   │   │
│   │   ├── ml/
│   │   │   ├── __init__.py
│   │   │   ├── memory_bank.py
│   │   │   ├── attention_reader.py
│   │   │   ├── attention_writer.py
│   │   │   ├── base_network.py
│   │   │   ├── memory_augmented_model.py
│   │   │   ├── trainer.py
│   │   │   ├── dataset.py
│   │   │   └── checkpoint.py
│   │   │
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── gemini_service.py
│   │   │   ├── model_registry.py
│   │   │   ├── training_service.py
│   │   │   └── metrics_service.py
│   │   │
│   │   └── utils/
│   │       ├── __init__.py
│   │       ├── logger.py
│   │       ├── helpers.py
│   │       └── validators.py
│   │
│   ├── storage/
│   │   ├── checkpoints/
│   │   ├── uploads/
│   │   └── logs/
│   │
│   ├── scripts/
│   │   ├── init_db.py
│   │   ├── seed_memory.py
│   │   └── train_cli.py
│   │
│   └── tests/
│       ├── test_memory_bank.py
│       ├── test_api.py
│       └── test_training.py
│
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── index.html
│   │
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── index.css
│       │
│       ├── api/
│       │   ├── axiosClient.js
│       │   ├── trainingApi.js
│       │   ├── memoryApi.js
│       │   ├── predictionApi.js
│       │   └── metricsApi.js
│       │
│       ├── components/
│       │   ├── layout/
│       │   ├── dashboard/
│       │   ├── memory/
│       │   ├── playground/
│       │   ├── training/
│       │   ├── sessions/
│       │   └── common/
│       │
│       ├── pages/
│       │   ├── Dashboard.jsx
│       │   ├── MemoryBank.jsx
│       │   ├── Playground.jsx
│       │   ├── Training.jsx
│       │   ├── Sessions.jsx
│       │   ├── Logs.jsx
│       │   └── About.jsx
│       │
│       ├── hooks/
│       ├── context/
│       ├── styles/
│       └── utils/
│
├── database/
│   ├── schema.sql
│   ├── seed.sql
│   └── migrations/
│       └── README.md
│
└── docs/
    ├── architecture.png
    ├── api_reference.md
    ├── ml_explanation.md
    ├── setup_guide.md
    └── screenshots/
```

---

# 🧠 Core Machine Learning Components

## 1. Memory Bank

The memory bank is the central component of the system.

It maintains a matrix containing multiple memory slots.

Let:

\[
M \in \mathbb{R}^{N \times D}
\]

Where:

- \(N\) = Number of memory slots.
- \(D\) = Embedding dimension.
- \(M\) = External memory matrix.

For example:

```python
num_slots = 128
memory_dim = 64

memory = torch.zeros(
    num_slots,
    memory_dim
)
```

Each row represents an individual memory slot.

## 2. Attention Reader

The attention reader calculates relevance scores between a query vector and all available memory slots.

It returns:

- Similarity scores.
- Attention weights.
- Retrieved memory representation.

## 3. Attention Writer

The attention writer updates memory through differentiable erase and add operations.

## 4. Base Network

A small Multi-Layer Perceptron processes input representations.

## 5. Memory-Augmented Model

The combined model connects the base neural network with external memory.

## 6. Trainer

The trainer manages:

- Forward propagation.
- Loss calculation.
- Backpropagation.
- Optimizer updates.
- Training metrics.
- Checkpoint creation.

---

# 📐 Differentiable Memory Mechanism

The project uses a memory architecture inspired by Neural Turing Machines (NTMs).

A key concept is that memory operations can be represented using differentiable mathematical operations.

This allows gradients to propagate through memory access operations.

## Memory Read

Let:

\[
M = [m_1,m_2,\ldots,m_N]
\]

Let \(q\) represent the query vector.

Calculate cosine similarity:

\[
s_i =
\frac{q \cdot m_i}
{\|q\|\|m_i\|+\epsilon}
\]

Normalize similarity values:

\[
w_i =
\frac{\exp(s_i/\tau)}
{\sum_{j=1}^{N}\exp(s_j/\tau)}
\]

Where:

- \(s_i\) = Similarity score.
- \(w_i\) = Attention weight.
- \(\tau\) = Temperature parameter.
- \(\epsilon\) = Numerical stability constant.

The retrieved memory vector is:

\[
r = \sum_{i=1}^{N}w_i m_i
\]

The retrieved vector represents a weighted combination of relevant memory slots.

## Memory Write

The writing mechanism uses erase and add vectors.

Let:

- \(w\) = Memory addressing weights.
- \(e\) = Erase vector.
- \(a\) = Add vector.
- \(M\) = Previous memory.

The updated memory is:

\[
M_t =
M_{t-1}\odot(1-we^T)+wa^T
\]

Here:

- Erase operation removes selected information.
- Add operation introduces new information.
- Addressing weights control which slots are updated.

This operation is differentiable with respect to the write weights, erase vector, and add vector.

**Important implementation distinction:** The differentiable PyTorch memory state is the trainable computational memory. SQLite persistence is a separate application-storage mechanism. Saving an embedding to SQLite does not itself make that database operation differentiable.

---

# 🔍 Memory Read Mechanism

The retrieval pipeline follows these steps:

1. Receive a query vector.
2. Compare the query with stored memory vectors.
3. Calculate cosine similarity.
4. Apply softmax normalization.
5. Generate attention weights.
6. Retrieve the weighted memory representation.
7. Return the most relevant memory locations.

Example:

```text
Query:
"What technology is used for backend development?"

Retrieved Memory:

Slot 12:
FastAPI is used to develop REST APIs.
Similarity: 0.94

Slot 27:
Python provides backend application logic.
Similarity: 0.89

Slot 41:
React handles frontend development.
Similarity: 0.72
```

These scores are illustrative examples, not measured benchmark results.

---

# ✍️ Memory Write Mechanism

The writing mechanism receives a new vector representation and determines how the memory bank should be updated.

### Write Pipeline

```text
NEW INPUT
    |
    v
QUERY / CONTENT ENCODING
    |
    v
WRITE ADDRESSING
    |
    v
ERASE GATE
    |
    v
ADD GATE
    |
    v
UPDATED MEMORY
    |
    v
MEMORY SNAPSHOT
```

The memory writer should support:

- New memory insertion.
- Existing memory modification.
- Selective memory erasure.
- Memory slot inspection.
- Memory utilization monitoring.

---

# 💬 Conversational Recall Workflow

The primary demonstration task is conversational recall.

It demonstrates how previously stored information can be retrieved using semantic similarity.

### Example

**Step 1: Store Information**

User:

"What is the purpose of FastAPI?"

System stores:

"FastAPI is a Python framework used for building APIs."

**Step 2: Store Additional Information**

User:

"What is React used for?"

System stores:

"React is a JavaScript library for building user interfaces."

**Step 3: Submit a New Query**

User:

"Which framework helps create Python backend APIs?"

**Step 4: Retrieve Memory**

The retrieval mechanism searches the external memory bank.

**Step 5: Return Results**

The system identifies the previously stored FastAPI information as a relevant memory.

### Expected Workflow

```text
STORE INFORMATION
       |
       v
GENERATE EMBEDDING
       |
       v
WRITE TO MEMORY
       |
       v
USER SUBMITS QUERY
       |
       v
GENERATE QUERY EMBEDDING
       |
       v
SEARCH MEMORY
       |
       v
CALCULATE SIMILARITY
       |
       v
RETRIEVE TOP-K RESULTS
       |
       v
DISPLAY RESULTS
```

The conversational recall demonstration uses semantic retrieval. It should not be confused with a fully trained language model that independently generates factual answers.

---

# 🔗 Gemini Embedding Integration

Google Gemini embedding services provide vector representations of textual information.

The embedding service converts input text into numerical vectors.

### Example

Input:

```text
"Neural networks can use external memory."
```

Output:

```python
[
    0.123,
    -0.456,
    0.789,
    ...
]
```

The embedding dimension depends on the selected embedding model and configuration.

The system should project the resulting embedding into the memory dimension before passing it to the memory module.

### Embedding Pipeline

```text
INPUT TEXT
    |
    v
GEMINI API
    |
    v
TEXT EMBEDDING
    |
    v
DIMENSION PROJECTION
    |
    v
NORMALIZATION
    |
    v
MEMORY BANK
```

### Environment Configuration

```env
GEMINI_API_KEY=your_google_gemini_api_key
```

Never commit actual API keys to GitHub.

---

# ⚙️ Backend Architecture

The backend uses FastAPI and provides REST endpoints for all major application operations.

### Responsibilities

- Manage memory operations.
- Generate embeddings.
- Handle prediction requests.
- Start training operations.
- Store training metrics.
- Retrieve memory snapshots.
- Manage application sessions.
- Save model checkpoints.
- Provide monitoring information.

### Backend Modules

| Module | Responsibility |
|---|---|
| main.py | Application entry point |
| config.py | Application settings |
| database.py | Database connection |
| memory_bank.py | External memory |
| attention_reader.py | Differentiable reading |
| attention_writer.py | Differentiable writing |
| base_network.py | Base neural network |
| memory_augmented_model.py | Combined architecture |
| trainer.py | Training pipeline |
| gemini_service.py | Embedding integration |
| model_registry.py | Model management |

---

# 🎨 Frontend Architecture

The frontend uses React and Vite to provide an interactive dashboard.

The UI is designed around a modern dark interface with clear visualizations.

## Dashboard

Displays:

- Total memory slots.
- Used memory slots.
- Retrieval operations.
- Training status.
- Latest training metrics.
- System health.

## Memory Bank

Provides:

- Memory slot visualization.
- Memory content inspection.
- Embedding information.
- Similarity values.
- Memory search.
- Memory write operations.

## Query Playground

Allows users to:

1. Enter a natural-language query.
2. Generate its embedding.
3. Retrieve related memories.
4. Inspect similarity scores.
5. View the retrieval result.

## Training Monitor

Displays:

- Training configuration.
- Current epoch.
- Loss progression.
- Validation metrics.
- Training history.

## Sessions

Provides information about previous application sessions and associated operations.

## Logs

Displays application events, retrieval history, and execution information.

---

# 🗄️ Database Design

SQLite provides lightweight persistent storage.

The application uses SQLAlchemy for database interaction.

### 1. sessions

Stores application sessions.

| Column | Description |
|---|---|
| id | Primary key |
| session_name | Session name |
| status | Session status |
| created_at | Creation timestamp |

### 2. memory_slots

Stores persistent memory records.

| Column | Description |
|---|---|
| id | Memory identifier |
| content | Original text |
| embedding | Serialized vector |
| slot_index | Memory slot position |
| created_at | Creation timestamp |
| updated_at | Last update |

### 3. memory_snapshots

Stores memory snapshots.

| Column | Description |
|---|---|
| id | Snapshot identifier |
| session_id | Associated session |
| memory_data | Serialized memory |
| created_at | Snapshot timestamp |

### 4. training_runs

Stores training execution information.

| Column | Description |
|---|---|
| id | Training identifier |
| configuration | Training configuration |
| status | Execution status |
| started_at | Start timestamp |
| completed_at | Completion timestamp |

### 5. training_metrics

Stores epoch-wise training metrics.

| Column | Description |
|---|---|
| id | Metric identifier |
| training_run_id | Associated training run |
| epoch | Epoch number |
| loss | Training loss |
| accuracy | Accuracy where applicable |
| created_at | Metric timestamp |

### 6. query_logs

Stores query and retrieval information.

| Column | Description |
|---|---|
| id | Query identifier |
| session_id | Associated session |
| query_text | Original query |
| retrieved_slots | Retrieved memory references |
| latency_ms | Retrieval duration |
| created_at | Query timestamp |

---

# 🔌 API Documentation

The backend exposes REST APIs through FastAPI.

Interactive API documentation is available through Swagger UI.

## Application

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Health check |

## Training

| Method | Endpoint | Description |
|---|---|---|
| POST | `/train` | Start model training |
| GET | `/train/status` | Retrieve training status |
| GET | `/train/history` | Retrieve training history |

## Memory

| Method | Endpoint | Description |
|---|---|---|
| GET | `/memory` | Retrieve memory overview |
| GET | `/memory/slots` | Retrieve memory slots |
| POST | `/memory/write` | Write new memory |
| POST | `/memory/read` | Perform differentiable memory read |
| GET | `/memory/search` | Search stored memory |
| GET | `/memory/snapshots` | Retrieve memory snapshots |

## Prediction

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Generate prediction |
| POST | `/embeddings` | Generate text embedding |

## Metrics

| Method | Endpoint | Description |
|---|---|---|
| GET | `/metrics` | Retrieve system metrics |
| GET | `/metrics/training` | Retrieve training metrics |
| GET | `/metrics/retrieval` | Retrieve retrieval metrics |

*The endpoint paths above describe the intended API contract. Adjust them to match the actual route prefixes and implementations in the code.*

---

# 💻 Installation and Setup

## Prerequisites

Install the following:

- Python 3.11 or higher.
- Node.js 18 or higher.
- npm.
- Git.
- Google Gemini API key.
- VS Code or another code editor.

The application is designed to run on CPU-only systems.

A dedicated GPU is not required for the small demonstration model.

## Step 1: Clone Repository

```bash
git clone https://github.com/vishakha2121/neural-memory-augmentation.git
```

## Step 2: Open Project

```bash
cd neural-memory-augmentation
```

## Step 3: Create Python Virtual Environment

```bash
cd backend
```

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

## Step 4: Install Backend Dependencies

```bash
pip install -r requirements.txt
```

## Step 5: Configure Environment Variables

Create a `.env` file in the backend directory.

```env
APP_NAME=Neural Memory Augmentation
APP_ENV=development
DEBUG=True

DATABASE_URL=sqlite:///../database/neural_memory.db

GEMINI_API_KEY=your_api_key_here

MEMORY_SLOTS=128
MEMORY_DIM=64
TOP_K=3

MODEL_DEVICE=cpu
```

## Step 6: Initialize Database

```bash
python scripts/init_db.py
```

## Step 7: Start Backend

```bash
python run.py
```

Backend server:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## Step 8: Install Frontend Dependencies

Open another terminal.

```bash
cd frontend
```

```bash
npm install
```

## Step 9: Start Frontend

```bash
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

# 🔐 Environment Configuration

Example `.env.example`:

```env
# Application
APP_NAME=Neural Memory Augmentation
APP_ENV=development
DEBUG=True

# Backend
HOST=127.0.0.1
PORT=8000

# Database
DATABASE_URL=sqlite:///../database/neural_memory.db

# Google Gemini
GEMINI_API_KEY=

# Memory Configuration
MEMORY_SLOTS=128
MEMORY_DIM=64
TOP_K=3

# Machine Learning
MODEL_DEVICE=cpu
BATCH_SIZE=16
EPOCHS=10
LEARNING_RATE=0.001
```

Frontend environment configuration:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

**Important:** The frontend must never contain the Gemini API key. All Gemini API calls should be made through the backend.

---

# 🧪 Testing

The project includes automated tests for important system components.

### Memory Bank Tests

```bash
pytest tests/test_memory_bank.py -v
```

### API Tests

```bash
pytest tests/test_api.py -v
```

### Training Tests

```bash
pytest tests/test_training.py -v
```

### Run All Tests

```bash
pytest -v
```

### Recommended Test Scenarios

| Test | Expected Behavior |
|---|---|
| Memory initialization | Creates correctly shaped memory |
| Memory read | Returns valid weighted representation |
| Memory write | Updates selected memory slots |
| Attention normalization | Weights sum to approximately 1 |
| Embedding generation | Returns valid numerical vector |
| Memory search | Returns ranked retrieval results |
| Training | Executes forward and backward passes |
| Checkpoint | Saves and restores model state |
| API health | Returns successful response |

---

# ⚡ Performance Optimization

The project is designed to work on standard CPU-based computers.

Recommended demonstration configuration:

| Parameter | Value |
|---|---:|
| Memory slots | 128 |
| Memory dimension | 64 |
| Batch size | 16 |
| Epochs | 10 |
| Learning rate | 0.001 |
| Retrieval top-K | 3 |
| Device | CPU |

These are starting configurations, not measured performance results.

### Optimization Techniques

1. Use smaller neural network architectures.
2. Limit batch sizes.
3. Avoid unnecessary tensor copies.
4. Use PyTorch inference mode where appropriate.
5. Cache reusable embeddings.
6. Avoid repeated external API calls.
7. Persist memory snapshots periodically.
8. Use asynchronous API operations for external service calls.

---

# 🔒 Security Considerations

The application follows basic development security practices.

- API keys are stored in environment variables.
- Sensitive configuration is excluded from Git.
- Input validation is performed through Pydantic.
- Database access is managed through SQLAlchemy.
- File uploads should be validated.
- API errors should not expose secrets.
- External API requests should use timeouts.
- User-provided text should be treated as untrusted input.

This project is a local development demonstration and is not intended to be deployed publicly without additional security controls.

---

# ⚠️ Limitations

The current architecture has several limitations:

1. SQLite is suitable for local experimentation but is not ideal for high-concurrency workloads.
2. JSON-based embedding storage is not optimized for large-scale vector search.
3. Gemini embedding requests depend on network connectivity and API availability.
4. CPU execution limits the scale of neural network training.
5. The demonstration memory capacity is intentionally small.
6. Semantic retrieval quality depends on the embedding model.
7. Differentiable memory operations require a PyTorch computational graph; SQLite operations themselves are not differentiable.
8. A conversational recall demonstration does not automatically provide unrestricted language generation.
9. Memory persistence and trainable memory state require explicit synchronization.

---

# 🚀 Future Enhancements

Potential improvements include:

### 1. Neural Turing Machine Architecture

Implement complete NTM-inspired addressing mechanisms, including content-based and location-based addressing.

### 2. Differentiable Neural Computer

Extend the architecture with dynamic allocation, temporal linking, and more sophisticated memory management.

### 3. Advanced Memory Addressing

Implement multiple read heads and write heads.

### 4. Vector Database Integration

Introduce PostgreSQL with pgvector or a specialized vector database for scalable semantic retrieval.

### 5. Persistent Memory Management

Implement memory versioning, snapshot restoration, and selective memory deletion.

### 6. Multi-Head Attention

Explore multiple attention heads for retrieving different types of information.

### 7. Advanced Neural Architectures

Experiment with LSTM, GRU, and Transformer-based memory controllers.

### 8. Evaluation Framework

Add retrieval precision, recall, F1, and task-specific accuracy measurements.

### 9. Cloud Deployment

Deploy the application using cloud infrastructure.

### 10. Distributed Memory

Explore memory partitioning and distributed retrieval for larger datasets.

---

# 🎓 Learning Outcomes

This project provides practical experience with:

- Deep learning architecture design.
- PyTorch tensor operations.
- Neural network training.
- Differentiable computation.
- Attention mechanisms.
- Neural Turing Machine concepts.
- External memory architectures.
- Semantic embeddings.
- Similarity-based retrieval.
- REST API development.
- React application development.
- Database modeling.
- Model checkpoint management.
- ML system integration.
- End-to-end application development.

---

# 🌍 Potential Use Cases

The architecture can serve as a foundation for experimentation in:

1. Conversational memory systems.
2. Knowledge retrieval applications.
3. Long-context information processing.
4. Memory-augmented neural networks.
5. Intelligent tutoring systems.
6. Document recall applications.
7. Context-aware AI assistants.
8. Research-oriented neural architectures.
9. Sequence learning experiments.
10. Adaptive information retrieval.

These are potential application areas rather than claims that every capability is already implemented.

---

# 📚 References and Research Papers

The project is conceptually inspired by research into differentiable external memory and neural architectures.

### 1. Neural Turing Machines

Graves, Wayne, and Danihelka (2014).

*Neural Turing Machines.*

https://arxiv.org/abs/1410.5401

### 2. Differentiable Neural Computers

Graves et al. (2016).

*Hybrid Computing Using a Neural Network with Dynamic External Memory.*

https://www.nature.com/articles/nature20101

### 3. Attention Is All You Need

Vaswani et al. (2017).

*Attention Is All You Need.*

https://arxiv.org/abs/1706.03762

### 4. PyTorch Documentation

https://pytorch.org/docs/stable/index.html

### 5. FastAPI Documentation

https://fastapi.tiangolo.com/

### 6. Google Gemini API Documentation

https://ai.google.dev/gemini-api/docs

### 7. React Documentation

https://react.dev/

---

# 👩‍💻 Author

**Vishakha Vinod Katmore**

AI/ML Engineer | Generative AI | Deep Learning | Neural Networks | RAG | Agentic AI

### Professional Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Generative AI
- Neural Network Architectures
- Agentic AI
- Natural Language Processing
- AI Engineering
- Full-Stack AI Applications

### GitHub

https://github.com/vishakha2121

---

# ⭐ Project Summary

Neural Network Memory Augmentation explores how conventional neural networks can be extended with an external differentiable memory system.

By combining PyTorch-based neural computation, attention-driven memory access, differentiable read/write operations, semantic text embeddings, FastAPI services, React visualizations, and persistent database storage, the project provides an end-to-end experimental framework for studying memory-augmented neural architectures.

The central idea is simple:

**A neural network should not be limited to what it has learned in its parameters. It should also be able to access, retrieve, and update information stored in an external memory system.**

---

<p align="center">

  **Built with Python, PyTorch, FastAPI, React, and Google Gemini.**

  ⭐ If you find this project interesting, consider giving the repository a star!

</p>