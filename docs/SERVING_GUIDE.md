# Inferno Serving Engine Guide

This guide covers how to start, stop, and manage the Inferno inference and serving engine.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Starting the Server](#starting-the-server)
3. [Stopping the Server](#stopping-the-server)
4. [Server Management](#server-management)
5. [Resource Estimation](#resource-estimation)
6. [API Usage](#api-usage)
7. [Configuration Options](#configuration-options)
8. [Troubleshooting](#troubleshooting)

---

## Quick Start

```bash
# Install Inferno
pip install -e .

# Start serving a model
python -m inferno.api.server --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Or use the server manager
python scripts/server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

---

## Starting the Server

### Method 1: Direct Module Invocation

```bash
python -m inferno.api.server --model <MODEL_ID> [OPTIONS]
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--model` | (required) | HuggingFace model ID |
| `--host` | `0.0.0.0` | Host to bind to |
| `--port` | `8000` | Port to listen on |
| `--dtype` | `float16` | Data type (float16, bfloat16, float32) |
| `--max-model-len` | (auto) | Maximum context length |
| `--gpu-memory-utilization` | `0.9` | Fraction of GPU memory to use |
| `--tensor-parallel-size` | `1` | Number of GPUs for tensor parallelism |

**Examples:**

```bash
# Basic usage
python -m inferno.api.server --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Custom port and host
python -m inferno.api.server \
    --model meta-llama/Llama-2-7b-hf \
    --host 0.0.0.0 \
    --port 8080

# With memory optimization
python -m inferno.api.server \
    --model mistralai/Mistral-7B-v0.1 \
    --dtype float16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096
```

### Method 2: Server Manager Script

The server manager provides daemonization and lifecycle management:

```bash
# Start server (runs in background)
python scripts/server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Start in foreground (for debugging)
python scripts/server_manager.py start --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --foreground

# With custom settings
python scripts/server_manager.py start \
    --model meta-llama/Llama-2-7b-hf \
    --port 8080 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9
```

### Method 3: Python API

```python
from inferno.api.server import create_app, serve

# Create and run server
app = create_app(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
serve(app, host="0.0.0.0", port=8000)
```

---

## Stopping the Server

### Method 1: Keyboard Interrupt

If running in foreground, press `Ctrl+C`:

```
^C
Shutting down...
Server stopped.
```

### Method 2: Server Manager

```bash
# Graceful stop
python scripts/server_manager.py stop

# Force kill (if graceful stop fails)
python scripts/server_manager.py stop --force
```

### Method 3: Manual Process Kill

```bash
# Find the process
ps aux | grep inferno

# Kill by PID
kill <PID>

# Or force kill
kill -9 <PID>
```

### Method 4: Using PID File

```bash
# The server manager stores PID in ~/.inferno/server.pid
kill $(cat ~/.inferno/server.pid)
```

---

## Server Management

### Check Status

```bash
python scripts/server_manager.py status
```

Output:
```
==================================================
INFERNO SERVER STATUS
==================================================
  Status:  RUNNING
  PID:     12345
  URL:     http://0.0.0.0:8000
  Model:   TinyLlama/TinyLlama-1.1B-Chat-v1.0
==================================================
```

### View Logs

```bash
# Last 50 lines
python scripts/server_manager.py logs

# Follow logs in real-time
python scripts/server_manager.py logs --follow

# Custom number of lines
python scripts/server_manager.py logs --lines 100
```

### Restart Server

```bash
python scripts/server_manager.py restart --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

---

## Resource Estimation

Before deploying a model, estimate its resource requirements:

```bash
python scripts/estimate_resources.py <MODEL_ID>
```

**Examples:**

```bash
# Basic estimation
python scripts/estimate_resources.py TinyLlama/TinyLlama-1.1B-Chat-v1.0

# With custom settings
python scripts/estimate_resources.py meta-llama/Llama-2-7b-hf \
    --context-length 4096 \
    --batch-size 8 \
    --dtype float16

# JSON output (for scripting)
python scripts/estimate_resources.py mistralai/Mistral-7B-v0.1 --json
```

**Sample Output:**

```
======================================================================
INFERNO ENGINE - RESOURCE ESTIMATION REPORT
======================================================================

                         MODEL INFORMATION
----------------------------------------------------------------------
  Model ID:           TinyLlama/TinyLlama-1.1B-Chat-v1.0
  Architecture:       LlamaForCausalLM
  Parameters:         1.10B (1,100,048,384)
  Layers:             22
  Hidden Size:        2048
  Attention Heads:    32 (KV: 4)

                       GPU MEMORY BREAKDOWN
----------------------------------------------------------------------
  Model Weights:      2.05 GB
  KV Cache:           352 MB
  Activations:        192 MB
  CUDA Overhead:      603 MB
  ----------------------------------------
  TOTAL:              3.17 GB

                         RECOMMENDATIONS
----------------------------------------------------------------------
  Minimum GPU VRAM:   3.52 GB
  Recommended VRAM:   4.23 GB

                        GPU COMPATIBILITY
----------------------------------------------------------------------
  Compatible GPUs:
    ✓ RTX 3060 (12GB)
    ✓ RTX 3070 (8GB)
    ✓ RTX 3070 Ti (8GB)
    ...
======================================================================
```

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### List Models

```bash
curl http://localhost:8000/v1/models
```

### Text Completions

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "prompt": "The capital of France is",
    "max_tokens": 50,
    "temperature": 0.7
  }'
```

### Chat Completions

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "messages": [
      {"role": "user", "content": "What is 2+2?"}
    ],
    "max_tokens": 100,
    "temperature": 0.7
  }'
```

### Streaming

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "prompt": "Once upon a time",
    "max_tokens": 100,
    "stream": true
  }'
```

### Python Client

```python
import requests

# Non-streaming
response = requests.post(
    "http://localhost:8000/v1/completions",
    json={
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "prompt": "Hello, my name is",
        "max_tokens": 50,
    }
)
print(response.json()["choices"][0]["text"])

# Streaming
response = requests.post(
    "http://localhost:8000/v1/completions",
    json={
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "prompt": "Once upon a time",
        "max_tokens": 100,
        "stream": True,
    },
    stream=True,
)
for line in response.iter_lines():
    if line:
        print(line.decode())
```

### OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # Inferno doesn't require API key
)

response = client.chat.completions.create(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    messages=[
        {"role": "user", "content": "What is machine learning?"}
    ],
    max_tokens=200,
)
print(response.choices[0].message.content)
```

---

## Configuration Options

### Environment Variables

| Variable | Description |
|----------|-------------|
| `INFERNO_LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `CUDA_VISIBLE_DEVICES` | GPU devices to use |
| `INFERNO_CACHE_DIR` | Directory for model cache |

### Memory Optimization

```bash
# Reduce GPU memory usage
python -m inferno.api.server \
    --model meta-llama/Llama-2-7b-hf \
    --gpu-memory-utilization 0.8 \
    --max-model-len 2048

# For limited GPU memory, reduce context length
python -m inferno.api.server \
    --model meta-llama/Llama-2-7b-hf \
    --max-model-len 1024
```

### Multi-GPU (Tensor Parallelism)

```bash
# Use 2 GPUs
python -m inferno.api.server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 2
```

---

## Troubleshooting

### Server Won't Start

1. **Check GPU memory:**
   ```bash
   nvidia-smi
   ```

2. **Estimate required resources:**
   ```bash
   python scripts/estimate_resources.py <MODEL_ID>
   ```

3. **Check logs:**
   ```bash
   python scripts/server_manager.py logs
   # Or check ~/.inferno/server.log
   ```

### Out of Memory

1. Reduce `--gpu-memory-utilization`
2. Reduce `--max-model-len`
3. Use quantization (INT8/INT4)
4. Use a smaller model

### Connection Refused

1. Check if server is running:
   ```bash
   python scripts/server_manager.py status
   ```

2. Check correct port:
   ```bash
   curl http://localhost:8000/health
   ```

3. Check firewall settings

### Slow Inference

1. Ensure CUDA is being used:
   ```python
   import torch
   print(torch.cuda.is_available())
   ```

2. Check Flash Attention is enabled:
   ```
   grep "FlashAttention" ~/.inferno/server.log
   ```

3. Reduce batch size for better latency

---

## Best Practices

1. **Always estimate resources first** before deploying a model
2. **Use float16** for most inference workloads (best speed/memory tradeoff)
3. **Set appropriate context length** - shorter = less memory, faster
4. **Monitor GPU memory** with `nvidia-smi` during operation
5. **Use the server manager** for production deployments (handles PID, logs)
6. **Enable Flash Attention** for best performance (installed by default)

---

## Support

- GitHub Issues: https://github.com/your-repo/inferno/issues
- Documentation: https://inferno.readthedocs.io
