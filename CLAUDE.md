# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **GPU Infrastructure Recommender** for AI/ML workloads - a Gradio-based web application that estimates VRAM requirements and recommends cost-optimal GPU configurations for Large Language Model (LLM) inference and training. It uses empirically-validated formulas (±15-20% accuracy) based on MLPerf benchmarks, vendor specifications, and production deployment data.

**Key Capabilities:**
- Automatic model resolution from HuggingFace Hub or manual configuration
- VRAM estimation for inference (single/batched) and training (Full FT, LoRA, QLoRA)
- Throughput prediction with quantization speedups (int4: 3x, int8: 1.8x)
- Cost analysis across multiple GPU configs and pricing tiers (IndiaAI pricing)
- Interactive Plotly charts and CSV export

## Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Set HuggingFace token for gated models
export HF_TOKEN="your_token_here"

# Run the application
python app.py
```

The web interface opens at `http://localhost:7860`.

## Architecture Overview

**Single-file architecture** (`app.py`, ~2500 lines):

### Core Data Structures

- **`ModelSpec`**: Model architecture (params, layers, heads, kv_heads, head_dim, context)
- **`GPUConfig`**: GPU specifications (name, vram, count, tflops, bandwidth, pricing tiers)
- **Enums**: `Task` (Inference/Training), `FineTuningMethod` (Full/LoRA/QLoRA), `Framework` (vLLM/HuggingFace)

### Key Data Collections

- **`GPU_DATABASE`**: 55+ GPU configs (Nvidia H/B/A/L-series, AMD MI-series, Intel Gaudi)
- **`GPU_THROUGHPUT_BENCHMARKS`**: Empirical tokens/sec for GPU families at different model sizes
- **`MODEL_CHOICES`**: Pre-configured popular models (Llama, Qwen, Mistral families)
- **`PRECISION_MAP`**: Bytes per parameter for each quantization format (fp16/bf16: 2.0, int8: 1.0, int4: 0.5, nf4: 0.5625, awq/gptq: 0.52)
- **`QUANTIZATION_SPEEDUP`**: Inference speedup multipliers (int4: 3.0x, int8: 1.8x)
- **`FRAMEWORK_SPEEDUP`**: Framework efficiency (vLLM: 1.0, HuggingFace: 0.7, TensorRT: 1.3)

### Core Calculation Pipeline

**1. Model Resolution** (`resolve_model`):
- Input: Model name (e.g., "Llama 3.1 70B", "meta-llama/Llama-3.1-70B-Instruct", "70B")
- Tries HuggingFace API (`fetch_hf_config`) → Fallback to estimation (`estimate_architecture`)
- Output: `ModelSpec` with architecture parameters

**2. VRAM Calculation** (`calculate_vram`):
Components summed with 10% safety buffer:
- **Model Weights** (`calculate_model_weights`): params × bytes_per_param
- **KV Cache** (`calculate_kv_cache`): 2 × layers × batch × seq × kv_heads × head_dim × bytes
  - GQA-aware: Uses kv_heads (not heads) for memory efficiency
- **Training-only components**:
  - **Activations** (`calculate_activations`): batch × seq × hidden × layers × 12 × bytes (with gradient checkpointing)
  - **Optimizer States** (`calculate_optimizer_states`): model_weights × 4 for Full FT, adapter_params × 4 for LoRA/QLoRA
  - **Gradients** (`calculate_gradients`): model_weights × 2 for Full FT, adapter_params × 2 for LoRA/QLoRA
  - **LoRA Adapters**: 2 × rank × hidden × layers × 2 bytes (for LoRA/QLoRA)
- **Inference-only**: Framework overhead (vLLM: 1.5 GB, HuggingFace: 3.5 GB)

**Important precision override logic**: Training with LoRA/Full FT automatically upgrades quantized formats to bf16 (can't train quantized weights). Only QLoRA keeps base model quantized.

**3. Throughput Estimation** (`calculate_throughput`):
- Baseline: GPU family benchmarks interpolated for model size (`interpolate_throughput`)
- Multipliers applied:
  - Quantization speedup (inference only)
  - Framework efficiency
  - Batch scaling: `(batch/32)^0.7` for large batches, `(batch/8)^0.6` for small
  - Sequence length scaling: `(2048/seq_len)^0.15`
  - LoRA speedup: 1.6x-4.5x depending on rank and model size (`get_lora_overhead_factor`)
  - Multi-GPU communication overhead: 90% for 2-4 GPUs, 85% for 8 GPUs

**4. Hardware Recommendation** (`recommend_hardware`):
- Filters GPUs by VRAM requirement and manufacturer
- Sorts by total cost (time × hourly_price)
- Returns top 2 + generates Plotly comparison charts

### UI Functions

- **`create_interface`**: Defines Gradio Blocks layout with tabs
- **`process_request`**: Main request handler, orchestrates calculation pipeline
- **`update_ui_on_task`**: Shows/hides training-specific fields
- **`update_rank_visibility`**: Shows LoRA rank only for LoRA/QLoRA
- **`generate_analysis_csv`**: Exports detailed breakdown with formulas

## Development Guidelines

### Adding New GPU Configurations

1. Add entry to `GPU_DATABASE` (around line 566):
```python
GPUConfig('Vendor ModelName (Nx)', vram_gb, gpu_count, tflops, bandwidth_gbps,
          price_on_demand, price_1m, price_6m, price_12m)
```

2. If new GPU family, add throughput benchmarks to `GPU_THROUGHPUT_BENCHMARKS` (around line 674):
```python
'GPUFamily': {
    7: (single_inference_tps, batched_inference_tps, training_tps),
    13: (...),
    70: (...),
    405: (...),
}
```

3. Update `get_gpu_family()` (line 740) if new family doesn't match existing patterns.

### Adding New Models

Add to `MODEL_CHOICES` list (line 461) - format: `"organization/model-name"` from HuggingFace Hub.

### Precision/Quantization Formats

- Modify `PRECISION_MAP` (line 499) for new formats
- Update `QUANTIZATION_SPEEDUP` (line 537) with empirical speedup factor
- Add to `INFERENCE_ONLY_QUANT` (line 531) if training unsupported

### Calculation Modifications

Each calculation function (`calculate_*`) returns:
- `float`: VRAM in GB
- `List[str]`: Breakdown lines explaining the calculation

When modifying formulas:
1. Update the calculation logic
2. Update the breakdown strings to reflect the new formula
3. Maintain 10% safety buffer in `calculate_vram`
4. Preserve precision override logic for training

### Framework Support

Add entries to:
- `FRAMEWORK_OVERHEAD` (line 522): Memory overhead in GB
- `FRAMEWORK_SPEEDUP` (line 553): Throughput multiplier relative to vLLM

## Important Constraints

### Precision Override Logic
- **Full Fine-Tuning**: Always uses bf16 (cannot train quantized weights)
- **LoRA**: Base model uses bf16, adapters fp16
- **QLoRA**: Base model stays quantized (nf4/int4), adapters fp16, activations bf16
- **Inference**: No override, use selected precision

This is implemented in `calculate_vram()` around line 1530 and must be preserved.

### GQA (Grouped Query Attention)
KV cache uses `kv_heads` (not `heads`). Example: Llama 3 has 32 heads but 8 kv_heads = 4x memory reduction. Do not change this in `calculate_kv_cache()`.

### Throughput Scaling
- **Quantization speedups**: Apply only to inference, not training
- **LoRA speedups**: Apply only to training, not inference
- **Batch scaling**: Different formulas for batch < 8 vs ≥ 8
- **Multi-GPU**: Communication overhead increases with GPU count

## Testing Approach

The application includes no formal test suite. Test changes by:

1. Run `python app.py` and test via UI with known configurations
2. Verify calculations match expected values:
   - Llama 3.1 8B inference (fp16, batch=1, seq=2048): ~26 GB VRAM
   - Llama 3.1 70B QLoRA (nf4, rank=64, batch=16): ~104 GB VRAM
3. Check CSV export has correct formulas in breakdown section
4. Verify charts render correctly and show expected trends

## Code Organization Patterns

The codebase follows a linear structure:
1. Imports and configuration (lines 1-100)
2. Data structures (Enums, dataclasses) (lines 315-450)
3. Constants and databases (lines 455-738)
4. Helper functions (GPU family mapping, throughput interpolation) (lines 740-1075)
5. Core calculation functions (lines 1108-1620)
6. Output formatting (CSV, reports) (lines 1620-1870)
7. Hardware recommendation (lines 1869-2050)
8. UI request handler (lines 2052-2290)
9. UI definition (Gradio interface) (lines 2293-2508)

When adding functionality, follow this organization pattern. Keep calculation functions pure (no side effects) and return both numeric results and human-readable breakdowns.

## Dependencies

**Required:**
- `gradio>=4.0.0`: Web UI framework

**Optional:**
- `transformers>=4.30.0`: HuggingFace model config resolution
- `huggingface-hub>=0.16.0`: API access for gated models
- `plotly>=5.0.0`: Interactive charts

The application gracefully degrades without optional dependencies using fallback estimation.
