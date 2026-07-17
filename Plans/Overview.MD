

## **PROJECT CONTEXT: Vision-Language Token Compression**
**Mission Statement for AI Assistant:**
You are acting as a principal PyTorch engineer assisting with a research implementation for an academic submission. Your goal is to build an information-preserving visual token compression layer for Large Vision-Language Models (VLMs). You will execute this project phase-by-phase according to specific sub-specifications provided by the user, but you must strictly adhere to the global constraints and architectural paradigms outlined below.

### **1. Core Research Problem & Objective**

High-resolution VLMs produce thousands of visual tokens, leading to significant prefill latency and massive Key-Value (KV) cache overhead. While modern training-free methods prune or merge tokens to save compute, they suffer from positional bias and spatial disruption, leading to object hallucination and degraded performance on detail-sensitive tasks like OCR.

Our goal is to build a learnable bottleneck that maps $N$ raw visual tokens down to $K$ dense "Latent Concept Tokens" ($K \ll N$, e.g., $4000 \to 64$). We ensure high performance by maximizing the information entropy of our bottleneck using an attention-based Jensen-Shannon Divergence (JSD) loss.

### **2. Global Configuration Constraints**
All configurable parameters (such as `warmup_iters`, `model_id`, `subset_size`) MUST be stored and loaded from a global `config.json` file in the project root to ensure consistency across all phases.

There will be 8 separate phases to this project, follow them step-by-step as I will provide you with the Phase#.MD file for each phase.

The brief of all 8 phases are: 
Phase 1: Infrastructure & Data Foundations
    Objective: Set up a clean, robust environment and prepare the specific datasets required to test high-resolution token compression.
    
Phase 2: Uncompressed Baseline Profiling
    Objective: Establish the absolute ground truth for KV-cache memory and prefill latency to mathematically prove the efficiency of your compression layer.

Phase 3: The Attention Bottleneck Architecture
    Objective: Build the core learnable bridge that maps uncompressed visual tokens down to your distinct latent concepts.
    
Phase 4: Vectorized JSD Regularization
    Objective: Implement the mathematical novelty that forces query orthogonality and prevents representation collapse.

Phase 5: System Integration & LoRA Injection
    Objective: Splice the custom projector into the Qwen3-VL architecture without breaking the pre-trained knowledge.

Phase 6: The Overfit Sanity Check
    Objective: Prove that the architectural routing is correct and gradients flow properly before wasting compute hours on a full run.

Phase 7: The Scaled Training Pipeline
    Objective: Train the bottleneck and adapters on a broader dataset to teach the model to utilize the compressed tokens effectively.

Phase 8: Comprehensive Evaluation & Ablations
    Objective: Generate the hard data, comparative tables, and SOTA validation required to get the paper accepted.