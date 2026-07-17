### Phase 1 : Uncompressed Baseline Profiling

# General Instructions:
You are acting as an expert PyTorch engineer. Your task is to implement Phase 1 of a vision-language token compression research project targeting Qwen3-VL. Do not implement any custom attention projectors or training loops in this phase. Do not use VLMEvalKit. Your sole objective is to establish the absolute ground truth for memory (KV-cache) and latency on a dense OCR task.

# Environment & Hardware
- Hardware: Single H100 GPU (80GB VRAM)
- Hugging Face Ecosystem: transformers, peft, and accelerate
- Attention-mechanism : flash-attn 2/3
- Pytorch with Cuda 12.x

# Directory Structure
    project_root/
    ├── config.json (Global Config)
    ├── data_loaders/
    │   ├── __init__.py
    │   ├── base_loader.py
    │   └── textvqa_loader.py
    ├── utils/
    │   ├── __init__.py
    │   └── profiler.py
    ├── scripts/
    │   └── run_baseline_profiling.py
    └── Output
        ├── baseline_metrics.csv (Output)

# Module Specifications

1. Dataset Abstraction (data_loaders/)
    - To ensure modularity for future test sets, implement a base class and a specific loader for TextVQA.
    
    Component | Implementation Details |
    | :--- | :--- |
    | **BaseDataLoader** | An abstract class defining a `get_subset(n)` method that returns an iterable of `(image_path, prompt_text, ground_truth)` tuples. |
    | **TextVQALoader** | Inherits from `BaseDataLoader`. Downloads or paths to the TextVQA validation split. Extracts a subset of exactly 100 images for rapid profiling. |

2. Profiling Engine (utils/profiler.py)
    - This module must intercept the forward pass to measure exact hardware utilization.


    | Metric | Implementation Details |
    | :--- | :--- |
    | **Peak Memory Allocation** | Runs `torch.cuda.reset_peak_memory_stats()` right before the forward pass. Runs `torch.cuda.max_memory_allocated()` right after it. |
    | **Prefill Latency** | Uses `time.perf_counter()` to measure the exact time to the first generated token. |
    | **Warm-up Manager** | Executes warm-up iterations (read from `config.json`) to stabilize GPU clocks before starting any measurement loops. |

3. Execution Script(scripts/run_baseline_profiling.py)
    - This is the main orchestration script.
    - Model Instantiation: Load Qwen/Qwen3-VL-7B-Instruct in bfloat16 precision.
    - Execution Loop: Iterate through the 100 TextVQA images provided by the TextVQALoader.
    - Data Extraction: During each forward pass, extract the shape of the visual features (e.g., image_grid_thw) to calculate the exact number of uncompressed visual tokens $N$.
    - Data Logging: Log the number of visual tokens $N$, the memory usage in GB, and the prefill latency in ms to a CSV file named baseline_metrics.csv.

# Extra Pointers
 - This is part of a bigger project, so No Training Logic: Ensure torch.no_grad() is utilized during the entire forward pass loop.
 - You must also add comments in the code to help user understand what is being done, to help him learn
 - Documentation: Provide inline comments detailing tensor shapes, especially when extracting the visual token count $N$.
 - Implement basic try/except blocks around the model generation phase in case a corrupted image is passed from the dataset and have visible logs.


