From [InterfazeAI/sob at 276353b](https://github.com/InterfazeAI/sob/tree/276353b15b2a8641cfd3829beb758897b7c2489f), MIT. See LICENSE here. Only evaluation code and prompt constants are included. No SOB data.

* `evaluate.py` and `utils/utils.py` (here `utils.py`) are unmodified.
* `prompt.py` contains only `SYSTEM_PROMPT` from `sob/common/prompts.py`.
* See `sob/providers/vllm.py` for the user message and candidate parsing, and `scripts/build_leaderboard.py` for modality aggregation. Local panels have their own denominators.
