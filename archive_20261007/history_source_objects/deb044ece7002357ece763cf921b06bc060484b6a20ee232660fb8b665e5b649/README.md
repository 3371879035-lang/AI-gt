# attn_moe_dual_v1

GPU-ready method family distinct from residual projection, trees, GRPO, and
feature-program lines: scalar process variables are tokens, a two-layer
Transformer encoder performs cross-variable mixing, and a gated four-expert
MoE emits two residuals for iron and time. Train with `train_gpu.py`; pass the
caps directory explicitly (`--caps .../strict_projection_v18/caps`). Outputs
are diagnostic only while the parent input remains non-nested.
