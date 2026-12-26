// InferCliff Pi Extension — First-class LLM Inference Roofline & Trace Simulator tool for Pi
import { Type } from "@sinclair/typebox";

const TRACE_API = "https://an-maya-infercliff-trace.moonlightlabs.workers.dev";
const ROOFLINE_API = "https://an-kai-infercliff-api.moonlightlabs.workers.dev";

export default function (pi) {
  pi.registerTool({
    name: "infercliff_bench",
    label: "InferCliff Bench",
    description:
      "Run live arXiv-calibrated LLM inference roofline, spec-decode concurrency cliff, or trace-driven workload simulation via InferCliff APIs (art-5 & art-21).",
    parameters: Type.Object({
      mode: Type.Union([
        Type.Literal("trace"),
        Type.Literal("roofline"),
        Type.Literal("cliff"),
        Type.Literal("presets"),
      ]),
      model: Type.Optional(Type.String({ description: "e.g. qwen4-35b-a3b-hybrid, llama-3.1-70b, deepseek-v3-671b" })),
      gpu: Type.Optional(Type.String({ description: "e.g. b200-sxm, h100-sxm, a100-sxm, l40s-48gb" })),
      concurrency: Type.Optional(Type.Integer({ minimum: 1 })),
      spec_profile: Type.Optional(Type.String({ description: "eagle-3, dflash2, or plateautree" })),
      tp_size: Type.Optional(Type.Integer({ minimum: 1, maximum: 16 })),
      params_b: Type.Optional(Type.Number({ description: "Model parameters in billions (default 70)" })),
      num_layers: Type.Optional(Type.Integer({ description: "Number of transformer layers" })),
      num_kv_heads: Type.Optional(Type.Integer({ description: "Number of KV heads" })),
      head_dim: Type.Optional(Type.Integer({ description: "Head dimension" })),
      kv_dtype: Type.Optional(Type.String({ description: "fp16, bf16, fp8, nvfp4" })),
      vram_gb: Type.Optional(Type.Number({ description: "VRAM in GB" })),
      mem_bw_gbps: Type.Optional(Type.Number({ description: "Memory bandwidth in GB/s" })),
      seq_len: Type.Optional(Type.Integer({ description: "Sequence length (default 4096)" })),
      alpha: Type.Optional(Type.Number({ description: "Speculative acceptance rate" })),
      draft_k: Type.Optional(Type.Integer({ description: "Draft length k" })),
    }),
    async execute(_id, params) {
      let url;
      let opts = { method: "GET", headers: { "Content-Type": "application/json" } };
      if (params.mode === "presets") {
        url = `${TRACE_API}/v1/presets`;
      } else if (params.mode === "trace") {
        url = `${TRACE_API}/v1/trace`;
        opts.method = "POST";
        opts.body = JSON.stringify({
          model: params.model || "qwen4-35b-a3b-hybrid",
          gpu: params.gpu || "b200-sxm",
          spec_profile: params.spec_profile || "dflash2",
          tp_size: params.tp_size || 1,
        });
      } else if (params.mode === "roofline") {
        url = `${ROOFLINE_API}/v1/roofline`;
        opts.method = "POST";
        const bodyObj = {
          params_b: params.params_b || 70,
          num_layers: params.num_layers || 80,
          num_kv_heads: params.num_kv_heads || 8,
          head_dim: params.head_dim || 128,
          kv_dtype: params.kv_dtype || "fp8",
          weight_bytes_per_param: 1,
          vram_gb: params.vram_gb || 80,
          mem_bw_gbps: params.mem_bw_gbps || 3350,
          tflops_fp16: 989,
          seq_len: params.seq_len || 4096,
          concurrency: params.concurrency || 16,
        };
        opts.body = JSON.stringify(bodyObj);
      } else {
        url = `${ROOFLINE_API}/v1/spec-decode-cliff`;
        opts.method = "POST";
        const bodyObj = {
          params_b: params.params_b || 70,
          num_layers: params.num_layers || 80,
          num_kv_heads: params.num_kv_heads || 8,
          head_dim: params.head_dim || 128,
          kv_dtype: params.kv_dtype || "fp8",
          weight_bytes_per_param: 1,
          vram_gb: params.vram_gb || 80,
          mem_bw_gbps: params.mem_bw_gbps || 3350,
          tflops_fp16: 989,
          seq_len: params.seq_len || 4096,
          concurrency: params.concurrency || 1,
          alpha: params.alpha || 0.75,
          draft_k: params.draft_k || 4,
          draft_overhead_ratio: 0.12,
        };
        opts.body = JSON.stringify(bodyObj);
      }
      const resp = await fetch(url, opts);
      const text = await resp.text();
      return {
        content: [{ type: "text", text: `HTTP ${resp.status} (${url})\n${text}` }],
      };
    },
  });
}
