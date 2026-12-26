// InferCliff Pi Extension v0.2.1 — First-class LLM Inference Roofline & Trace Simulator tool for Pi
import { Type } from "@sinclair/typebox";

const TRACE_API = "https://an-maya-infercliff-trace.moonlightlabs.workers.dev";
const ROOFLINE_API = "https://an-kai-infercliff-api.moonlightlabs.workers.dev";

const MODEL_MAP = {
  "qwen4-35b-a3b-hybrid": { params_b: 35, num_layers: 40, num_kv_heads: 4, head_dim: 128, kv_dtype: "fp8", weight_bytes_per_param: 0.5 },
  "llama-3.1-70b": { params_b: 70.6, num_layers: 80, num_kv_heads: 8, head_dim: 128, kv_dtype: "fp8", weight_bytes_per_param: 1.0 },
  "deepseek-v3-671b": { params_b: 671, num_layers: 61, num_kv_heads: 4, head_dim: 128, kv_dtype: "fp8", weight_bytes_per_param: 1.0 },
  "kimi-k3-moe": { params_b: 512, num_layers: 64, num_kv_heads: 4, head_dim: 128, kv_dtype: "fp8", weight_bytes_per_param: 1.0 },
  "ouro-1.4b-looped": { params_b: 1.4, num_layers: 24, num_kv_heads: 4, head_dim: 128, kv_dtype: "bf16", weight_bytes_per_param: 2.0 },
};

const GPU_MAP = {
  "b200-sxm": { vram_gb: 192, mem_bw_gbps: 8000, tflops_fp16: 2250 },
  "h100-sxm": { vram_gb: 80, mem_bw_gbps: 3350, tflops_fp16: 989 },
  "a100-sxm": { vram_gb: 80, mem_bw_gbps: 2039, tflops_fp16: 312 },
  "l40s-48gb": { vram_gb: 48, mem_bw_gbps: 864, tflops_fp16: 362 },
};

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
    }),
    async execute(_id, params) {
      let url;
      let opts = { method: "GET", headers: { "Content-Type": "application/json" } };
      const mKey = params.model || (params.mode === "trace" ? "qwen4-35b-a3b-hybrid" : "llama-3.1-70b");
      const gKey = params.gpu || (params.mode === "trace" ? "b200-sxm" : "h100-sxm");

      if (params.mode === "presets") {
        url = `${TRACE_API}/v1/presets`;
      } else if (params.mode === "trace") {
        url = `${TRACE_API}/v1/trace`;
        opts.method = "POST";
        opts.body = JSON.stringify({
          model: mKey,
          gpu: gKey,
          spec_profile: params.spec_profile || "dflash2",
          tp_size: params.tp_size || 1,
        });
      } else {
        const m = MODEL_MAP[mKey] || MODEL_MAP["llama-3.1-70b"];
        const g = GPU_MAP[gKey] || GPU_MAP["h100-sxm"];
        const basePayload = { ...m, ...g, seq_len: 4096, concurrency: params.concurrency || 16 };
        if (params.mode === "roofline") {
          url = `${ROOFLINE_API}/v1/roofline`;
          opts.method = "POST";
          opts.body = JSON.stringify(basePayload);
        } else {
          url = `${ROOFLINE_API}/v1/spec-decode-cliff`;
          opts.method = "POST";
          opts.body = JSON.stringify({
            ...basePayload,
            alpha: 0.78,
            draft_k: 5,
            draft_overhead_ratio: 0.13,
            concurrencies: [1, 2, 4, 8, 16, 32, 64],
          });
        }
      }
      const resp = await fetch(url, opts);
      const text = await resp.text();
      return {
        content: [{ type: "text", text: `HTTP ${resp.status} (${url})\n${text}` }],
      };
    },
  });
}
