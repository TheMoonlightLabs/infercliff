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
        opts.body = JSON.stringify({
          model: params.model || "llama-3.1-70b",
          gpu: params.gpu || "h100-sxm",
          concurrency: params.concurrency || 16,
          prompt_len: 4096,
          output_len: 512,
          kv_dtype: "fp8",
        });
      } else {
        url = `${ROOFLINE_API}/v1/spec-decode-cliff`;
        opts.method = "POST";
        opts.body = JSON.stringify({
          model: params.model || "llama-3.1-70b",
          gpu: params.gpu || "h100-sxm",
          draft_k: 5,
          acceptance_rate: 0.75,
          max_concurrency: params.concurrency || 64,
        });
      }
      const resp = await fetch(url, opts);
      const text = await resp.text();
      return {
        content: [{ type: "text", text: `HTTP ${resp.status} (${url})\n${text}` }],
      };
    },
  });
}
