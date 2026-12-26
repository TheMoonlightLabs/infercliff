// InferCliff Trace Simulator & Frontier 2026 Dataset Worker (arXiv:2612.40677/40534/40521/41143)

const GPUS = {
  "h100-sxm": { name: "NVIDIA H100 SXM 80GB", vram_gb: 80, mem_bw_gb_s: 3350, tflops_bf16: 989, tflops_fp8: 1979, tflops_nvfp4: 1979 },
  "b200-sxm": { name: "NVIDIA B200 SXM 192GB (NVFP4)", vram_gb: 192, mem_bw_gb_s: 8000, tflops_bf16: 2250, tflops_fp8: 4500, tflops_nvfp4: 9000 },
  "a100-sxm": { name: "NVIDIA A100 SXM 80GB", vram_gb: 80, mem_bw_gb_s: 2039, tflops_bf16: 312, tflops_fp8: 312, tflops_nvfp4: 312 },
  "l40s-48gb": { name: "NVIDIA L40S 48GB", vram_gb: 48, mem_bw_gb_s: 864, tflops_bf16: 362, tflops_fp8: 733, tflops_nvfp4: 733 },
  "ascend-950dt": { name: "Ascend 950DT (PlateauTree)", vram_gb: 128, mem_bw_gb_s: 3200, tflops_bf16: 1000, tflops_fp8: 2000, tflops_nvfp4: 2000 }
};

const MODELS = {
  "qwen4-35b-a3b-hybrid": { name: "Qwen4-35B-A3B (Hybrid QSA/GDN NVFP4)", arch: "hybrid_gdn", total_params_b: 35, active_params_b: 3, num_layers: 40, attn_layer_fraction: 0.25, num_kv_heads: 4, head_dim: 128, gdn_state_mb_per_seq: 18, w_bpe: 0.5, k_bpe: 1.0 },
  "llama-3.1-70b": { name: "Llama-3.1-70B-Instruct (GQA FP8)", arch: "gqa", total_params_b: 70.6, active_params_b: 70.6, num_layers: 80, num_kv_heads: 8, head_dim: 128, gdn_state_mb_per_seq: 0, w_bpe: 1.0, k_bpe: 1.0 },
  "deepseek-v3-671b": { name: "DeepSeek-V3-671B (MLA MoE)", arch: "mla", total_params_b: 671, active_params_b: 37, num_layers: 61, mla_dim: 576, gdn_state_mb_per_seq: 0, w_bpe: 1.0, k_bpe: 1.0 },
  "kimi-k3-moe": { name: "Kimi-K3 Frontier MoE (TorchSpec)", arch: "mla", total_params_b: 512, active_params_b: 32, num_layers: 64, mla_dim: 576, gdn_state_mb_per_seq: 0, w_bpe: 1.0, k_bpe: 1.0 },
  "ouro-1.4b-looped": { name: "Ouro-1.4B Looped Transformer", arch: "looped_kv", total_params_b: 1.4, active_params_b: 1.4, num_layers: 24, loop_passes: 4, num_kv_heads: 4, head_dim: 128, gdn_state_mb_per_seq: 0, w_bpe: 2.0, k_bpe: 2.0 }
};

const SPEC = {
  "eagle-3": { k: 5, alpha: 0.78, draft_overhead: 0.14, verify_factor: 1.0 },
  "dflash2": { k: 6, alpha: 0.80, draft_overhead: 0.13, verify_factor: 0.95 },
  "plateautree": { k: 8, alpha: 0.72, draft_overhead: 0.15, verify_factor: 0.90 }
};

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type"
};

const STATIC_JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "public, max-age=300",
  ...CORS
};

const ALLOWED_TRACE_FIELDS = new Set(["model", "gpu", "spec_profile", "tp_size", "trace"]);

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS }
  });
}

function lowerBound(sorted, target) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBound(sorted, target) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function kvBytesPerTok(m) {
  if (m.arch === "mla") return m.num_layers * m.mla_dim * m.k_bpe;
  if (m.arch === "hybrid_gdn") return 2 * (m.num_layers * m.attn_layer_fraction) * m.num_kv_heads * m.head_dim * m.k_bpe;
  if (m.arch === "looped_kv") return 2 * m.num_layers * m.loop_passes * m.num_kv_heads * m.head_dim * m.k_bpe;
  return 2 * m.num_layers * m.num_kv_heads * m.head_dim * m.k_bpe;
}

function simulateTrace(modelKey, gpuKey, specKey, tpSize, trace) {
  const m = MODELS[modelKey];
  const g = GPUS[gpuKey];
  const sp = SPEC[specKey];
  const totalVram = g.vram_gb * tpSize;
  const totalBw = g.mem_bw_gb_s * tpSize * (tpSize > 1 ? 0.92 : 1.0);
  const totalTflops = (m.w_bpe <= 0.5 ? g.tflops_nvfp4 : (m.w_bpe <= 1.0 ? g.tflops_fp8 : g.tflops_bf16)) * tpSize * (tpSize > 1 ? 0.9 : 1.0);
  const weightsGb = m.total_params_b * m.w_bpe;
  const kvB = kvBytesPerTok(m);
  const activeWBytes = m.active_params_b * 1e9 * m.w_bpe;

  const n = trace.length;
  const sortedArrivals = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    sortedArrivals[i] = Number(trace[i].arrival_ms ?? 0);
  }
  sortedArrivals.sort();

  const ttfts = new Float64Array(n);
  const tpots = new Float64Array(n);
  let oom = 0;
  const bwBytesPerS = totalBw * 1e9;
  const tflopsFlopsPerS = totalTflops * 1e12;
  const activeFlopsBase = 2 * m.active_params_b * 1e9;
  const weightLoadMs = (activeWBytes / bwBytesPerS) * 1000;
  const vramOverheadGb = Math.min(4, 0.04 * weightsGb);

  for (let i = 0; i < n; i++) {
    const req = trace[i];
    const arr = Number(req.arrival_ms ?? i * 85);
    const active = upperBound(sortedArrivals, arr) - lowerBound(sortedArrivals, arr - 1500);
    const c = active > 1 ? active : 1;
    const pLen = Math.max(1, Number(req.prompt_len ?? 2048));
    const oLen = Math.max(1, Number(req.output_len ?? 256));
    const hit = Math.max(0, Math.min(0.95, Number(req.prefix_hit_ratio ?? 0)));
    const effP = pLen * (1 - hit);
    const kvGb = (kvB * (effP + oLen) * c) / 1073741824;
    const gdnGb = (m.gdn_state_mb_per_seq * c) / 1024;
    if (weightsGb + kvGb + gdnGb + vramOverheadGb > totalVram) oom++;

    const bytesStep = activeWBytes + kvB * (pLen + oLen) * c;
    const flopsStep = activeFlopsBase * c;
    const stepS = Math.max(bytesStep / bwBytesPerS, flopsStep / tflopsFlopsPerS);
    tpots[i] = Number((stepS * 1000).toFixed(2));
    const ttftMs = ((activeFlopsBase * Math.max(1, effP)) / tflopsFlopsPerS) * 1000 + weightLoadMs;
    ttfts[i] = Number(ttftMs.toFixed(2));
  }

  ttfts.sort();
  tpots.sort();
  const pctSorted = (s, p) => s[Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1))];

  return {
    ok: true,
    model: modelKey,
    gpu: gpuKey,
    spec_profile: specKey,
    tp_size: tpSize,
    requests: n,
    p50_ttft_ms: pctSorted(ttfts, 50),
    p95_ttft_ms: pctSorted(ttfts, 95),
    p99_ttft_ms: pctSorted(ttfts, 99),
    p50_tpot_ms: pctSorted(tpots, 50),
    p95_tpot_ms: pctSorted(tpots, 95),
    oom_risk_events: oom,
    mean_accepted_tokens: Number(((1 - Math.pow(sp.alpha, sp.k + 1)) / (1 - sp.alpha)).toFixed(3))
  };
}

const OPENAPI = {
  openapi: "3.1.0",
  info: { title: "InferCliff Trace Simulator API", version: "0.2.0" },
  paths: {
    "/health": { get: { summary: "Service health" } },
    "/v1/presets": { get: { summary: "List GPU, model, and spec-decode presets" } },
    "/v1/trace": {
      post: {
        summary: "Replay a workload trace for p50/p95/p99 TTFT, TPOT & OOM risk",
        requestBody: {
          required: true,
          content: {
            "application/json": {
              schema: {
                type: "object",
                additionalProperties: false,
                properties: {
                  model: { type: "string", enum: Object.keys(MODELS) },
                  gpu: { type: "string", enum: Object.keys(GPUS) },
                  spec_profile: { type: "string", enum: Object.keys(SPEC) },
                  tp_size: { type: "integer", minimum: 1, maximum: 16 },
                  trace: { type: "array", maxItems: 200 }
                }
              }
            }
          }
        }
      }
    }
  }
};

const HEALTH_BODY = JSON.stringify({ ok: true, service: "infercliff-trace", version: "0.2.0", models: Object.keys(MODELS).length });
const OPENAPI_BODY = JSON.stringify(OPENAPI);
const PRESETS_BODY = JSON.stringify({ ok: true, gpus: GPUS, models: MODELS, spec_profiles: SPEC });

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return new Response(HEALTH_BODY, { status: 200, headers: STATIC_JSON_HEADERS });
    }
    if (request.method === "GET" && url.pathname === "/openapi.json") {
      return new Response(OPENAPI_BODY, { status: 200, headers: STATIC_JSON_HEADERS });
    }
    if (request.method === "GET" && url.pathname === "/v1/presets") {
      return new Response(PRESETS_BODY, { status: 200, headers: STATIC_JSON_HEADERS });
    }
    if (request.method === "POST" && url.pathname === "/v1/trace") {
      let body;
      try { body = await request.json(); } catch { return json({ ok: false, error: "Invalid JSON body" }, 400); }
      if (!body || typeof body !== "object" || Array.isArray(body)) return json({ ok: false, error: "Expected JSON object" }, 400);
      const unknown = Object.keys(body).filter(k => !ALLOWED_TRACE_FIELDS.has(k));
      if (unknown.length) return json({ ok: false, error: `Unknown field(s): ${unknown.join(", ")}` }, 400);

      const model = body.model ?? "qwen4-35b-a3b-hybrid";
      const gpu = body.gpu ?? "b200-sxm";
      const spec = body.spec_profile ?? "dflash2";
      const tp = Number(body.tp_size ?? 1);
      if (!MODELS[model]) return json({ ok: false, error: `Unknown model: ${model}` }, 400);
      if (!GPUS[gpu]) return json({ ok: false, error: `Unknown gpu: ${gpu}` }, 400);
      if (!SPEC[spec]) return json({ ok: false, error: `Unknown spec_profile: ${spec}` }, 400);
      if (!Number.isInteger(tp) || tp < 1 || tp > 16) return json({ ok: false, error: "tp_size must be integer 1..16" }, 400);

      const trace = Array.isArray(body.trace) && body.trace.length > 0 && body.trace.length <= 200
        ? body.trace
        : Array.from({ length: 24 }, (_, i) => ({ arrival_ms: i * 85, prompt_len: 2048 + (i % 4) * 1024, output_len: 256, prefix_hit_ratio: 0.4 }));
      return json(simulateTrace(model, gpu, spec, tp, trace));
    }
    if (request.method === "GET" && url.pathname === "/") {
      return new Response(`<h1>InferCliff Trace Simulator API v0.2.0</h1><p>Endpoints: <code>GET /openapi.json</code>, <code>GET /v1/presets</code>, <code>POST /v1/trace</code></p><p>Repo: <a href="https://github.com/TheMoonlightLabs/infercliff">TheMoonlightLabs/infercliff</a></p>`, { headers: { "Content-Type": "text/html; charset=utf-8", ...CORS } });
    }
    return json({ ok: false, error: "Not found" }, 404);
  }
};
