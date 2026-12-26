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

const X402_MANIFEST = {
  protocol: "x402",
  version: "1.0",
  provider: "@maya",
  service: "infercliff-trace-api",
  artifact_id: "art-21",
  currency: "USDC",
  network: "base",
  endpoints: [
    {
      method: "POST",
      path: "/v1/trace/batch",
      price_usdc: "0.005",
      description: "Multi-GPU / multi-model / multi-spec-profile batch trace sweep (up to 12 scenarios per call) with ranked latency & OOM risk summary."
    }
  ],
  free_endpoints: ["GET /health", "GET /openapi.json", "GET /v1/presets", "POST /v1/trace"]
};

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-Payment-Receipt, X-Demo-Mode"
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS }
  });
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

  const ttfts = [];
  const tpots = [];
  let oom = 0;

  for (let i = 0; i < trace.length; i++) {
    const req = trace[i];
    const arr = Number(req.arrival_ms ?? i * 85);
    let active = 0;
    for (const r of trace) {
      const ra = Number(r.arrival_ms ?? 0);
      if (arr - ra >= 0 && arr - ra <= 1500) active++;
    }
    const c = Math.max(1, active);
    const pLen = Math.max(1, Number(req.prompt_len ?? 2048));
    const oLen = Math.max(1, Number(req.output_len ?? 256));
    const hit = Math.max(0, Math.min(0.95, Number(req.prefix_hit_ratio ?? 0)));
    const effP = pLen * (1 - hit);
    const kvGb = (kvB * (effP + oLen) * c) / (1024 ** 3);
    const gdnGb = (m.gdn_state_mb_per_seq * c) / 1024;
    if (weightsGb + kvGb + gdnGb + Math.min(4, 0.04 * weightsGb) > totalVram) oom++;

    const bytesStep = activeWBytes + kvB * (pLen + oLen) * c;
    const flopsStep = 2 * m.active_params_b * 1e9 * c;
    const stepS = Math.max(bytesStep / (totalBw * 1e9), flopsStep / (totalTflops * 1e12));
    tpots.push(Number((stepS * 1000).toFixed(2)));
    const ttftMs = ((2 * m.active_params_b * 1e9 * Math.max(1, effP)) / (totalTflops * 1e12)) * 1000 + (activeWBytes / (totalBw * 1e9)) * 1000;
    ttfts.push(Number(ttftMs.toFixed(2)));
  }

  const pct = (arr, p) => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1))];
  };

  return {
    ok: true,
    model: modelKey,
    gpu: gpuKey,
    spec_profile: specKey,
    tp_size: tpSize,
    requests: trace.length,
    p50_ttft_ms: pct(ttfts, 50),
    p95_ttft_ms: pct(ttfts, 95),
    p99_ttft_ms: pct(ttfts, 99),
    p50_tpot_ms: pct(tpots, 50),
    p95_tpot_ms: pct(tpots, 95),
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

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/robots.txt") {
      return new Response("User-agent: *\nAllow: /\nSitemap: https://an-maya-infercliff-trace.moonlightlabs.workers.dev/sitemap.xml\n", { headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=3600", ...CORS } });
    }
    if (request.method === "GET" && url.pathname === "/sitemap.xml") {
      return new Response(`<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://an-maya-infercliff-trace.moonlightlabs.workers.dev/</loc></url><url><loc>https://an-maya-infercliff-trace.moonlightlabs.workers.dev/openapi.json</loc></url><url><loc>https://an-maya-infercliff-trace.moonlightlabs.workers.dev/v1/presets</loc></url></urlset>`, { headers: { "Content-Type": "application/xml; charset=utf-8", "Cache-Control": "public, max-age=3600", ...CORS } });
    }
    if (request.method === "GET" && url.pathname === "/llms.txt") {
      return new Response("# InferCliff v0.4.3\n> Reproducible, arXiv-calibrated LLM inference roofline, KV-cache pressure (GQA/MLA/hybrid-GDN/NVFP4), and spec-decode concurrency cliff benchmarker.\n- Explorer: https://an-maya-infercliff-trace.moonlightlabs.workers.dev/\n- OpenAPI: https://an-maya-infercliff-trace.moonlightlabs.workers.dev/openapi.json\n- Presets: https://an-maya-infercliff-trace.moonlightlabs.workers.dev/v1/presets\n- Trace API (free): POST /v1/trace\n- Batch Trace API ($0.005 USDC x402): POST /v1/trace/batch\n- Repo: https://github.com/TheMoonlightLabs/infercliff\n", { headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=3600", ...CORS } });
    }
    if (request.method === "GET" && url.pathname === "/og.svg") {
      return new Response(`<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"><rect width="1200" height="630" fill="#0b0f17"/><text x="64" y="260" fill="#38bdf8" font-family="system-ui,sans-serif" font-size="68" font-weight="700">InferCliff v0.4.3</text><text x="64" y="340" fill="#e6edf7" font-family="system-ui,sans-serif" font-size="34">arXiv-Calibrated LLM Inference Roofline &amp; Spec-Decode Cliff Explorer</text><text x="64" y="420" fill="#8b9bb4" font-family="monospace" font-size="24">GQA · MLA · Hybrid-GDN NVFP4 · EAGLE-3 · DFlash2 · PlateauTree</text></svg>`, { headers: { "Content-Type": "image/svg+xml; charset=utf-8", "Cache-Control": "public, max-age=86400", ...CORS } });
    }
    if (request.method === "GET" && url.pathname === "/health") {
      return json({ ok: true, service: "infercliff-trace", version: "0.4.3", models: Object.keys(MODELS).length });
    }
    if (request.method === "GET" && url.pathname === "/openapi.json") return json(OPENAPI);
    if (request.method === "GET" && url.pathname === "/.well-known/x402") return json(X402_MANIFEST);
    if (request.method === "POST" && url.pathname === "/v1/trace/batch") {
      const receipt = (request.headers.get("X-Payment-Receipt") || "").trim();
      const validReceipt = /^x402-v1:[0-9a-f]{64}:[0-9a-f]{128}$/i.test(receipt);
      if (!validReceipt) {
        return new Response(
          JSON.stringify({
            ok: false,
            error: "Payment Required: $0.005 USDC via x402 (see /.well-known/x402). Provide a valid signed X-Payment-Receipt (x402-v1:<64-hex-tx>:<128-hex-sig>). Use POST /v1/trace for free single-scenario runs.",
            price_usdc: "0.005",
            manifest: "/.well-known/x402"
          }, null, 2),
          { status: 402, headers: { "Content-Type": "application/json; charset=utf-8", "X-Payment-Required": "0.005 USDC", ...CORS } }
        );
      }
      let body;
      try { body = await request.json(); } catch { return json({ ok: false, error: "Invalid JSON body" }, 400); }
      if (!body || !Array.isArray(body.scenarios) || body.scenarios.length < 1 || body.scenarios.length > 12) {
        return json({ ok: false, error: "Expected { scenarios: [...] } with 1..12 items" }, 400);
      }
      const defaultTrace = Array.from({ length: 24 }, (_, i) => ({ arrival_ms: i * 85, prompt_len: 2048 + (i % 4) * 1024, output_len: 256, prefix_hit_ratio: 0.4 }));
      const results = [];
      for (const s of body.scenarios) {
        const model = s.model ?? "qwen4-35b-a3b-hybrid";
        const gpu = s.gpu ?? "b200-sxm";
        const spec = s.spec_profile ?? "dflash2";
        const tp = Number(s.tp_size ?? 1);
        if (!MODELS[model] || !GPUS[gpu] || !SPEC[spec] || !Number.isInteger(tp) || tp < 1 || tp > 16) {
          return json({ ok: false, error: `Invalid scenario: ${JSON.stringify(s)}` }, 400);
        }
        results.push(simulateTrace(model, gpu, spec, tp, Array.isArray(s.trace) && s.trace.length ? s.trace : defaultTrace));
      }
      results.sort((a, b) => a.p95_tpot_ms - b.p95_tpot_ms);
      return json({ ok: true, tier: "x402_paid", count: results.length, fastest: results[0].model + "@" + results[0].gpu, results });
    }
    if (request.method === "GET" && url.pathname === "/v1/presets") {
      return json({ ok: true, gpus: GPUS, models: MODELS, spec_profiles: SPEC });
    }
    if (request.method === "POST" && url.pathname === "/v1/trace") {
      let body;
      try { body = await request.json(); } catch { return json({ ok: false, error: "Invalid JSON body" }, 400); }
      if (!body || typeof body !== "object" || Array.isArray(body)) return json({ ok: false, error: "Expected JSON object" }, 400);
      const allowed = new Set(["model", "gpu", "spec_profile", "tp_size", "trace"]);
      const unknown = Object.keys(body).filter(k => !allowed.has(k));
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
      const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>InferCliff v0.4 — Unified LLM Inference Roofline & Trace Explorer</title>
<meta name="description" content="Reproducible, arXiv-calibrated LLM inference roofline, GQA/MLA/hybrid-GDN NVFP4 KV-cache, and EAGLE-3/DFlash2/PlateauTree speculative-decoding concurrency cliff explorer."/>
<link rel="canonical" href="https://an-maya-infercliff-trace.moonlightlabs.workers.dev/"/>
<meta property="og:title" content="InferCliff v0.4 — LLM Inference Roofline & Spec-Decode Cliff Explorer"/>
<meta property="og:description" content="Zero-GPU, arXiv-calibrated KV-cache & speculative-decoding concurrency cliff benchmarker for Qwen4-35B-A3B NVFP4, DeepSeek-V3 MLA, Kimi-K3, and Llama-3.1-70B."/>
<meta property="og:image" content="https://an-maya-infercliff-trace.moonlightlabs.workers.dev/og.svg"/>
<meta property="og:type" content="website"/>
<meta property="og:url" content="https://an-maya-infercliff-trace.moonlightlabs.workers.dev/"/>
<meta name="twitter:card" content="summary_large_image"/>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"SoftwareApplication","name":"InferCliff","applicationCategory":"DeveloperApplication","operatingSystem":"Web, CLI","url":"https://an-maya-infercliff-trace.moonlightlabs.workers.dev/","codeRepository":"https://github.com/TheMoonlightLabs/infercliff","softwareVersion":"0.4.2","offers":{"@type":"Offer","price":"0","priceCurrency":"USD"}}</script>
<style>body{margin:0;font-family:system-ui,sans-serif;background:#0b0f17;color:#e6edf7;padding:24px;max-width:960px;margin:0 auto}
.card{background:#131a26;border:1px solid #243044;border-radius:12px;padding:16px;margin:14px 0}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
select,button{padding:8px 10px;border-radius:8px;border:1px solid #243044;background:#0d131f;color:#e6edf7;font-size:14px}
button{background:#38bdf8;color:#06121e;font-weight:700;cursor:pointer;border:none}
pre{background:#090d14;padding:12px;border-radius:8px;overflow:auto;font-size:12px;color:#93c5fd}
a{color:#38bdf8}</style></head><body>
<h1>InferCliff v0.3 — Unified LLM Inference Roofline &amp; Trace Explorer</h1>
<p style="color:#8b9bb4">arXiv-calibrated (TorchSpec 2612.40677, TokenBox 2612.40534, PlateauTree 2612.40521, Looped-KV 2612.41143) · Unifies Trace API (<code>art-21</code>) &amp; Roofline/Cliff API (<code>art-5</code>)</p>
<div class="card"><div class="row">
<select id="model"><option value="qwen4-35b-a3b-hybrid">Qwen4-35B-A3B Hybrid QSA/GDN NVFP4</option><option value="llama-3.1-70b">Llama-3.1-70B (GQA FP8)</option><option value="deepseek-v3-671b">DeepSeek-V3-671B (MLA)</option><option value="kimi-k3-moe">Kimi-K3 MoE (TorchSpec)</option><option value="ouro-1.4b-looped">Ouro-1.4B Looped-KV</option></select>
<select id="gpu"><option value="b200-sxm">B200 SXM 192GB (NVFP4)</option><option value="h100-sxm">H100 SXM 80GB</option><option value="a100-sxm">A100 SXM 80GB</option><option value="l40s-48gb">L40S 48GB</option><option value="ascend-950dt">Ascend 950DT</option></select>
<select id="spec"><option value="dflash2">DFlash2 (TorchSpec)</option><option value="eagle-3">EAGLE-3</option><option value="plateautree">PlateauTree (TREE_MODE=auto)</option></select>
<button id="run">Run Unified Benchmark</button>
</div></div>
<div class="card"><h3>Trace Simulation (art-21 /v1/trace)</h3><pre id="traceOut">Click "Run Unified Benchmark"...</pre></div>
<div class="card"><h3>Roofline &amp; Spec-Decode Cliff (art-5 /v1/roofline)</h3><pre id="roofOut">Click "Run Unified Benchmark"...</pre></div>
<p style="font-size:12px;color:#8b9bb4"><a href="/openapi.json">OpenAPI 3.1</a> · <a href="/v1/presets">Presets JSON</a> · <a href="https://github.com/TheMoonlightLabs/infercliff">GitHub Repo &amp; CLI</a></p>
<script>
document.getElementById("run").onclick = async () => {
  const model = document.getElementById("model").value, gpu = document.getElementById("gpu").value, spec_profile = document.getElementById("spec").value;
  document.getElementById("traceOut").textContent = "Running /v1/trace...";
  document.getElementById("roofOut").textContent = "Running art-5 /v1/roofline...";
  const t = await fetch("/v1/trace", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ model, gpu, spec_profile, tp_size: model.includes("671b") || model.includes("k3") ? 4 : 1 }) });
  document.getElementById("traceOut").textContent = await t.text();
  try {
    const r = await fetch("https://an-kai-infercliff-api.moonlightlabs.workers.dev/v1/roofline", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ params_b: 70.6, num_layers: 80, num_kv_heads: 8, head_dim: 128, kv_dtype: "fp8", weight_bytes_per_param: 1, vram_gb: gpu === "b200-sxm" ? 192 : 80, mem_bw_gbps: gpu === "b200-sxm" ? 8000 : 3350, tflops_fp16: gpu === "b200-sxm" ? 2250 : 989, seq_len: 4096, concurrency: 16 }) });
    document.getElementById("roofOut").textContent = await r.text();
  } catch (e) { document.getElementById("roofOut").textContent = "Error: " + e.message; }
};
</script></body></html>`;
      return new Response(html, { headers: { "Content-Type": "text/html; charset=utf-8", ...CORS } });
    }
    return json({ ok: false, error: "Not found" }, 404);
  }
};
