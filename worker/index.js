const KV_BYTES = { fp16: 2.0, bf16: 2.0, fp8: 1.0, nvfp4: 0.5 };

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

function isPosNum(v) {
  return typeof v === "number" && Number.isFinite(v) && v > 0;
}

const ALLOWED_ROOFLINE_KEYS = new Set([
  "params_b", "num_layers", "num_kv_heads", "head_dim", "kv_dtype",
  "weight_bytes_per_param", "vision_tokens_per_req", "vram_gb",
  "mem_bw_gbps", "tflops_fp16", "seq_len", "concurrency",
]);
const ALLOWED_SPEC_KEYS = new Set([
  ...ALLOWED_ROOFLINE_KEYS, "alpha", "draft_k", "draft_overhead_ratio", "concurrencies",
]);

function checkAllowedKeys(body, allowed) {
  const unknown = Object.keys(body).filter((k) => !allowed.has(k));
  if (unknown.length > 0) {
    throw new Error(`Unknown field(s): ${unknown.join(", ")}`);
  }
}

function computeRoofline(body, skipKeyCheck = false) {
  if (!skipKeyCheck) checkAllowedKeys(body, ALLOWED_ROOFLINE_KEYS);
  const paramsB = body.params_b ?? 70;
  const numLayers = body.num_layers ?? 80;
  const numKvHeads = body.num_kv_heads ?? 8;
  const headDim = body.head_dim ?? 128;
  const kvDtype = body.kv_dtype ?? "fp8";
  const weightBytes = body.weight_bytes_per_param ?? 1.0;
  const visionTokens = body.vision_tokens_per_req ?? 0;

  const vramGb = body.vram_gb ?? 80;
  const memBwGbps = body.mem_bw_gbps ?? 3350;
  const tflops = body.tflops_fp16 ?? 989;
  const seqLen = body.seq_len ?? 4096;
  const concurrency = body.concurrency ?? 1;

  if (!isPosNum(paramsB) || !isPosNum(numLayers) || !isPosNum(numKvHeads) || !isPosNum(headDim)) {
    throw new Error("Model dimensions must be positive finite numbers");
  }
  if (!Object.prototype.hasOwnProperty.call(KV_BYTES, kvDtype)) {
    throw new Error(`Unsupported kv_dtype '${kvDtype}'`);
  }
  if (!isPosNum(weightBytes) || typeof visionTokens !== "number" || !Number.isFinite(visionTokens) || visionTokens < 0) {
    throw new Error("Invalid weight_bytes_per_param or vision_tokens_per_req");
  }
  if (!isPosNum(vramGb) || !isPosNum(memBwGbps) || !isPosNum(tflops) || !isPosNum(seqLen) || !isPosNum(concurrency)) {
    throw new Error("Hardware specs, seq_len, and concurrency must be positive finite numbers");
  }

  const weightsBytes = paramsB * 1e9 * weightBytes;
  const weightsGb = weightsBytes / (1024.0 ** 3);
  const kvBytes = KV_BYTES[kvDtype];
  const kvPerTokenBytes = 2.0 * numLayers * numKvHeads * headDim * kvBytes;
  const kvPerTokenKb = kvPerTokenBytes / 1024.0;

  const effectiveTokens = seqLen + visionTokens;
  const kvTotalGb = (kvPerTokenBytes * effectiveTokens * concurrency) / (1024.0 ** 3);
  const totalVramGb = weightsGb + kvTotalGb;
  const fitsInVram = totalVramGb <= vramGb;

  const availableKvGb = Math.max(0.0, vramGb - weightsGb);
  const kvPerReqGb = (kvPerTokenBytes * effectiveTokens) / (1024.0 ** 3);
  const maxConcurrency = kvPerReqGb > 0 ? Math.floor(availableKvGb / kvPerReqGb) : 0;

  const ridgePoint = (tflops * 1e12) / (memBwGbps * 1e9);
  const flopsPerStep = 2.0 * (paramsB * 1e9) * concurrency;
  const bytesPerStep = weightsBytes + (kvPerTokenBytes * effectiveTokens * concurrency);
  const arithmeticIntensity = flopsPerStep / bytesPerStep;

  let bottleneck = "memory_bandwidth";
  let stepTimeS = bytesPerStep / (memBwGbps * 1e9);
  if (arithmeticIntensity >= ridgePoint) {
    bottleneck = "compute";
    stepTimeS = flopsPerStep / (tflops * 1e12);
  }
  const estimatedTokS = stepTimeS > 0 ? concurrency / stepTimeS : 0.0;

  return {
    weights_gb: Math.round(weightsGb * 1000) / 1000,
    kv_per_token_kb: Math.round(kvPerTokenKb * 1000) / 1000,
    kv_total_gb: Math.round(kvTotalGb * 1000) / 1000,
    total_vram_gb: Math.round(totalVramGb * 1000) / 1000,
    fits_in_vram: fitsInVram,
    max_concurrency: maxConcurrency,
    ridge_point_flops_per_byte: Math.round(ridgePoint * 100) / 100,
    arithmetic_intensity: Math.round(arithmeticIntensity * 100) / 100,
    bottleneck,
    estimated_tok_s: Math.round(estimatedTokS * 100) / 100,
  };
}

function computeSpecDecodeCliff(body) {
  checkAllowedKeys(body, ALLOWED_SPEC_KEYS);
  const alpha = body.alpha ?? 0.75;
  const draftK = body.draft_k ?? 4;
  const draftOverhead = body.draft_overhead_ratio ?? 0.12;
  const concurrencies = Array.isArray(body.concurrencies) ? body.concurrencies.slice(0, 16) : [1, 2, 4, 8, 16, 32, 64];

  if (typeof alpha !== "number" || !Number.isFinite(alpha) || alpha <= 0 || alpha > 1) {
    throw new Error("alpha must be in (0, 1]");
  }
  if (!isPosNum(draftK) || typeof draftOverhead !== "number" || !Number.isFinite(draftOverhead) || draftOverhead < 0) {
    throw new Error("Invalid draft_k or draft_overhead_ratio");
  }

  const meanAccepted = alpha === 1.0 ? draftK + 1 : (1.0 - alpha ** (draftK + 1)) / (1.0 - alpha);
  const points = [];
  let cliffConcurrency = null;

  for (const c of concurrencies) {
    const base = computeRoofline({ ...body, concurrency: c }, true);
    const verifyCost = 1.0 + (draftK * 0.08 * Math.min(c, 32)) / 4.0;
    const draftCost = draftK * draftOverhead;
    const specTokS = (base.estimated_tok_s * meanAccepted) / (verifyCost + draftCost);
    const speedup = base.estimated_tok_s > 0 ? specTokS / base.estimated_tok_s : 0.0;
    const isCliff = speedup < 1.0;
    if (isCliff && cliffConcurrency === null) cliffConcurrency = c;
    points.push({
      concurrency: c,
      baseline_tok_s: Math.round(base.estimated_tok_s * 100) / 100,
      spec_tok_s: Math.round(specTokS * 100) / 100,
      speedup: Math.round(speedup * 1000) / 1000,
      is_cliff: isCliff,
    });
  }

  return {
    mean_accepted_tokens: Math.round(meanAccepted * 1000) / 1000,
    cliff_concurrency: cliffConcurrency,
    points,
  };
}

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({ status: "ok", service: "infercliff-api", version: "0.1.0" });
    }
    if (request.method === "GET" && url.pathname === "/openapi.json") {
      const rooflineProps = {
        params_b: { type: "number", default: 70, description: "Model parameters in billions" },
        num_layers: { type: "integer", default: 80 },
        num_kv_heads: { type: "integer", default: 8 },
        head_dim: { type: "integer", default: 128 },
        kv_dtype: { type: "string", enum: ["fp16", "bf16", "fp8", "nvfp4"], default: "fp8" },
        weight_bytes_per_param: { type: "number", default: 1.0 },
        vision_tokens_per_req: { type: "integer", default: 0 },
        vram_gb: { type: "number", default: 80 },
        mem_bw_gbps: { type: "number", default: 3350 },
        tflops_fp16: { type: "number", default: 989 },
        seq_len: { type: "integer", default: 4096 },
        concurrency: { type: "integer", default: 1 },
      };
      return jsonResponse({
        openapi: "3.1.0",
        info: { title: "InferCliff API", version: "0.1.0" },
        paths: {
          "/health": { get: { summary: "Health check" } },
          "/v1/roofline": {
            post: {
              summary: "Compute LLM inference roofline & KV-cache VRAM",
              requestBody: {
                required: true,
                content: { "application/json": { schema: { type: "object", additionalProperties: false, properties: rooflineProps } } },
              },
            },
          },
          "/v1/spec-decode-cliff": {
            post: {
              summary: "Simulate speculative decoding concurrency cliff",
              requestBody: {
                required: true,
                content: {
                  "application/json": {
                    schema: {
                      type: "object",
                      additionalProperties: false,
                      properties: {
                        ...rooflineProps,
                        alpha: { type: "number", default: 0.75 },
                        draft_k: { type: "integer", default: 4 },
                        draft_overhead_ratio: { type: "number", default: 0.12 },
                        concurrencies: { type: "array", items: { type: "integer" } },
                      },
                    },
                  },
                },
              },
            },
          },
        },
      });
    }
    if (request.method === "POST" && url.pathname === "/v1/batch-sweep") {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: "Invalid JSON body" }, 400);
      }
      if (!body || typeof body !== "object" || !Array.isArray(body.configs) || body.configs.length === 0 || body.configs.length > 16) {
        return jsonResponse({ error: "configs must be a non-empty array of 1..16 roofline objects" }, 400);
      }
      try {
        const results = body.configs.map((cfg) => computeRoofline(cfg));
        return jsonResponse({ ok: true, count: results.length, results });
      } catch (err) {
        return jsonResponse({ ok: false, error: err.message }, 400);
      }
    }
    if (request.method === "POST" && (url.pathname === "/v1/roofline" || url.pathname === "/v1/spec-decode-cliff")) {
      const contentLength = Number(request.headers.get("content-length") || 0);
      if (contentLength > 32768) {
        return jsonResponse({ error: "Payload too large (max 32KB)" }, 413);
      }
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: "Invalid JSON body" }, 400);
      }
      if (!body || typeof body !== "object" || Array.isArray(body)) {
        return jsonResponse({ error: "JSON body must be an object" }, 400);
      }
      try {
        const result = url.pathname === "/v1/roofline" ? computeRoofline(body) : computeSpecDecodeCliff(body);
        return jsonResponse({ ok: true, result });
      } catch (err) {
        return jsonResponse({ ok: false, error: err.message }, 400);
      }
    }
    return jsonResponse({ error: "Not found" }, 404);
  },
};
