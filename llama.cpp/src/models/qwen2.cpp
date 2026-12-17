#include "models.h"

#include <cstdlib>
#ifdef LLAMA_CONFLUX_RUNTIME
#include "integration/runtime.h"
#endif

void llama_model_qwen2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_5B : LLM_TYPE_1B; break;
        case 28: type = hparams.n_embd == 1536 ? LLM_TYPE_1_5B : LLM_TYPE_7B; break;
        case 32: type = LLM_TYPE_7B; break;
        case 36: type = LLM_TYPE_3B; break;
        case 40: type = hparams.n_head() == 20 ? LLM_TYPE_4B : LLM_TYPE_13B; break;
        case 48: type = LLM_TYPE_14B; break;
        case 64: type = LLM_TYPE_32B; break;
        case 80: type = LLM_TYPE_70B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    output_b    = create_tensor(tn(LLM_TENSOR_OUTPUT,      "bias"),   {n_vocab}, TENSOR_NOT_REQUIRED);

    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

bool llama_model_qwen2::load_tensors(llama_model_loader & ml) {
    const char * setting = std::getenv("LLAMA_CONFLUX_FFN");
    const bool full = setting && std::string(setting) == "full-guided";
    auto load = [&] {
#ifdef LLAMA_CONFLUX_RUNTIME
        if (full) {
            params.n_gpu_layers = -1;
            struct restore {
                llama_model_loader & ml;
                const llama_model_tensor_buft_override * original;
                ~restore() { ml.tensor_buft_overrides = original; }
            } overrides{ml, ml.tensor_buft_overrides};
            auto * gpu = ggml_backend_dev_by_name("CUDA0");
            auto * host = gpu ? ggml_backend_dev_host_buffer_type(gpu) : nullptr;
            if (!host) throw std::runtime_error("full-guided requires CUDA host weights");
            std::vector<llama_model_tensor_buft_override> placement{
                {R"(^blk\.[0-9]+\.ffn_(up|gate|down)\.weight$)", host},
                {R"(^token_embd\.weight$)", ggml_backend_dev_buffer_type(gpu)},
            };
            for (auto * p = overrides.original; p && p->pattern; ++p) placement.push_back(*p);
            placement.push_back({nullptr, nullptr});
            ml.tensor_buft_overrides = placement.data();
            return llama_model_base::load_tensors(ml);
        }
#endif
        return llama_model_base::load_tensors(ml);
    };
    if (!load()) {
        return false;
    }

    if (!setting || !*setting || std::string(setting) == "off" || ml.no_alloc) {
        return true;
    }
    if (!full) throw std::runtime_error("LLAMA_CONFLUX_FFN expects full-guided or off");
#ifdef LLAMA_CONFLUX_RUNTIME
    const int count = hparams.n_layer();
    if (devices.size() != 1 || devices[0].is_meta || !devices[0].dev ||
        std::string(ggml_backend_dev_name(devices[0].dev)) != "CUDA0" ||
        hparams.swiglu_clamp_shexp[0] > 1e-6f) {
        throw std::runtime_error("Conflux requires one CUDA0 device and ordinary SwiGLU");
    }
    std::vector<conflux_weights> weights(count);
    for (int i = 0; i < count; ++i) {
        const auto & layer = layers.at(i);
        if (hparams.swiglu_clamp_shexp[i] > 1e-6f) throw std::runtime_error("unsupported clamped FFN");
        weights[i] = {layer.ffn_up, layer.ffn_gate, layer.ffn_down};
        for (const auto * w : {layer.ffn_up, layer.ffn_gate, layer.ffn_down}) {
            if (!w || !w->data || !w->buffer ||
                (ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cpu_buffer_type() &&
                 ggml_backend_buffer_get_type(w->buffer) != ggml_backend_dev_host_buffer_type(devices[0].dev) &&
                 std::string(ggml_backend_buffer_name(w->buffer)) != "CPU_Mapped")) {
                throw std::runtime_error("Conflux requires canonical host FFN weights");
            }
        }
    }
    conflux = conflux_ffn_open(weights.data(), count, setting);
    if (conflux_ffn_uses_rows(conflux.get())) {
        auto reg = ggml_backend_dev_backend_reg(devices[0].dev);
        auto install = reinterpret_cast<conflux_register_rows>(ggml_backend_reg_get_proc_address(reg, "conflux_register_rows"));
        if (!install) throw std::runtime_error("Conflux row delivery requires the matching CUDA backend");
        install(conflux_ffn_row_ops());
    }
    conflux_layers = count;
    LLAMA_LOG_INFO("Conflux FFN: %d layer(s), %s\n", count, setting);
    return true;
#else
    throw std::runtime_error("full-guided requires LLAMA_CONFLUX_FULL");
#endif
}

std::unique_ptr<llm_graph_context> llama_model_qwen2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen2::graph::graph(const llama_model_qwen2 & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

#ifdef LLAMA_CONFLUX_RUNTIME
        if (il < model.conflux_layers && model.conflux && sched && backend_cpu && loras->empty()) {
            const bool rows = ggml_nrows(cur) == 1 && conflux_ffn_uses_rows(model.conflux.get());
            ggml_backend_t target = backend_cpu;
            if (rows) {
                auto dev = model.dev_layer(il);
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                    auto backend = ggml_backend_sched_get_backend(sched, i);
                    if (ggml_backend_get_device(backend) == dev) target = backend;
                }
            }
            auto op = rows ? conflux_ffn_row_ops()->host : conflux_ffn_compute;
            cur = ggml_map_custom1(ctx0, ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur),
                                   op, 1, conflux_ffn_layer(model.conflux.get(), il));
            ggml_backend_sched_set_tensor_backend(sched, cur, target);
        } else
#endif
        {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);

    if (model.output_b != nullptr) {
        cur = ggml_add(ctx0, cur, model.output_b);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
