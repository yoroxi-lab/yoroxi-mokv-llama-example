#pragma once

#include "llama.h"
#include "mokv_router.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mokv {

struct GenerateResult {
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double mount_ms = 0.0;
    double decode_ms = 0.0;
    std::vector<std::string> used_experts;
};

class MoKVLlamaEngine {
public:
    MoKVLlamaEngine(
        const std::string& model_path,
        const std::string& store_dir,
        int n_ctx = 4096,
        int n_gpu_layers = 99,
        RouterConfig rcfg = {},
        int kv_capacity = 1024
    ) : store_dir_(store_dir), router_(rcfg), kv_capacity_(kv_capacity) {
        std::filesystem::create_directories(store_dir_);
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model_) throw std::runtime_error("Failed to load GGUF model: " + model_path);
        vocab_ = llama_model_get_vocab(model_);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = n_ctx;
        cparams.n_batch = 2048;
        cparams.n_seq_max = 4;  // seq 0 = active prompt/decode, seq 1 = remember, seq 2 = expert mount staging
        cparams.kv_unified = true;  // unified KV buffer required for zero-copy llama_memory_seq_cp()
        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) throw std::runtime_error("Failed to initialize llama_context");

        router_.set_decoder([this](int32_t tid) { return token_to_piece(tid); });
    }

    ~MoKVLlamaEngine() {
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
        llama_backend_free();
    }

    std::vector<llama_token> tokenize(const std::string& text, bool add_bos) const {
        int n = -llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_bos, true);
        if (n <= 0) return {};
        std::vector<llama_token> toks(static_cast<size_t>(n));
        int got = llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n, add_bos, true);
        if (got < 0) return {};
        toks.resize(static_cast<size_t>(got));
        return toks;
    }

    std::string token_to_piece(llama_token tok) const {
        char buf[128];
        int n = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, true);
        if (n <= 0) return "";
        return std::string(buf, static_cast<size_t>(n));
    }

    // Encode text into a standalone quantized KV snapshot on disk (.mokv_kv) via seq_id=1.
    // Encodes with BOS + turn header for proper attention sinks, then strips header before saving.
    std::string remember(const std::string& text, const std::string& source = "", const std::string& ns = "default") {
        auto hdr_toks = tokenize("User: ", true);
        std::string wrapped = "[Memory] " + text + "\n";
        auto body_toks = tokenize(wrapped, false);
        if (body_toks.empty()) return "";

        std::vector<llama_token> full_toks = hdr_toks;
        full_toks.insert(full_toks.end(), body_toks.begin(), body_toks.end());
        int h_len = static_cast<int>(hdr_toks.size());

        llama_memory_t mem = llama_get_memory(ctx_);
        llama_memory_seq_rm(mem, 1, -1, -1);

        llama_batch batch = llama_batch_init(static_cast<int32_t>(full_toks.size()), 0, 1);
        for (size_t i = 0; i < full_toks.size(); ++i) {
            batch.token[i] = full_toks[i];
            batch.pos[i] = static_cast<llama_pos>(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 1;
            batch.logits[i] = 0;
        }
        batch.n_tokens = static_cast<int32_t>(full_toks.size());
        if (llama_decode(ctx_, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed during remember()");
        }
        llama_batch_free(batch);

        // Strip BOS/header prefix [0..h_len-1] and shift body to [0..body_len-1]
        if (h_len > 0) {
            llama_memory_seq_rm(mem, 1, 0, h_len);
            llama_memory_seq_add(mem, 1, h_len, -1, -h_len);
        }

        std::string id = "m_" + std::to_string(++id_counter_);
        std::string kv_path = (std::filesystem::path(store_dir_) / (id + ".mokv_kv")).string();
        size_t written = llama_state_seq_save_file(ctx_, kv_path.c_str(), 1, body_toks.data(), body_toks.size());
        llama_memory_seq_rm(mem, 1, -1, -1);
        if (written == 0) throw std::runtime_error("llama_state_seq_save_file failed");

        ExpertEntry entry;
        entry.id = id;
        entry.ns = ns;
        entry.source = source;
        entry.raw_text = text;
        entry.kv_path = kv_path;
        entry.seq_len = static_cast<int32_t>(body_toks.size());
        router_.add_expert(std::move(entry), body_toks);
        return id;
    }

    // O(L) Block Prefill: split arbitrarily long document into fixed-size blocks (<=256 tokens)
    // and encode each independently in O(1) peak VRAM.
    std::vector<std::string> block_prefill_text(
        const std::string& full_text,
        int block_tokens = 256,
        const std::string& source = "doc",
        const std::string& ns = "default"
    ) {
        auto all_toks = tokenize(full_text, false);
        std::vector<std::string> ids;
        for (size_t off = 0; off < all_toks.size(); off += static_cast<size_t>(block_tokens)) {
            size_t end = std::min(all_toks.size(), off + static_cast<size_t>(block_tokens));
            std::string chunk;
            for (size_t i = off; i < end; ++i) chunk += token_to_piece(all_toks[i]);
            ids.push_back(remember(chunk, source + "_blk" + std::to_string(ids.size()), ns));
        }
        return ids;
    }

    bool forget(const std::string& id) {
        const ExpertEntry* e = router_.get(id);
        if (!e) return false;
        std::error_code ec;
        std::filesystem::remove(e->kv_path, ec);
        return router_.remove_expert(id);
    }

    const MoKVRouter& router() const { return router_; }

    void set_kv_capacity(int cap) { kv_capacity_ = cap; }
    void set_top_k(int k) { router_.set_top_k(k); }

    // Prefill-immutable generation: prompt prefix [0..L1-1] is prefilled ONCE into seq 0,
    // and MoKV dynamically mounts shifted .mokv_kv experts at [L1..L1+mem_len-1] during decode.
    // If forced_expert_ids is non-empty, mounts those exact IDs (for retriever-agnostic Dense+MoKV evals).
    GenerateResult generate(
        const std::string& user_prompt,
        int max_tokens = 48,
        bool mokv_on = true,
        const std::string& ns = "default",
        const std::vector<std::string>& forced_expert_ids = {}
    ) {
        using clk = std::chrono::steady_clock;
        GenerateResult res;

        std::string prefix_str = "User: ";
        std::string suffix_str = user_prompt + "\nAssistant:";
        auto prefix_toks = tokenize(prefix_str, true);
        auto suffix_toks = tokenize(suffix_str, false);
        std::vector<llama_token> prompt_toks = prefix_toks;
        prompt_toks.insert(prompt_toks.end(), suffix_toks.begin(), suffix_toks.end());
        auto query_toks = tokenize(user_prompt, false);
        res.prompt_tokens = static_cast<int>(prompt_toks.size());
        if (prefix_toks.empty() || suffix_toks.empty()) return res;

        // Turn-interior split: immutable prefix [0..L1-1] stays 100% untouched;
        // .mokv experts mount cleanly before the user question [L1..L1+mem_len-1].
        int L1 = static_cast<int>(prefix_toks.size());
        llama_memory_t mem = llama_get_memory(ctx_);
        llama_memory_seq_rm(mem, 0, -1, -1);
        llama_memory_seq_rm(mem, 2, -1, -1);

        // 1) Unmodified Prefill of immutable prefix [0..L1-1]
        auto t_pre0 = clk::now();
        {
            llama_batch batch = llama_batch_init(L1, 0, 1);
            for (int i = 0; i < L1; ++i) {
                batch.token[i] = prompt_toks[static_cast<size_t>(i)];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 0;
            }
            batch.n_tokens = L1;
            if (llama_decode(ctx_, batch) != 0) {
                llama_batch_free(batch);
                throw std::runtime_error("Prefill llama_decode failed");
            }
            llama_batch_free(batch);
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(clk::now() - t_pre0).count();

        DecodeState dstate;
        std::vector<std::string> active_ids;
        bool mounted_once = false;
        int mem_len = 0;
        std::vector<llama_token> generated;
        std::vector<llama_token> rolling = query_toks;
        std::vector<llama_token> scratch_toks(2048);

        auto mount_and_eval_tail = [&](const std::vector<std::string>& new_ids) {
            auto t_m0 = clk::now();
            // Keep immutable prompt prefix [0..L1-1] 100% untouched; clear only [L1..-1]
            llama_memory_seq_rm(mem, 0, L1, -1);
            mem_len = 0;

            for (const auto& eid : new_ids) {
                if (mem_len >= kv_capacity_) break;
                const ExpertEntry* ex = router_.get(eid);
                if (!ex) continue;
                llama_memory_seq_rm(mem, 2, -1, -1);
                size_t n_loaded_toks = 0;
                size_t bytes = llama_state_seq_load_file(
                    ctx_, ex->kv_path.c_str(), 2,
                    scratch_toks.data(), scratch_toks.size(), &n_loaded_toks
                );
                if (bytes == 0 || n_loaded_toks == 0) continue;
                int avail = kv_capacity_ - mem_len;
                int take = std::min(static_cast<int>(n_loaded_toks), avail);
                if (take < static_cast<int>(n_loaded_toks)) {
                    llama_memory_seq_rm(mem, 2, take, -1);
                }
                int shift_delta = L1 + mem_len;
                // Native llama.cpp orthogonal RoPE shift R(p + delta) = R(delta) R(p)
                llama_memory_seq_add(mem, 2, 0, -1, shift_delta);
                // Zero-copy mount into seq 0
                llama_memory_seq_cp(mem, 2, 0, shift_delta, shift_delta + take);
                llama_memory_seq_rm(mem, 2, -1, -1);
                mem_len += take;
            }
            res.mount_ms += std::chrono::duration<double, std::milli>(clk::now() - t_m0).count();

            // Evaluate suffix tokens + any already-generated tokens at [L1 + mem_len ..]
            std::vector<llama_token> tail = suffix_toks;
            tail.insert(tail.end(), generated.begin(), generated.end());
            llama_batch batch = llama_batch_init(static_cast<int32_t>(tail.size()), 0, 1);
            for (size_t i = 0; i < tail.size(); ++i) {
                batch.token[i] = tail[i];
                batch.pos[i] = L1 + mem_len + static_cast<llama_pos>(i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i + 1 == tail.size()) ? 1 : 0;
            }
            batch.n_tokens = static_cast<int32_t>(tail.size());
            if (llama_decode(ctx_, batch) != 0) {
                llama_batch_free(batch);
                throw std::runtime_error("Tail llama_decode failed");
            }
            llama_batch_free(batch);
        };

        auto t_dec0 = clk::now();
        const int n_vocab = llama_vocab_n_tokens(vocab_);
        for (int step = 0; step < max_tokens; ++step) {
            std::vector<std::string> new_ids;
            if (!forced_expert_ids.empty()) {
                new_ids = forced_expert_ids;
                res.used_experts = forced_expert_ids;
            } else if (mokv_on && router_.size() > 0) {
                auto dec = router_.route(
                    step == 0 ? query_toks : rolling,
                    prompt_toks, ns, &dstate, step == 0
                );
                new_ids = dec.selected_ids;
                for (const auto& id : new_ids) {
                    if (std::find(res.used_experts.begin(), res.used_experts.end(), id) == res.used_experts.end()) {
                        res.used_experts.push_back(id);
                    }
                }
            }

            if (!mounted_once || new_ids != active_ids) {
                active_ids = new_ids;
                mounted_once = true;
                mount_and_eval_tail(active_ids);
            }

            const float* logits = llama_get_logits_ith(ctx_, -1);
            llama_token best_tok = 0;
            float best_val = logits[0];
            for (int v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_tok = v;
                }
            }

            if (llama_vocab_is_eog(vocab_, best_tok)) break;
            std::string piece = token_to_piece(best_tok);
            if (piece.find("\nUser:") != std::string::npos) break;
            res.text += piece;
            generated.push_back(best_tok);
            rolling.push_back(best_tok);
            res.completion_tokens++;

            if (step + 1 < max_tokens) {
                llama_batch batch = llama_batch_init(1, 0, 1);
                batch.token[0] = best_tok;
                batch.pos[0] = L1 + mem_len + static_cast<llama_pos>(suffix_toks.size() + generated.size() - 1);
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 1;
                batch.n_tokens = 1;
                if (llama_decode(ctx_, batch) != 0) {
                    llama_batch_free(batch);
                    throw std::runtime_error("Step llama_decode failed");
                }
                llama_batch_free(batch);
            }
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - t_dec0).count();
        return res;
    }

private:
    std::string store_dir_;
    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    llama_context* ctx_ = nullptr;
    MoKVRouter router_;
    int kv_capacity_ = 1024;
    uint64_t id_counter_ = 0;
};

}  // namespace mokv
