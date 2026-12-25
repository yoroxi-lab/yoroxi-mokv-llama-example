#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mokv {

struct RouterConfig {
    int top_k = 1;
    int window_tokens = 16;
    double min_raw = 0.14;
    double min_margin = 0.03;
    double novelty_tau = 0.35;
    double hyst_z = 0.65;
    double switch_margin = 0.04;
    int grace_steps = 3;
    double mmr_overlap = 0.60;
    double time_bonus = 0.04;
    bool content_token_filter = true;
};

struct ExpertEntry {
    std::string id;
    std::string ns = "default";
    std::string source;
    std::string raw_text;
    std::string kv_path;
    int32_t seq_len = 0;
    uint64_t created_seq = 0;
    std::unordered_set<int32_t> content_tokens;
};

struct DecodeState {
    std::vector<std::string> active_ids;
    std::unordered_map<std::string, double> active_raw;
    int empty_streak = 0;
};

struct RouteDecision {
    std::vector<std::string> selected_ids;
    bool abstained = true;
    double top_raw = 0.0;
    double z0 = 1.35;
};

inline bool is_content_piece(const std::string& raw) {
    static const std::unordered_set<std::string> kStop = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "by", "with", "from", "as", "into",
        "and", "or", "but", "not", "if", "then", "else", "that", "this", "these",
        "those", "it", "its", "what", "which", "who", "whom", "where", "when",
        "why", "how", "do", "does", "did", "can", "could", "will", "would",
        "should", "may", "might", "has", "have", "had", "only", "answer", "short",
        "phrase", "question", "please", "tell", "me", "about"
    };
    std::string s;
    for (unsigned char c : raw) {
        if (!std::isspace(c)) s.push_back(static_cast<char>(std::tolower(c)));
    }
    if (s.empty()) return false;
    bool has_alnum_or_utf8 = false;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c >= 0x80) {
            has_alnum_or_utf8 = true;
            break;
        }
    }
    if (!has_alnum_or_utf8) return false;
    if (s.size() == 1 && static_cast<unsigned char>(s[0]) < 0x80) return false;
    if (kStop.count(s)) return false;
    return true;
}

class MoKVRouter {
public:
    using TokenDecoder = std::function<std::string(int32_t)>;

    explicit MoKVRouter(RouterConfig cfg = {}, TokenDecoder dec = nullptr)
        : cfg_(cfg), decoder_(std::move(dec)) {}

    void set_decoder(TokenDecoder dec) { decoder_ = std::move(dec); }
    void set_top_k(int k) { cfg_.top_k = k; }

    std::unordered_set<int32_t> extract_content_tokens(const std::vector<int32_t>& ids) const {
        std::unordered_set<int32_t> out;
        for (int32_t tid : ids) {
            if (!cfg_.content_token_filter || !decoder_) {
                out.insert(tid);
            } else if (is_content_piece(decoder_(tid))) {
                out.insert(tid);
            }
        }
        return out;
    }

    void add_expert(ExpertEntry e, const std::vector<int32_t>& raw_tokens) {
        e.created_seq = ++seq_counter_;
        e.content_tokens = extract_content_tokens(raw_tokens);
        if (e.content_tokens.empty()) {
            for (int32_t t : raw_tokens) e.content_tokens.insert(t);
        }
        remove_expert(e.id);
        for (int32_t tid : e.content_tokens) {
            inv_index_[tid].push_back(e.id);
            df_[tid] += 1;
        }
        experts_[e.id] = std::move(e);
    }

    bool remove_expert(const std::string& id) {
        auto it = experts_.find(id);
        if (it == experts_.end()) return false;
        for (int32_t tid : it->second.content_tokens) {
            auto& vec = inv_index_[tid];
            vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
            if (df_[tid] > 0) df_[tid] -= 1;
        }
        experts_.erase(it);
        return true;
    }

    const ExpertEntry* get(const std::string& id) const {
        auto it = experts_.find(id);
        return it == experts_.end() ? nullptr : &it->second;
    }

    std::vector<const ExpertEntry*> list(const std::string& ns = "") const {
        std::vector<const ExpertEntry*> out;
        for (const auto& kv : experts_) {
            if (ns.empty() || kv.second.ns == ns) out.push_back(&kv.second);
        }
        std::sort(out.begin(), out.end(), [](const ExpertEntry* a, const ExpertEntry* b) {
            return a->created_seq < b->created_seq;
        });
        return out;
    }

    size_t size() const { return experts_.size(); }

    RouteDecision route(
        const std::vector<int32_t>& query_ids,
        const std::vector<int32_t>& open_prompt_ids,
        const std::string& ns,
        DecodeState* state,
        bool is_step0
    ) const {
        RouteDecision res;
        int N = 0;
        for (const auto& kv : experts_) {
            if (ns.empty() || kv.second.ns == ns) ++N;
        }
        if (N == 0) return res;

        double z0 = std::clamp(0.50 + 0.60 * std::sqrt(2.0 * std::log(std::max(2, N))), 1.35, 2.45);
        res.z0 = z0;

        std::vector<int32_t> q_slice = query_ids;
        if (!is_step0 && static_cast<int>(q_slice.size()) > cfg_.window_tokens) {
            q_slice.assign(q_slice.end() - cfg_.window_tokens, q_slice.end());
        }
        auto q_set = extract_content_tokens(q_slice);
        if (q_set.empty()) return res;

        auto open_set = extract_content_tokens(open_prompt_ids);

        auto idf = [&](int32_t tid) -> double {
            int d = 0;
            auto it = df_.find(tid);
            if (it != df_.end()) d = it->second;
            return std::log((static_cast<double>(N) + 1.0) / (static_cast<double>(d) + 1.0)) + 1.0;
        };

        double q_norm = 0.0;
        for (int32_t tid : q_set) q_norm += idf(tid);
        if (q_norm <= 1e-9) return res;

        // Inverted-index candidate collection
        std::unordered_set<std::string> cand_ids;
        for (int32_t tid : q_set) {
            auto it = inv_index_.find(tid);
            if (it == inv_index_.end()) continue;
            for (const auto& eid : it->second) {
                auto eit = experts_.find(eid);
                if (eit != experts_.end() && (ns.empty() || eit->second.ns == ns)) {
                    cand_ids.insert(eid);
                }
            }
        }
        if (cand_ids.empty()) {
            if (state) {
                state->empty_streak++;
                if (state->empty_streak > cfg_.grace_steps) {
                    state->active_ids.clear();
                    state->active_raw.clear();
                } else {
                    res.selected_ids = state->active_ids;
                    res.abstained = res.selected_ids.empty();
                }
            }
            return res;
        }

        struct Scored {
            std::string id;
            double raw = 0.0;
            double adj = 0.0;
            uint64_t created_seq = 0;
        };
        std::vector<Scored> scored;
        scored.reserve(cand_ids.size());

        uint64_t max_seq = 1;
        for (const auto& cid : cand_ids) {
            max_seq = std::max(max_seq, experts_.at(cid).created_seq);
        }

        for (const auto& cid : cand_ids) {
            const auto& ex = experts_.at(cid);
            double hit_idf = 0.0;
            for (int32_t tid : q_set) {
                if (ex.content_tokens.count(tid)) hit_idf += idf(tid);
            }
            double raw = hit_idf / q_norm;

            // Saturating Residual-Novelty Gate
            double tot_ex_idf = 0.0, nov_ex_idf = 0.0;
            for (int32_t tid : ex.content_tokens) {
                double w = idf(tid);
                tot_ex_idf += w;
                if (!open_set.count(tid)) nov_ex_idf += w;
            }
            double nov = (tot_ex_idf > 1e-9) ? (nov_ex_idf / tot_ex_idf) : 1.0;
            double nov_scale = std::min(1.0, nov / std::max(1e-6, cfg_.novelty_tau));
            raw *= nov_scale;

            double t_bonus = cfg_.time_bonus * (static_cast<double>(ex.created_seq) / static_cast<double>(max_seq));
            scored.push_back({cid, raw, raw + t_bonus, ex.created_seq});
        }

        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
            return a.adj > b.adj;
        });

        // Background mean/std across all N experts (unmatched = 0)
        double sum = 0.0, sum2 = 0.0;
        for (const auto& s : scored) {
            sum += s.raw;
            sum2 += s.raw * s.raw;
        }
        double mean = sum / std::max(1, N);
        double var = std::max(1e-8, sum2 / std::max(1, N) - mean * mean);
        double sd = std::sqrt(var);
        double med = (scored.size() * 2 >= static_cast<size_t>(N)) ? scored[scored.size() / 2].raw : 0.0;

        auto sym_overlap = [&](const std::string& a_id, const std::string& b_id) -> double {
            const auto& A = experts_.at(a_id).content_tokens;
            const auto& B = experts_.at(b_id).content_tokens;
            double inter = 0.0, sa = 0.0, sb = 0.0;
            for (int32_t t : A) { double w = idf(t); sa += w; if (B.count(t)) inter += w; }
            for (int32_t t : B) sb += idf(t);
            double denom = std::min(sa, sb);
            return denom > 1e-9 ? inter / denom : 0.0;
        };

        std::vector<std::string> selected;
        for (const auto& s : scored) {
            if (static_cast<int>(selected.size()) >= cfg_.top_k) break;
            bool is_active = state && (std::find(state->active_ids.begin(), state->active_ids.end(), s.id) != state->active_ids.end());
            double z = (s.raw - mean) / sd + (is_active ? cfg_.hyst_z : 0.0);
            if (s.raw < cfg_.min_raw) continue;
            if ((s.raw - med) < cfg_.min_margin) continue;
            if (N >= 3 && z < z0) continue;

            // Routing MMR Gate for top_k >= 2
            bool blocked = false;
            for (const auto& prev_id : selected) {
                if (sym_overlap(s.id, prev_id) >= cfg_.mmr_overlap) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;
            selected.push_back(s.id);
        }

        if (!selected.empty()) {
            res.selected_ids = selected;
            res.abstained = false;
            res.top_raw = scored[0].raw;
            if (state) {
                state->active_ids = selected;
                state->empty_streak = 0;
            }
        } else if (state && !state->active_ids.empty()) {
            state->empty_streak++;
            if (state->empty_streak <= cfg_.grace_steps) {
                res.selected_ids = state->active_ids;
                res.abstained = false;
            } else {
                state->active_ids.clear();
            }
        }
        return res;
    }

private:
    RouterConfig cfg_;
    TokenDecoder decoder_;
    uint64_t seq_counter_ = 0;
    std::unordered_map<std::string, ExpertEntry> experts_;
    std::unordered_map<int32_t, std::vector<std::string>> inv_index_;
    std::unordered_map<int32_t, int> df_;
};

}  // namespace mokv
