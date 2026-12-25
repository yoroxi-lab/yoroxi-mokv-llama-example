#include "mokv_llama.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static void run_benchmark(mokv::MoKVLlamaEngine& eng, const std::string& model_path, const std::string& out_json, int max_tokens) {
    struct FactQA {
        std::string fact;
        std::string q;
        std::string gold;
    };
    const std::vector<FactQA> kFacts = {
        {"Project Hyperion-9 uses a titanium-cobalt alloy with melting point 1842 Kelvin.", "What is the melting point of Project Hyperion-9's alloy? Answer concisely.", "1842"},
        {"Deep-sea probe Aurelia-7 discovered the rare mineral Veridite in trench sector 4.", "Which mineral did deep-sea probe Aurelia-7 discover? Answer concisely.", "veridite"},
        {"Observatory Lyra-44 recorded a phase drift of 14.72 milliseconds during calibration.", "What phase drift did Observatory Lyra-44 record? Answer concisely.", "14.72"},
        {"Reactor Solis-88 sustained peak plasma lock for 412 seconds under nominal load.", "How long did Reactor Solis-88 sustain peak plasma lock? Answer concisely.", "412"},
        {"Vessel Nautilus-77 recovered core sample Basalt-X99 from canyon ridge 9.", "Which core sample did Vessel Nautilus-77 recover? Answer concisely.", "basalt-x99"},
        {"Satellite Orion-12 transmits telemetry on carrier frequency 8412 MHz.", "What carrier frequency does Satellite Orion-12 transmit on? Answer concisely.", "8412"},
        {"Turbine Zephyr-61 operates at rated shaft speed 9450 RPM.", "What is the rated shaft speed of Turbine Zephyr-61? Answer concisely.", "9450"},
        {"Cryostat Boreal-33 maintains helium bath temperature at 1.85 Kelvin.", "What temperature does Cryostat Boreal-33 maintain? Answer concisely.", "1.85"},
        {"Gateway Helix-52 enforces a packet timeout of 3750 milliseconds.", "What packet timeout does Gateway Helix-52 enforce? Answer concisely.", "3750"},
        {"Spectrometer Nova-19 uses diffraction grating pitch 620 nanometers.", "What diffraction grating pitch does Spectrometer Nova-19 use? Answer concisely.", "620"},
        {"Submarine Triton-08 reached maximum crush depth rating of 6850 meters.", "What crush depth rating does Submarine Triton-08 have? Answer concisely.", "6850"},
        {"Compiler Kestrel-24 defaults to optimization level flag -O3-strict.", "What optimization flag does Compiler Kestrel-24 default to? Answer concisely.", "-o3-strict"},
        {"Sensor Matrix-71 samples barometric pressure at 2400 Hz.", "At what rate does Sensor Matrix-71 sample pressure? Answer concisely.", "2400"},
        {"Pipeline Cobalt-15 allocates a ring buffer capacity of 16384 frames.", "What ring buffer capacity does Pipeline Cobalt-15 allocate? Answer concisely.", "16384"},
        {"Beacon Polaris-90 emits optical pulse duration 85 nanoseconds.", "What optical pulse duration does Beacon Polaris-90 emit? Answer concisely.", "85"},
        {"Router Vesper-47 binds administrative diagnostics to port 48921.", "Which port does Router Vesper-47 bind diagnostics to? Answer concisely.", "48921"},
        {"Vault Obsidian-66 rotates master encryption keys every 72 hours.", "How often does Vault Obsidian-66 rotate master keys? Answer concisely.", "72"},
        {"Laser Prism-29 emits coherent beam wavelength 532.4 nanometers.", "What wavelength does Laser Prism-29 emit? Answer concisely.", "532.4"},
        {"Dockyard Atlas-38 has crane lifting capacity 425 metric tons.", "What is the crane lifting capacity of Dockyard Atlas-38? Answer concisely.", "425"},
        {"Relay Quasar-55 maintains uplink bandwidth ceiling 12.8 Gbps.", "What uplink bandwidth ceiling does Relay Quasar-55 maintain? Answer concisely.", "12.8"},
    };
    const std::vector<std::string> kUnrelated = {
        "What is the capital of France? Answer concisely.",
        "What is the chemical symbol for gold? Answer concisely.",
        "How many continents are there on Earth? Answer concisely.",
        "What is the boiling point of water in Celsius? Answer concisely.",
        "Who wrote the play Romeo and Juliet? Answer concisely.",
        "What planet is known as the Red Planet? Answer concisely.",
        "What is 15 multiplied by 4? Answer concisely.",
        "What gas do plants primarily absorb for photosynthesis? Answer concisely.",
        "Which ocean is the largest on Earth? Answer concisely.",
        "How many days are in a standard leap year? Answer concisely.",
    };

    auto t_enc0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kFacts.size(); ++i) {
        eng.remember(kFacts[i].fact, "fact_" + std::to_string(i), "bench");
    }
    double encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

    struct CondSummary {
        std::string name;
        int k_ok = 0;
        int fp = 0;
        double mean_ptok = 0.0;
        double mean_prefill_ms = 0.0;
        double mean_mount_ms = 0.0;
        double mean_tps = 0.0;
        double total_wall_ms = 0.0;
    };

    auto eval_cond = [&](const std::string& name, bool use_rag, bool use_mokv) -> CondSummary {
        CondSummary cs;
        cs.name = name;
        double sum_ptok = 0, sum_pre = 0, sum_mnt = 0, sum_dec_ms = 0;
        int sum_gen = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (const auto& f : kFacts) {
            std::string p = f.q;
            if (use_rag) {
                auto qtoks = eng.tokenize(f.q, false);
                auto dec = eng.router().route(qtoks, qtoks, "bench", nullptr, true);
                if (!dec.selected_ids.empty()) {
                    if (const auto* ex = eng.router().get(dec.selected_ids[0])) {
                        p = "Reference: " + ex->raw_text + "\n" + f.q;
                    }
                }
            }
            auto r = eng.generate(p, max_tokens, use_mokv, "bench");
            if (to_lower_copy(r.text).find(f.gold) != std::string::npos) cs.k_ok++;
            sum_ptok += r.prompt_tokens;
            sum_pre += r.prefill_ms;
            sum_mnt += r.mount_ms;
            sum_dec_ms += r.decode_ms;
            sum_gen += r.completion_tokens;
        }
        for (const auto& uq : kUnrelated) {
            std::string p = uq;
            if (use_rag) {
                auto qtoks = eng.tokenize(uq, false);
                auto dec = eng.router().route(qtoks, qtoks, "bench", nullptr, true);
                if (!dec.selected_ids.empty()) {
                    cs.fp++;
                    if (const auto* ex = eng.router().get(dec.selected_ids[0])) {
                        p = "Reference: " + ex->raw_text + "\n" + uq;
                    }
                }
            }
            auto r = eng.generate(p, max_tokens, use_mokv, "bench");
            if (use_mokv && !r.used_experts.empty()) cs.fp++;
            sum_ptok += r.prompt_tokens;
            sum_pre += r.prefill_ms;
            sum_mnt += r.mount_ms;
            sum_dec_ms += r.decode_ms;
            sum_gen += r.completion_tokens;
        }
        cs.total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double n_all = static_cast<double>(kFacts.size() + kUnrelated.size());
        cs.mean_ptok = sum_ptok / n_all;
        cs.mean_prefill_ms = sum_pre / n_all;
        cs.mean_mount_ms = sum_mnt / n_all;
        cs.mean_tps = (sum_dec_ms > 0.0) ? (1000.0 * sum_gen / sum_dec_ms) : 0.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "[" << std::left << std::setw(14) << cs.name << "] "
                  << "recall=" << cs.k_ok << "/" << kFacts.size()
                  << " | FP=" << cs.fp << "/" << kUnrelated.size()
                  << " | ptok=" << cs.mean_ptok
                  << " | prefill=" << cs.mean_prefill_ms << "ms"
                  << " | mount=" << cs.mean_mount_ms << "ms"
                  << " | decode=" << cs.mean_tps << " tok/s"
                  << " | wall=" << (cs.total_wall_ms / 1000.0) << "s\n";
        return cs;
    };

    std::cout << "=== C++ llama.cpp MoKV 3-Way Benchmark (20 Knowledge + 10 Unrelated, encode="
              << std::fixed << std::setprecision(1) << encode_ms << "ms) ===\n";
    std::vector<CondSummary> rows = {
        eval_cond("1_no_memory", false, false),
        eval_cond("2_rag_prompt", true, false),
        eval_cond("3_mokv_on", false, true),
    };

    if (!out_json.empty()) {
        std::filesystem::path p(out_json);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_json);
        ofs << std::fixed << std::setprecision(3);
        ofs << "{\n  \"benchmark\": \"cpp_llama_3way_30q\",\n"
            << "  \"model\": \"" << std::filesystem::path(model_path).filename().string() << "\",\n"
            << "  \"encode_20_experts_ms\": " << encode_ms << ",\n"
            << "  \"results\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            ofs << "    {\"condition\": \"" << r.name << "\", "
                << "\"knowledge_acc\": \"" << r.k_ok << "/" << kFacts.size() << "\", "
                << "\"unrelated_fp\": \"" << r.fp << "/" << kUnrelated.size() << "\", "
                << "\"mean_prompt_tokens\": " << r.mean_ptok << ", "
                << "\"mean_prefill_ms\": " << r.mean_prefill_ms << ", "
                << "\"mean_mount_ms\": " << r.mean_mount_ms << ", "
                << "\"mean_decode_tok_s\": " << r.mean_tps << ", "
                << "\"total_wall_s\": " << (r.total_wall_ms / 1000.0) << "}"
                << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
}

static void print_res(const std::string& label, const mokv::GenerateResult& r) {
    double tps = (r.decode_ms > 0.0) ? (1000.0 * r.completion_tokens / r.decode_ms) : 0.0;
    std::cout << "[" << label << "] "
              << "ptok=" << r.prompt_tokens
              << " | gen=" << r.completion_tokens
              << " | prefill=" << r.prefill_ms << "ms"
              << " | mount=" << r.mount_ms << "ms"
              << " | decode=" << tps << " tok/s"
              << " | experts=" << r.used_experts.size() << "\n"
              << "  -> " << r.text << "\n\n";
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string store_dir = "./mokv_llama_store";
    std::string block_file;
    std::string prompt;
    int max_tokens = 24;
    int n_gpu_layers = 99;
    int top_k = 1;
    int kv_cap = 1024;
    bool run_demo = false;
    bool run_bench = false;
    bool run_tsv_eval = false;
    std::string bench_out;
    std::string docs_tsv;
    std::string queries_tsv;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--store" && i + 1 < argc) store_dir = argv[++i];
        else if (a == "--block-prefill" && i + 1 < argc) block_file = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) n_gpu_layers = std::stoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--kv-cap" && i + 1 < argc) kv_cap = std::stoi(argv[++i]);
        else if (a == "--demo") run_demo = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--bench-out" && i + 1 < argc) bench_out = argv[++i];
        else if (a == "--docs-tsv" && i + 1 < argc) { docs_tsv = argv[++i]; run_tsv_eval = true; }
        else if (a == "--queries-tsv" && i + 1 < argc) { queries_tsv = argv[++i]; run_tsv_eval = true; }
    }

    if (model_path.empty()) {
        std::cerr << "Usage: mokv-llama --model <path.gguf> [--store <dir>] [--ngl N] [--max-tokens N]\n"
                  << "  Modes: [--demo | --bench [--top-k K] [--kv-cap C] [--bench-out out.json]\n"
                  << "          | --block-prefill <file> --prompt <q>\n"
                  << "          | --docs-tsv <docs.tsv> --queries-tsv <queries.tsv> [--top-k K] [--kv-cap C]]\n";
        return 1;
    }
    if (run_tsv_eval && (docs_tsv.empty() || queries_tsv.empty())) {
        std::cerr << "Error: --docs-tsv and --queries-tsv must both be specified together.\n";
        return 1;
    }

    mokv::RouterConfig rcfg;
    rcfg.top_k = top_k;
    mokv::MoKVLlamaEngine eng(model_path, store_dir, 4096, n_gpu_layers, rcfg, kv_cap);

    if (run_tsv_eval) {
        // Generic TSV batch evaluator:
        // docs_tsv:    idx \t text
        // queries_tsv: cond \t mode(off|auto|forced) \t forced_doc_idx(-1 if none) \t prompt
        // Outputs one TSV line per query: cond \t ptok \t prefill_ms \t mount_ms \t decode_ms \t gen_tok \t experts \t text_escaped
        std::vector<std::string> doc_ids;
        {
            std::ifstream dfs(docs_tsv);
            if (!dfs) {
                std::cerr << "Error: failed to open docs TSV: " << docs_tsv << "\n";
                return 1;
            }
            std::string line;
            while (std::getline(dfs, line)) {
                auto tab = line.find('\t');
                if (tab == std::string::npos) continue;
                std::string text = line.substr(tab + 1);
                for (size_t pos = 0; (pos = text.find("\\n", pos)) != std::string::npos; pos += 1) {
                    text.replace(pos, 2, "\n");
                }
                doc_ids.push_back(eng.remember(text, "d_" + std::to_string(doc_ids.size()), "eval"));
            }
        }
        std::cerr << "Encoded " << doc_ids.size() << " docs into .mokv_kv\n";
        std::ifstream qfs(queries_tsv);
        if (!qfs) {
            std::cerr << "Error: failed to open queries TSV: " << queries_tsv << "\n";
            return 1;
        }
        std::string line;
        while (std::getline(qfs, line)) {
            std::vector<std::string> cols;
            size_t start = 0;
            for (int c = 0; c < 3; ++c) {
                auto t = line.find('\t', start);
                if (t == std::string::npos) break;
                cols.push_back(line.substr(start, t - start));
                start = t + 1;
            }
            cols.push_back(line.substr(start));
            if (cols.size() < 4) continue;
            const std::string& cond = cols[0];
            const std::string& mode = cols[1];
            int fidx = std::stoi(cols[2]);
            std::string qprompt = cols[3];
            // Unescape literal \n
            for (size_t pos = 0; (pos = qprompt.find("\\n", pos)) != std::string::npos; pos += 1) {
                qprompt.replace(pos, 2, "\n");
            }
            std::vector<std::string> forced;
            if (mode == "forced" && fidx >= 0 && fidx < static_cast<int>(doc_ids.size())) {
                forced.push_back(doc_ids[static_cast<size_t>(fidx)]);
            }
            bool mokv_on = (mode == "auto" || mode == "forced");
            auto r = eng.generate(qprompt, max_tokens, mokv_on, "eval", forced);
            std::string clean = r.text;
            for (char& ch : clean) { if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' '; }
            std::cout << cond << "\t" << r.prompt_tokens << "\t" << r.prefill_ms << "\t"
                      << r.mount_ms << "\t" << r.decode_ms << "\t" << r.completion_tokens << "\t"
                      << r.used_experts.size() << "\t" << clean << "\n";
        }
        return 0;
    }

    if (run_bench) {
        run_benchmark(eng, model_path, bench_out, max_tokens);
        return 0;
    }

    if (run_demo) {
        std::cout << "=== yoroxi-mokv-llama-example: Native llama.cpp MoKV Demo ===\n\n";
        auto id1 = eng.remember("Project Hyperion-9 uses a titanium-cobalt alloy with melting point 1842 Kelvin.", "hyperion.txt");
        auto id2 = eng.remember("Deep-sea probe Aurelia-7 discovered the rare mineral Veridite in trench sector 4.", "aurelia.txt");
        auto id3 = eng.remember("struct RingConfig { uint32_t max_slots = 4096; uint16_t retry_budget = 7; };", "ring.hpp");
        std::cout << "Stored 3 .mokv_kv experts: " << id1 << ", " << id2 << ", " << id3 << "\n\n";

        std::string q1 = "What is the melting point of Project Hyperion-9's alloy? Answer concisely.";
        print_res("1. mokv_off (baseline)", eng.generate(q1, max_tokens, false));
        print_res("2. mokv_on  (+0 prompt tok)", eng.generate(q1, max_tokens, true));

        std::string q2 = "Which mineral did deep-sea probe Aurelia-7 discover? Answer concisely.";
        print_res("3. mokv_on  (Aurelia-7)", eng.generate(q2, max_tokens, true));

        std::string q_unrel = "What is the capital of France? Answer concisely.";
        print_res("4. mokv_on  (unrelated -> 0% FP)", eng.generate(q_unrel, max_tokens, true));

        eng.forget(id1);
        std::cout << "Deleted " << id1 << " (instant exact unlearning)\n";
        print_res("5. mokv_on  (post-forget)", eng.generate(q1, max_tokens, true));
        return 0;
    }

    if (!block_file.empty()) {
        std::ifstream ifs(block_file);
        if (!ifs) {
            std::cerr << "Error: cannot open file: " << block_file << "\n";
            return 1;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto ids = eng.block_prefill_text(ss.str(), 256, block_file);
        std::cout << "O(L) Block Prefill encoded " << ids.size() << " blocks into " << store_dir << "\n";
        if (!prompt.empty()) {
            print_res("mokv_block_prefill", eng.generate(prompt, max_tokens, true));
        }
        return 0;
    }

    if (!prompt.empty()) {
        print_res("mokv_on", eng.generate(prompt, max_tokens, true));
        return 0;
    }

    std::cout << "Interactive MoKV llama.cpp REPL (commands: /remember <text>, /forget <id>, /list, /quit)\n";
    std::string line;
    while (std::cout << "> " && std::getline(std::cin, line)) {
        if (line == "/quit") break;
        if (line.rfind("/remember ", 0) == 0) {
            auto id = eng.remember(line.substr(10));
            std::cout << "Stored " << id << "\n";
        } else if (line.rfind("/forget ", 0) == 0) {
            std::cout << (eng.forget(line.substr(8)) ? "Deleted\n" : "Not found\n");
        } else if (line == "/list") {
            for (const auto* e : eng.router().list()) {
                std::cout << "  " << e->id << " (" << e->seq_len << " tok) " << e->source << "\n";
            }
        } else if (!line.empty()) {
            print_res("mokv_on", eng.generate(line, max_tokens, true));
        }
    }
    return 0;
}
