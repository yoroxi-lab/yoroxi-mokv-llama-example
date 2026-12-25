#include "mokv_llama.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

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
    int max_tokens = 48;
    int n_gpu_layers = 99;
    bool run_demo = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--store" && i + 1 < argc) store_dir = argv[++i];
        else if (a == "--block-prefill" && i + 1 < argc) block_file = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) n_gpu_layers = std::stoi(argv[++i]);
        else if (a == "--demo") run_demo = true;
    }

    if (model_path.empty()) {
        std::cerr << "Usage: mokv-llama --model <path.gguf> [--demo | --block-prefill <file> --prompt <q>]\n";
        return 1;
    }

    mokv::MoKVLlamaEngine eng(model_path, store_dir, 4096, n_gpu_layers);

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
