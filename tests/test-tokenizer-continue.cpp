// tokenization of a text in parts, with LLAMA_TOKENIZE_FLAGS_CONTINUE for the parts after the first
//
// usage: test-tokenizer-continue <vocab-file> [metaspace prepend scheme]

#include "llama.h"
#include "common.h"

#include <cstdio>
#include <string>
#include <vector>

static std::string pieces(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    std::string res;
    for (const llama_token token : tokens) {
        res += common_token_to_piece(vocab, token, true);
    }
    return res;
}

static std::string str(const std::vector<llama_token> & tokens) {
    std::string res;
    for (const llama_token token : tokens) {
        res += " " + std::to_string(token);
    }
    return res;
}

static std::string escape(const std::string & text) {
    std::string res;
    for (const char c : text) {
        if (c == '\n') {
            res += "\\n";
        } else {
            res += c;
        }
    }
    return res;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <vocab-file> [metaspace prepend scheme]\n", argv[0]);
        return 1;
    }

    const std::string fname  = argv[1];
    const std::string scheme = argc > 2 ? argv[2] : "";

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;

    llama_model_kv_override overrides[2] = {};
    if (!scheme.empty()) {
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(overrides[0].key,     sizeof(overrides[0].key),     "%s", "tokenizer.ggml.metaspace.prepend_scheme");
        snprintf(overrides[0].val_str, sizeof(overrides[0].val_str), "%s", scheme.c_str());
        mparams.kv_overrides = overrides;
    }

    llama_model * model = llama_model_load_from_file(fname.c_str(), mparams);
    if (model == NULL) {
        fprintf(stderr, "%s: error: failed to load vocab '%s'\n", __func__, fname.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    int n_fail = 0;

    // the start of the input is marked with a space prefix by this vocab
    bool has_prefix = false;

    const std::vector<std::string> texts = {
        "Hello",
        "Hello world",
        "world",
        "Second line",
        "one two three",
        "x = 42",
    };

    // without the flag nothing changes, with the flag the tokens spell the text and nothing else
    for (const std::string & text : texts) {
        const auto tokens_ref   = common_tokenize(vocab, text, false, false);
        const auto tokens_start = common_tokenize(vocab, text, false, false, false);
        const auto tokens_cont  = common_tokenize(vocab, text, false, false, true);

        if (tokens_ref != tokens_start) {
            fprintf(stderr, "error: '%s': tokens differ without the flag\n", escape(text).c_str());
            n_fail++;
        }

        const std::string text_start = pieces(vocab, tokens_start);
        const std::string text_cont  = pieces(vocab, tokens_cont);

        if (text_start == " " + text) {
            has_prefix = true;
        } else if (text_start != text) {
            fprintf(stderr, "error: '%s': unexpected pieces '%s'\n", escape(text).c_str(), escape(text_start).c_str());
            n_fail++;
        }

        if (text_cont != text) {
            fprintf(stderr, "error: '%s': continued pieces are '%s'\n", escape(text).c_str(), escape(text_cont).c_str());
            n_fail++;
        }

        if (text_start == text && tokens_start != tokens_cont) {
            fprintf(stderr, "error: '%s': no prefix, but the continued tokens differ:%s /%s\n",
                    escape(text).c_str(), str(tokens_start).c_str(), str(tokens_cont).c_str());
            n_fail++;
        }
    }

    // a text split after a newline has the tokens of the whole text
    const std::vector<std::pair<std::string, std::string>> splits = {
        { "Hello world\n",  "Second line"     },
        { "Hello world\n",  "Second line\n"   },
        { "one two three\n", "x = 42\n"       },
        { "Hello\n",        " indented"       },
    };

    for (const auto & split : splits) {
        const auto tokens_whole = common_tokenize(vocab, split.first + split.second, false, false);

        auto tokens_parts      = common_tokenize(vocab, split.first,  false, false);
        const auto tokens_cont = common_tokenize(vocab, split.second, false, false, true);
        tokens_parts.insert(tokens_parts.end(), tokens_cont.begin(), tokens_cont.end());

        if (tokens_whole != tokens_parts) {
            fprintf(stderr, "error: '%s' + '%s': tokens of the parts differ from the whole:%s /%s\n",
                    escape(split.first).c_str(), escape(split.second).c_str(), str(tokens_parts).c_str(), str(tokens_whole).c_str());
            n_fail++;
        }
    }

    // a special token starts the input again, here and without the flag
    {
        const llama_token bos = llama_vocab_bos(vocab);
        if (bos != LLAMA_TOKEN_NULL) {
            const std::string text_bos = common_token_to_piece(vocab, bos, true) + "Hello";

            const auto tokens_start = common_tokenize(vocab, text_bos, false, true);
            const auto tokens_cont  = common_tokenize(vocab, text_bos, false, true, true);

            if (tokens_start != tokens_cont) {
                fprintf(stderr, "error: '%s': tokens after a special token differ:%s /%s\n",
                        text_bos.c_str(), str(tokens_start).c_str(), str(tokens_cont).c_str());
                n_fail++;
            }
        }
    }

    // the C API with flags
    {
        const std::string text = "Hello world";
        const auto tokens_ref  = common_tokenize(vocab, text, true, true);

        std::vector<llama_token> tokens(text.size() + 2);
        const int32_t n = llama_tokenize_ext(vocab, text.data(), text.size(), tokens.data(), tokens.size(),
                LLAMA_TOKENIZE_FLAGS_ADD_SPECIAL | LLAMA_TOKENIZE_FLAGS_PARSE_SPECIAL);
        const int32_t n_ref = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, true);
        tokens.resize(n_ref < 0 ? 0 : n_ref);

        if (n != n_ref || tokens != tokens_ref) {
            fprintf(stderr, "error: llama_tokenize_ext does not match llama_tokenize\n");
            n_fail++;
        }
    }

    fprintf(stderr, "%s: start of input prefix: %s, %d errors\n", __func__, has_prefix ? "yes" : "no", n_fail);

    llama_model_free(model);
    llama_backend_free();

    return n_fail == 0 ? 0 : 2;
}
