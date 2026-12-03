import pytest
from utils import *
import base64
import requests

server = ServerPreset.tinyllama2()

BOS = 1

# one chunk per line
LINES = [
    "Once upon a time, there was a little girl named Lily.\n",
    "She had a small red ball that she loved very much.\n",
    "One day, Lily went to the park with her mom.\n",
    "At the park she saw a big dog with a long tail.\n",
    "The dog wanted to play with the red ball too.\n",
]


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_predict = 8
    server.temperature = 0.0
    server.slot_save_path = str(tmp_path)


def tokenize(chunks, **kwargs):
    res = server.make_request("POST", "/tokenize", data={"prompt_chunks": chunks, **kwargs})
    assert res.status_code == 200
    return res.body


def completion(chunks, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt_chunks": chunks,
        "id_slot": 0,
        "cache_prompt": True,
        "return_tokens": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


def n_tokens(body):
    return [chunk["n_tokens"] for chunk in body["prompt_chunks"]]


def n_cached(body):
    return [chunk["n_cached"] for chunk in body["prompt_chunks"]]


def test_tokenize_chunks():
    global server
    server.start()

    chunks = LINES[:3]
    res = tokenize(chunks, add_special=True)

    # BOS is not part of a chunk
    assert res["tokens"][0] == BOS
    assert res["n_tokens"] == len(res["tokens"])
    assert len(res["prompt_chunks"]) == 3
    assert sum(n_tokens(res)) == len(res["tokens"]) - 1

    tokens = [BOS]
    for chunk in res["prompt_chunks"]:
        assert "id" not in chunk
        assert chunk["n_tokens"] == len(chunk["tokens"])
        tokens += chunk["tokens"]
    assert tokens == res["tokens"]

    # the lines are tokenized as the whole text is: only the first chunk is the start of the input
    res_whole = server.make_request("POST", "/tokenize", data={
        "content": "".join(chunks),
        "add_special": True,
        "parse_special": False,
    })
    assert res_whole.status_code == 200
    assert res_whole.body["tokens"] == res["tokens"]

    # no BOS by default, as for "content"
    res_plain = tokenize(chunks)
    assert res_plain["tokens"] == res["tokens"][1:]

    # tokens, ids and pieces
    res_mixed = tokenize([
        {"id": "first", "tokens": res["prompt_chunks"][0]["tokens"]},
        {"id": 2, "text": chunks[1]},
        res["prompt_chunks"][2]["tokens"],
    ], add_special=True, with_pieces=True)
    assert [token["id"] for token in res_mixed["tokens"]] == res["tokens"]
    assert [chunk.get("id") for chunk in res_mixed["prompt_chunks"]] == ["first", "2", None]
    assert [chunk["tokens"] for chunk in res_mixed["prompt_chunks"]] == [chunk["tokens"] for chunk in res["prompt_chunks"]]


def test_tokenize_chunks_special():
    global server
    server.start()

    # special tokens are text unless the chunk asks to parse them
    res = tokenize(["<s>", {"text": "<s>", "parse_special": True}])
    assert res["prompt_chunks"][0]["n_tokens"] > 1
    assert res["prompt_chunks"][1]["tokens"] == [BOS]


@pytest.mark.parametrize("data,message", [
    ({"prompt_chunks": []},                                       "non-empty array"),
    ({"prompt_chunks": "text"},                                   "non-empty array"),
    ({"prompt_chunks": [1.5]},                                    "string, a list of tokens or an object"),
    ({"prompt_chunks": [{"id": "a"}]},                            "exactly one of"),
    ({"prompt_chunks": [{"text": "a", "tokens": [1]}]},           "exactly one of"),
    ({"prompt_chunks": [{"id": "a", "text": "a"}, {"id": "a", "text": "b"}]}, "must be unique"),
    ({"prompt_chunks": [{"id": "", "text": "a"}]},                "must not be empty"),
    ({"prompt_chunks": [{"tokens": [1, "a"]}]},                   "list of tokens"),
    ({"prompt_chunks": [[1, 100000000]]},                         "invalid token"),
    ({"prompt_chunks": [{"media": "aGVsbG8="}]},                  "does not support multimodal"),
    ({"prompt_chunks": ["a"], "prompt": "a"},                     "only one of"),
])
def test_chunks_invalid(data: dict, message: str):
    global server
    server.start()

    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 400
    assert message in res.body["error"]["message"]

    if "prompt" not in data:
        res = server.make_request("POST", "/tokenize", data=data)
        assert res.status_code == 400
        assert message in res.body["error"]["message"]


def test_chunks_other_endpoints():
    global server
    server.start()

    res = server.make_request("POST", "/v1/completions", data={"prompt_chunks": ["a"]})
    assert res.status_code != 200

    res = server.make_request("POST", "/infill", data={"prompt_chunks": ["a"], "input_prefix": "a", "input_suffix": "b"})
    assert res.status_code != 200


def test_chunks_append():
    global server
    server.start()

    res = completion(LINES[:3])
    n = n_tokens(res)
    assert len(n) == 3
    assert res["tokens_evaluated"] == 1 + sum(n)
    assert res["timings"]["prompt_n"] == 1 + sum(n)
    assert n_cached(res) == [0, 0, 0]
    assert [len(chunk["tokens"]) for chunk in res["prompt_chunks"]] == n

    # the same prompt: the last token is evaluated again to get the logits
    res = completion(LINES[:3])
    assert res["timings"]["prompt_n"] == 1
    assert n_cached(res) == [n[0], n[1], n[2] - 1]

    # one more chunk: nothing before it is evaluated again
    res = completion(LINES[:4])
    assert n_tokens(res)[:3] == n
    assert n_cached(res)[:3] == n
    assert res["timings"]["prompt_n"] <= n_tokens(res)[3]

    # the tokens are only returned when asked for
    res = completion(LINES[:4], return_tokens=False)
    assert all("tokens" not in chunk for chunk in res["prompt_chunks"])


def test_chunks_remove():
    global server
    server.start()

    res = completion(LINES)
    n = n_tokens(res)

    # a chunk in the middle: the chunks after it move, nothing is evaluated but the last token
    res = completion([LINES[0], LINES[1], LINES[3], LINES[4]])
    assert n_tokens(res) == [n[0], n[1], n[3], n[4]]
    assert n_cached(res) == [n[0], n[1], n[3], n[4] - 1]
    assert res["timings"]["prompt_n"] == 1
    assert res["tokens_evaluated"] == 1 + n[0] + n[1] + n[3] + n[4]
    assert res["truncated"] is False

    # the first chunk and another one: BOS stays
    res = completion([LINES[1], LINES[4]])
    assert n_cached(res) == [n[1], n[4] - 1]
    assert res["timings"]["prompt_n"] == 1

    # a new chunk at the end, with a chunk removed in the same request
    res = completion([LINES[4], LINES[2]])
    assert n_cached(res)[0] == n[4]
    assert res["timings"]["prompt_n"] <= n[2]


def test_chunks_remove_without_bos():
    global server
    server.start()

    res = completion(LINES[:3], add_special=False)
    n = n_tokens(res)
    assert res["tokens_evaluated"] == sum(n)

    # the first token of the context is never removed: without the first chunk, all is evaluated again
    res = completion(LINES[1:3], add_special=False)
    assert n_cached(res) == [0, 0]
    assert res["timings"]["prompt_n"] == res["tokens_evaluated"]

    res = completion(LINES[1:3], add_special=False)
    assert res["timings"]["prompt_n"] == 1

    # with the same first chunk, the chunk after it can go
    res = completion(LINES[:3], add_special=False)
    res = completion([LINES[0], LINES[2]], add_special=False)
    assert n_cached(res) == [n[0], n[2] - 1]
    assert res["timings"]["prompt_n"] == 1


def test_chunks_new_in_the_middle():
    global server
    server.start()

    res = completion(LINES[:3])
    n = n_tokens(res)

    # a chunk that is not in the cache is evaluated, and so is everything after it
    res = completion([LINES[0], LINES[4], LINES[1], LINES[2]])
    assert n_cached(res)[0] == n[0]
    assert n_cached(res)[2:] == [0, 0]
    assert res["timings"]["prompt_n"] >= n[1] + n[2]


def test_chunks_recompute():
    global server
    server.start()

    chunks = [LINES[0], LINES[2], LINES[3]]

    res = completion(LINES[:4])
    n = n_tokens(res)

    # evaluated again from the flagged chunk on, as if the removed chunk was never there
    res = completion([LINES[0], {"text": LINES[2], "recompute": True}, LINES[3]])
    assert n_cached(res) == [n[0], 0, 0]
    assert res["timings"]["prompt_n"] == n[2] + n[3]

    res_ref = completion(chunks, cache_prompt=False)
    assert res_ref["timings"]["prompt_n"] == res_ref["tokens_evaluated"]
    assert res_ref["content"] == res["content"]


def test_chunks_ids():
    global server
    server.start()

    # the same text twice
    chunks = [
        {"id": "a", "text": LINES[0]},
        {"id": "b", "text": LINES[1]},
        {"id": "c", "text": LINES[0]},
        {"id": "d", "text": LINES[2]},
    ]

    res = completion(chunks)
    n = n_tokens(res)
    assert [chunk["id"] for chunk in res["prompt_chunks"]] == ["a", "b", "c", "d"]

    # the same text has other tokens at the start of the prompt
    assert n[0] != n[2]

    # a chunk with a known id and other text: its common start is kept, everything after it is evaluated
    changed = {"id": "b", "text": LINES[1] + "The end.\n"}
    res = completion([chunks[0], changed, chunks[2], chunks[3]])
    assert n_cached(res) == [n[0], n[1], 0, 0]
    assert res["timings"]["prompt_n"] == n_tokens(res)[1] - n[1] + n[2] + n[3]

    # the id says which of the two chunks with the same text is kept: it keeps its tokens
    res = completion([chunks[2], chunks[3]])
    assert [chunk["id"] for chunk in res["prompt_chunks"]] == ["c", "d"]
    assert n_tokens(res) == [n[2], n[3]]
    assert n_cached(res) == [n[2], n[3] - 1]
    assert res["timings"]["prompt_n"] == 1


def test_chunks_generated_text():
    global server
    server.start()

    chunks = LINES[:2]

    res_ref = completion(chunks, n_predict=16, cache_prompt=False)

    res = completion(chunks, n_predict=8)
    n = n_tokens(res)
    assert len(res["tokens"]) == 8
    assert res_ref["content"].startswith(res["content"])

    # the generated text comes back as a new text chunk: the generated tokens are kept, they are not evaluated again
    # the last generated token was never evaluated
    res_next = completion(chunks + [res["content"]], n_predict=8)
    assert n_cached(res_next)[:2] == n
    assert n_cached(res_next)[2] == 7
    assert res_next["timings"]["prompt_n"] == n_tokens(res_next)[2] - 7
    assert res["content"] + res_next["content"] == res_ref["content"]

    # the chunk is known by its text now, also when a chunk before it is removed
    res_moved = completion([chunks[1], res["content"]], n_predict=8)
    assert n_cached(res_moved) == [n[1], n_tokens(res_next)[2] - 1]
    assert res_moved["timings"]["prompt_n"] == 1


def test_chunks_generated_text_cut():
    global server
    server.start()

    chunks = LINES[:2]

    # the text of each generated token
    pieces = []
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt_chunks": chunks,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
        "stream": True,
    }):
        if not data["stop"]:
            pieces.append(data["content"])
    assert len(pieces) == 8

    n = n_tokens(tokenize(chunks))

    # the text of the first five generated tokens comes back with other text after it
    # the generated tokens are kept as far as the tokenizer has a token boundary at the same place
    kept = "".join(pieces[:5])

    res_next = completion(chunks + [kept + "\nThe end.\n"])
    assert n_cached(res_next)[:2] == n
    assert 0 < n_cached(res_next)[2] <= 5
    assert res_next["timings"]["prompt_n"] == n_tokens(res_next)[2] - n_cached(res_next)[2]


def test_chunks_generated_tokens():
    global server
    server.start()

    chunks = LINES[:2]

    res = completion(chunks, n_predict=8)
    n = n_tokens(res)

    # the generated tokens come back as a token chunk, without the last two
    res_next = completion(chunks + [{"id": "gen", "tokens": res["tokens"][:6]}])
    assert n_tokens(res_next) == n + [6]
    assert n_cached(res_next) == n + [5]
    assert res_next["timings"]["prompt_n"] == 1


def test_chunks_and_prompt():
    global server
    server.start()

    # a prompt that is not chunked is reused by its tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "".join(LINES[:3]),
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_prompt = res.body["tokens_evaluated"]

    res = completion(LINES[:3])
    assert res["tokens_evaluated"] == n_prompt
    assert res["timings"]["prompt_n"] == 1

    # and the other way around
    res = server.make_request("POST", "/completion", data={
        "prompt": "".join(LINES[:3]),
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
    assert "prompt_chunks" not in res.body

    # the chunks are gone with that request: a removed chunk ends the common prefix
    res = completion([LINES[0], LINES[2]])
    n = n_tokens(res)
    assert n_cached(res) == [n[0], 0]


def test_chunks_slot_save_restore():
    global server
    server.start()

    res = completion(LINES[:4])
    n = n_tokens(res)

    res_save = server.make_request("POST", "/slots/0?action=save", data={"filename": "chunks.bin"})
    assert res_save.status_code == 200

    res_erase = server.make_request("POST", "/slots/0?action=erase")
    assert res_erase.status_code == 200

    res_restore = server.make_request("POST", "/slots/0?action=restore", data={"filename": "chunks.bin"})
    assert res_restore.status_code == 200
    assert res_restore.body["n_restored"] == res_save.body["n_saved"]

    # the chunks are restored with the tokens
    res = completion([LINES[0], LINES[2], LINES[3]])
    assert n_cached(res) == [n[0], n[2], n[3] - 1]
    assert res["timings"]["prompt_n"] == 1


def test_chunks_save_after_remove():
    global server
    server.start()

    res = completion(LINES[:4])
    n = n_tokens(res)

    chunks = [LINES[0], LINES[2], LINES[3]]

    # the state is saved with the chunks in their new place
    res = completion(chunks, n_predict=0)
    assert res["timings"]["prompt_n"] == 1

    res_save = server.make_request("POST", "/slots/0?action=save", data={"filename": "chunks.bin"})
    assert res_save.status_code == 200

    res = completion(chunks)
    assert res["timings"]["prompt_n"] == 1

    res_restore = server.make_request("POST", "/slots/0?action=restore", data={"filename": "chunks.bin"})
    assert res_restore.status_code == 200

    res_restored = completion(chunks)
    assert res_restored["timings"]["prompt_n"] == 1
    assert n_cached(res_restored) == [n[0], n[2], n[3] - 1]
    assert res_restored["content"] == res["content"]


def test_chunks_n_cmpl():
    global server
    server.n_slots = 2
    server.kv_unified = True
    server.start()

    res = completion(LINES[:3], n_cmpl=2)
    assert len(res) == 2
    n = n_tokens(res[0])
    assert n_tokens(res[1]) == n

    # the parent removes the chunk, the other completion continues from its prompt
    res = completion([LINES[0], LINES[2]], n_cmpl=2)
    assert len(res) == 2
    for item in res:
        assert n_tokens(item) == [n[0], n[2]]
        assert item["tokens_evaluated"] == 1 + n[0] + n[2]
    assert any(item["timings"]["prompt_n"] == 1 for item in res)


def test_chunks_draft():
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.start()

    res = completion(LINES)
    n = n_tokens(res)

    # the chunks move in the draft context as well: the draft model is the same model, so its drafts are right
    res = completion([LINES[0], LINES[2], LINES[4]], n_predict=32)
    assert n_cached(res) == [n[0], n[2], n[4] - 1]
    assert res["timings"]["prompt_n"] == 1
    assert res["timings"]["draft_n"] > 0
    assert res["timings"]["draft_n_accepted"] == res["timings"]["draft_n"]


def test_chunks_stream():
    global server
    server.start()

    completion(LINES[:3])

    content = ""
    last = None
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt_chunks": [LINES[0], LINES[2]],
        "id_slot": 0,
        "cache_prompt": True,
        "stream": True,
    }):
        content += data["content"]
        last = data

    assert last is not None and last["stop"] is True
    assert len(content) > 0
    assert len(last["prompt_chunks"]) == 2
    assert last["timings"]["prompt_n"] == 1


def test_chunks_no_context_shift():
    global server
    server.enable_ctx_shift = True
    server.n_ctx = 256
    server.n_predict = -1
    server.start()

    # the context of a chunked prompt is not shifted, the client decides which chunks to remove
    res = completion(LINES[:2], n_predict=-1)
    assert res["truncated"] is True
    assert res["stop_type"] == "limit"
    assert res["tokens_evaluated"] + res["tokens_predicted"] == 256

    # a prompt that is not chunked goes on
    res = server.make_request("POST", "/completion", data={
        "prompt": "".join(LINES[:2]),
        "id_slot": 0,
        "n_predict": 300,
    })
    assert res.status_code == 200
    assert res.body["tokens_predicted"] == 300


IMG_URL_CAT = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/91_cat.png"
IMG_URL_TRUCK = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"


def get_img_base64(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()
    return base64.b64encode(response.content).decode("utf-8")


def test_chunks_media():
    global server
    # tinygemma3 is a small multimodal model, see test_slot_save.py
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_ctx = 2048
    server.temperature = 0.0
    # the context can only shift with the full SWA cache
    server.swa_full = True
    server.start()

    cat   = {"id": "cat",   "media": get_img_base64(IMG_URL_CAT)}
    truck = {"id": "truck", "media": get_img_base64(IMG_URL_TRUCK)}

    chunks = ["What is this:\n", cat, "\nAnd this:\n", truck, "\nAnswer:"]

    # a media chunk is the image with the tokens that the model puts around it
    res_tok = tokenize(chunks, add_special=True)
    n = n_tokens(res_tok)
    assert n[1] > 1 and n[1] == n[3]
    assert res_tok["n_tokens"] == 1 + sum(n)
    assert "tokens" not in res_tok["prompt_chunks"][1]
    assert len(res_tok["tokens"]) < res_tok["n_tokens"]

    res = completion(chunks)
    assert n_tokens(res) == n
    assert res["tokens_evaluated"] == 1 + sum(n)
    assert n_cached(res) == [0, 0, 0, 0, 0]

    res = completion(chunks)
    assert res["timings"]["prompt_n"] == 1

    # the same image again is found by its content: without the first image, the second one moves
    res = completion([chunks[0], chunks[2], truck, chunks[4]])
    assert n_cached(res) == [n[0], n[2], n[3], n[4] - 1]
    assert res["timings"]["prompt_n"] == 1

    # another image at the place of the cached one is evaluated
    res = completion([chunks[0], chunks[2], cat, chunks[4]])
    assert n_cached(res)[:2] == [n[0], n[2]]
    assert n_cached(res)[2] < n[1]
    assert n_cached(res)[3] == 0


def test_chunks_cannot_shift():
    global server
    # sliding window attention: without the full cache the context cannot shift
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.temperature = 0.0
    server.start()

    res = completion(LINES[:4])
    n = n_tokens(res)

    # the prompt is reused up to the removed chunk, as with a prompt that is not chunked
    res = completion([LINES[0], LINES[2], LINES[3]])
    assert n_tokens(res) == [n[0], n[2], n[3]]
    assert n_cached(res)[0] <= n[0]
    assert n_cached(res)[1:] == [0, 0]
    assert res["timings"]["prompt_n"] >= n[2] + n[3]
    assert len(res["content"]) > 0

    res_ref = completion([LINES[0], LINES[2], LINES[3]], cache_prompt=False)
    assert res_ref["content"] == res["content"]


def test_chunks_idle_slot():
    global server
    # with a unified KV cache, an idle slot is moved to the prompt cache when another slot starts a task
    server.n_slots = 2
    server.kv_unified = True
    server.cache_ram = 100
    server.start()

    res = completion(LINES[:4])
    n = n_tokens(res)

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # a chunked prompt is not found in the prompt cache, so it stays in its slot
    res = completion([LINES[0], LINES[2], LINES[3]])
    assert n_cached(res) == [n[0], n[2], n[3] - 1]
    assert res["timings"]["prompt_n"] == 1

    # the state of the other slot is kept when a chunked prompt takes its place
    res = completion(LINES[:2], id_slot=1)
    assert res["timings"]["prompt_n"] == res["tokens_evaluated"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 1
