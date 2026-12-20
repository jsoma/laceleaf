/* Build: cc -std=c11 -I include smoke/smoke.c -L <target>/release -llaceleaf_core -o smoke
   Run:   LD_LIBRARY_PATH=<target>/release ./smoke <empty-dir>
   Exits 0 when open, call, an error path, a streamed query and close all behave. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "laceleaf.h"

static int fail(const char *what, char *err) {
    fprintf(stderr, "FAIL %s: %s\n", what, err ? err : "(no error)");
    if (err) ll_free_str(err);
    return 1;
}

static int call(ll_handle_t *h, const char *op) {
    char *out = NULL, *err = NULL;
    if (ll_call(h, op, NULL, 0, &out, &err) != 0) return fail(op, err);
    ll_free_str(out);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: smoke <empty-dir>\n");
        return 2;
    }
    ll_handle_t *h = NULL;
    char *err = NULL;
    if (ll_open(argv[1], NULL, &h, &err) != 0) return fail("ll_open", err);

    if (call(h, "{\"op\":\"define_relation\",\"name\":\"items\",\"kind\":\"bulk\",\"key_cols\":[\"k\"],"
                "\"schema\":[{\"name\":\"k\",\"type\":\"VARCHAR\"},{\"name\":\"n\",\"type\":\"BIGINT\"}]}"))
        return 1;
    if (call(h, "{\"op\":\"commit_bulk_parquet\",\"relation\":\"items\",\"replaced_unit_ids\":[\"u1\"],"
                "\"rows\":[{\"k\":\"a\",\"n\":1,\"_ll_unit_id\":\"u1\"},{\"k\":\"b\",\"n\":2,\"_ll_unit_id\":\"u1\"}]}"))
        return 1;

    char *out = NULL;
    if (ll_call(h, "{\"op\":\"no_such_op\"}", NULL, 0, &out, &err) != -1 || err == NULL || out != NULL)
        return fail("unknown op must fail with an error", err);
    if (strstr(err, "\"code\"") == NULL) return fail("error JSON has no code", err);
    ll_free_str(err);
    err = NULL;

    ll_stream_t *s = NULL;
    if (ll_query_open(h, "SELECT k, n FROM items WHERE n >= ? ORDER BY k", "[1]", &s, &err) != 0)
        return fail("ll_query_open", err);
    int chunks = 0;
    size_t total = 0;
    for (;;) {
        uint8_t *bytes = NULL;
        size_t len = 0;
        int rc = ll_query_next_ipc(s, &bytes, &len, &err);
        if (rc < 0) return fail("ll_query_next_ipc", err);
        if (rc == 0) break;
        chunks++;
        total += len;
        ll_free_bytes(bytes, len);
    }
    ll_query_close(s);
    if (chunks < 2) {
        fprintf(stderr, "FAIL expected a schema chunk and at least one batch, got %d chunks\n", chunks);
        return 1;
    }

    if (ll_query_open(h, "SELECT k FROM items WHERE n > 100", NULL, &s, &err) != 0) return fail("empty query", err);
    uint8_t *bytes = NULL;
    size_t len = 0;
    if (ll_query_next_ipc(s, &bytes, &len, &err) != 1 || len == 0) return fail("empty result needs a schema chunk", err);
    ll_free_bytes(bytes, len);
    ll_query_close(s);

    ll_close(h);
    printf("ok chunks=%d bytes=%zu\n", chunks, total);
    return 0;
}
