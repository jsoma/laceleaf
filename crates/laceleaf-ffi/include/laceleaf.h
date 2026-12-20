#ifndef LACELEAF_H
#define LACELEAF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LlHandle ll_handle_t;
typedef struct LlStream ll_stream_t;

/* Every int32_t-returning call returns 0 on success and -1 on failure, with *out_err set to
   {"code": "...", "message": "..."} JSON that the caller frees with ll_free_str. ll_query_next_ipc
   returns 1 with a chunk, 0 at a clean end, -1 on failure. */

/* opts_json: NULL or {"read_only": true}. Read-write opens create the bucket. */
int32_t ll_open(const char *path, const char *opts_json, ll_handle_t **out_h, char **out_err);

/* Close every stream from this handle first. */
void ll_close(ll_handle_t *h);

/* op_json: {"op": "...", ...}. in_bytes may be NULL when in_len is 0. *out_json is freed with ll_free_str. */
int32_t ll_call(ll_handle_t *h, const char *op_json, const uint8_t *in_bytes, size_t in_len,
                char **out_json, char **out_err);

/* One read-only SELECT. params_json: NULL or a JSON list of scalars bound to ? placeholders. */
int32_t ll_query_open(ll_handle_t *h, const char *sql, const char *params_json,
                      ll_stream_t **out_s, char **out_err);

/* Chunks concatenate into one Arrow IPC stream. The first chunk always carries the schema.
   Each chunk is freed with ll_free_bytes(ptr, len). */
int32_t ll_query_next_ipc(ll_stream_t *s, uint8_t **out_bytes, size_t *out_len, char **out_err);

/* Releases the stream's hold on retired Parquet parts. Closing before the end is allowed. */
void ll_query_close(ll_stream_t *s);

void ll_free_str(char *ptr);
void ll_free_bytes(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif
