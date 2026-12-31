/* A plain C interface, so that Python can call the engine with ctypes. Functions return 0 when they
   succeed and -1 when they fail; `crypto_error` then says why. Tables are hours (or days) by coins,
   row by row. An engine must not be used by two threads at once. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CryptoEngine CryptoEngine;

const char* crypto_error(void);
CryptoEngine* crypto_new(int64_t coins, int64_t bitcoin, int64_t universe);
void crypto_free(CryptoEngine*);
int crypto_load(CryptoEngine*, const char* const* files, int64_t count);
int crypto_live_scale(CryptoEngine*, const double* size_by_rank, int64_t ranks,
                      const int64_t* listed);
int crypto_funding(CryptoEngine*, int64_t day, const double* paid);
/* `fields` holds seven tables: open, high, low, close, dollars, variance, signed dollars. */
int crypto_push(CryptoEngine*, int64_t first_hour, int64_t hours, const double* const* fields);
/* Computes inputs only when `with_model` is 0, and forecasts too otherwise. */
int crypto_compute(CryptoEngine*, int with_model);
int crypto_decide(CryptoEngine*, const double* held, double* wanted);

int64_t crypto_columns(void);
const char* crypto_column(int64_t);
int64_t crypto_rows(const CryptoEngine*);
/* `coins` gets the coin of each row and `table` rows by columns. */
void crypto_inputs(const CryptoEngine*, int64_t* coins, float* table);
/* Forecast, volatility, beta and rank of every coin. */
void crypto_state(const CryptoEngine*, double* forecast, double* volatility, double* beta,
                  double* rank);

/* Replays history from an empty engine. Models are used from their hour on, `files_each` files a
   model. Decisions run from `start` until `stop`, which is not included. Writes eight numbers a period
   to `out` and returns the number of periods, or -1. */
int64_t crypto_replay(CryptoEngine*, int64_t first_hour, int64_t hours, const double* const* fields,
                      int64_t first_day, int64_t days, const double* funding,
                      const int64_t* model_hours, const char* const* files, int64_t models,
                      int64_t files_each, int64_t start, int64_t stop, int mark_at_execution,
                      double* out, int64_t capacity);

#ifdef __cplusplus
}
#endif
