#include <stdlib.h>
#include <cblas.h>
#include "knn_kernel.h"
#define TILE 512

static inline int64_t min_i64(int64_t a, int64_t b) {
  return (a < b) ? a : b;
}

void compute_norms(const double *A, int64_t m, int64_t d, double *norms) {
  for (int64_t i = 0; i < m; i++) {
    const double *row = A + i * d;
    double s = 0.0;
    for (int64_t t = 0; t < d; t++) {
      s += row[t] * row[t];
    }
    norms[i] = s;
  }
}

static inline void insert_neighbor(int k, int64_t *row_idx, double *row_dist,
                            int64_t idx, double dist2) {
  if (dist2 >= row_dist[k - 1]) return;

  int pos = k - 1;
  while (pos > 0 && dist2 < row_dist[pos - 1]) {
    row_dist[pos] = row_dist[pos - 1];
    row_idx[pos]  = row_idx[pos - 1];
    pos--;
  }
  row_dist[pos] = dist2;
  row_idx[pos]  = idx;
}

void update_knn_block(const double *X, int64_t m_x, const double *normX,
                        const double *Y, int64_t m_y, double *normY,
                        int64_t d, int64_t y_first, int is_self, int k,
                        double *D, int64_t *best_idx, double *best_dist) {
  const double *ny_ptr = normX;
  if (!is_self) {
    compute_norms(Y, m_y, d, normY);
    ny_ptr = normY;
  }

  for (int64_t i0 = 0; i0 < m_x; i0 += TILE) {
    int64_t bx = min_i64(TILE, m_x - i0);
    const double *X_tile = X + i0 * d;

    for (int64_t j0 = 0; j0 < m_y; j0 += TILE) {
      int64_t by = min_i64(TILE, m_y - j0);
      const double *Y_tile = Y + j0 * d;

      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)bx, (int)by, (int)d,
                  -2.0,
                  X_tile, (int)d,
                  Y_tile, (int)d,
                  0.0,
                  D, (int)by);

      for (int64_t i = 0; i < bx; i++) {
        int64_t local_i  = i0 + i;
        double nx        = normX[local_i];
        const double *d_row = D + i * by;
        int64_t *row_idx = best_idx + local_i * k;
        double *row_dist = best_dist + local_i * k;

        for (int64_t j = 0; j < by; j++) {
          int64_t local_j = j0 + j;
          if (is_self && local_i == local_j) continue;

          double dist2 = d_row[j] + nx + ny_ptr[local_j];
          if (dist2 < 0.0) dist2 = 0.0;

          insert_neighbor(k, row_idx, row_dist, y_first + local_j, dist2);
        }
      }
    }
  }
}