#ifndef KNN_KERNEL_H
#define KNN_KERNEL_H

#include <stdint.h>

#define TILE 512

void compute_norms(const double *A, int64_t m, int64_t d, double *norms);

void update_knn_block(const double *X, int64_t m_x, const double *normX,
                      const double *Y, int64_t m_y, double *normY,
                      int64_t d, int64_t y_first, int is_self, int k,
                      double *D, int64_t *best_idx, double *best_dist);

#endif