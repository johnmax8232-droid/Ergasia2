#include "knnio.h"
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "knn_kernel.h"

#define TILE 512

int main(int argc, char **argv) {
  int provided, rank, p;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);

  // ελεγχος για το αν εχει δοθει output file
  const char *out = NULL;
  if (argc >= 4 && !strcmp(argv[argc - 2], "-o")) {
    out = argv[argc - 1];
    argc -= 2;
  }

  if (argc < 2) {
    if (!rank) fprintf(stderr, "usage: %s file.mat | personal AEM  [-o out.mat]\n", argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  // αναγνωση ή δημιουργια του τοπικου μεριδιου
  int64_t n, d, first, m;
  double *X = NULL;
  if (!strcmp(argv[1], "personal") && argc >= 3) {
    n = 1 << 19;
    d = 64;
    first = n * rank / p;
    m = n * (rank + 1) / p - first;
    X = personal_share(strtoull(argv[2], NULL, 10), n, d, first, m);
  } else if (read_share(argv[1], rank, p, &n, &d, &first, &m, &X)) {
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  // εκτυπωση στοιχειων των δεδομενων απο διεργασια 0
  if (rank == 0) {
    printf("%s: n = %lld points in d = %lld dimensions, %d processes\n",
           argv[1], (long long)n, (long long)d, p);
    if (provided < MPI_THREAD_MULTIPLE) {
      printf("  note: MPI gave thread level %d, not MPI_THREAD_MULTIPLE\n", provided);
    }
  }

  int k = 10;
  int64_t max_m = (n + p - 1) / p;

  // δεσμευση μνημης για νρομες, tile, ring buffers και αποτελεσματα (best_idx, best_dist)
  double  *normX     = malloc((size_t)m * sizeof(double));
  double  *normY     = malloc((size_t)max_m * sizeof(double));
  double  *D         = malloc((size_t)TILE * TILE * sizeof(double));
  double  *bufA      = malloc((size_t)max_m * d * sizeof(double));
  double  *bufB      = malloc((size_t)max_m * d * sizeof(double));
  int64_t *best_idx  = malloc((size_t)m * k * sizeof(int64_t));
  double  *best_dist = malloc((size_t)m * k * sizeof(double));

  if (!X || !normX || !normY || !D || !bufA || !bufB || !best_idx || !best_dist) {
    fprintf(stderr, "rank %d: out of memory\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 3);
  }

  // αρχικοποιηση πινακων αποτελεσματων
  for (int64_t i = 0; i < m * k; i++) {
    best_dist[i] = INFINITY;
    best_idx[i]  = -1;
  }

  compute_norms(X, m, d, normX);

  // τοπολογια τυπου RING για την επικοινωνια μεταξυ διεργασιων
  int prev = (rank - 1 + p) % p;
  int next = (rank + 1) % p;

  memcpy(bufA, X, (size_t)m * d * sizeof(double));
  double *curr     = bufA;
  double *recv_buf = bufB;

  // συγχρονισμος ολων των διεργασιων για να μετραμε σωστα χρονους
  MPI_Barrier(MPI_COMM_WORLD);
  double t_start = MPI_Wtime();

  for (int step = 0; step < p; step++) {
    int src_rank    = (rank - step + p) % p;
    int64_t y_first = n * src_rank / p;
    int64_t y_m     = n * (src_rank + 1) / p - y_first;

    MPI_Request reqs[2];
    if (step < p - 1) {
      int next_src   = (rank - (step + 1) + p) % p;
      int64_t recv_m = n * (next_src + 1) / p - n * next_src / p;

      MPI_Irecv(recv_buf, (int)(recv_m * d), MPI_DOUBLE, prev, step,
                MPI_COMM_WORLD, &reqs[0]);
      MPI_Isend(curr,     (int)(y_m * d),    MPI_DOUBLE, next, step,
                MPI_COMM_WORLD, &reqs[1]);
    }

    int is_self = (step == 0);
    update_knn_block(X, m, normX,
                     curr, y_m, normY,
                     d, y_first, is_self, k,
                     D, best_idx, best_dist);

    if (step < p - 1) {
      MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
      double *tmp = curr;
      curr        = recv_buf;
      recv_buf    = tmp;
    }
  }

  double t_end      = MPI_Wtime();
  double local_time = t_end - t_start;
  double max_time   = 0.0;
  // υπολογισμος μεγιστου χρονου συγκεντρωνοντας ολους τους χρονους απο τις διεργασιες
  MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    printf("  KNN computation time: %.4f s\n", max_time);
  }

  // συγκεντρωση και εγγραφη σε .mat αν εχει δοθει output file
  int write_err = 0;
  if (out) {
    for (int64_t i = 0; i < m * k; i++) {
      best_dist[i] = sqrt(best_dist[i]);
    }

    int64_t *all_idx  = NULL;
    double  *all_dist = NULL;
    int *counts = NULL;
    int *displs = NULL;

    if (rank == 0) {
      all_idx  = malloc((size_t)n * k * sizeof(int64_t));
      all_dist = malloc((size_t)n * k * sizeof(double));
      counts   = malloc((size_t)p * sizeof(int));
      displs   = malloc((size_t)p * sizeof(int));

      if (!all_idx || !all_dist || !counts || !displs) {
        fprintf(stderr, "rank 0: out of memory for gather buffers\n");
        MPI_Abort(MPI_COMM_WORLD, 4);
      }

      int offset = 0;
      for (int r = 0; r < p; r++) {
        int64_t r_first = n * r / p;
        int64_t r_m     = n * (r + 1) / p - r_first;
        counts[r] = (int)(r_m * k);
        displs[r] = offset;
        offset   += counts[r];
      }
    }

    // συγκεντρωση στην 0 
    int send_count = (int)(m * k);
    MPI_Gatherv(best_idx,  send_count, MPI_INT64_T,
                all_idx,   counts, displs, MPI_INT64_T,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(best_dist, send_count, MPI_DOUBLE,
                all_dist,  counts, displs, MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    
    // τελικο γραψιμο αποτελεσματων
    if (rank == 0) {
      write_err = write_knn(out, n, k, all_idx, all_dist);
      if (!write_err) printf("  wrote %s\n", out);
      free(all_idx);
      free(all_dist);
      free(counts);
      free(displs);
    }
  }

  free(best_dist);
  free(best_idx);
  free(bufB);
  free(bufA);
  free(D);
  free(normY);
  free(normX);
  free(X);

  MPI_Finalize();
  return write_err ? 1 : 0;
}
