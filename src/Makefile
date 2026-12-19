CC     = mpicc
CFLAGS ?= -O3 -Wall
LDLIBS  = -lmatio -lopenblas -lm

part1: part1.c knn_kernel.c knn_kernel.h knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ part1.c knn_kernel.c knnio.c $(LDLIBS)

clean:
	rm -f part1
.PHONY: clean
