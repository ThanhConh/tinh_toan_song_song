CC = g++
MPICC = mpicxx
CFLAGS = -std=c++11 -fopenmp -O3 -march=native -Wall

# --- OpenBLAS (system) ---
OPENBLAS_INC = /usr/include/x86_64-linux-gnu
OPENBLAS_LIB = /usr/lib/x86_64-linux-gnu

# --- AOCL-BLAS / BLIS (AMD-optimized, via conda myenv) ---
BLIS_INC = /home/cong/miniconda3/envs/myenv/include
BLIS_LIB = /home/cong/miniconda3/envs/myenv/lib

all: pWord2Vec pWord2Vec_openblas pWord2Vec_noBLAS

# Main build: AOCL-BLAS (BLIS, AMD-optimized)
pWord2Vec: pWord2Vec.cpp
	$(CC) pWord2Vec.cpp -o pWord2Vec $(CFLAGS) \
	    -I$(BLIS_INC) -L$(BLIS_LIB) -lblis \
	    -Wl,-rpath,$(BLIS_LIB)

# OpenBLAS build (system): for comparison
pWord2Vec_openblas: pWord2Vec.cpp
	$(CC) pWord2Vec.cpp -o pWord2Vec_openblas $(CFLAGS) \
	    -I$(OPENBLAS_INC) -L$(OPENBLAS_LIB) -lopenblas

# noBLAS build: plain SIMD loops, no external BLAS
pWord2Vec_noBLAS: pWord2Vec.cpp
	$(CC) pWord2Vec.cpp -o pWord2Vec_noBLAS $(CFLAGS) \
	    -D NO_BLAS_SHIM

pWord2Vec_mpi: pWord2Vec_mpi.cpp
	$(MPICC) pWord2Vec_mpi.cpp -o pWord2Vec_mpi $(CFLAGS)

clean:
	rm -rf pWord2Vec pWord2Vec_openblas pWord2Vec_noBLAS pWord2Vec_mpi
