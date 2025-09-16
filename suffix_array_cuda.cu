/*
 * Course: High Performance Computing 2023/2024
 *
 * Lecturer: Francesco Moscato	fmoscato@unisa.it
 *

 * Author:
 * Borrelli Lorenzo		0622702431		l.borrelli11@studenti.unisa.it
 *
 *
 * Students shall provide a parallel version of the Manber-Myers algorithm with OpenMP and
 * Cuda approaches, comparing results with a known solution on single-processing node.
 * Results and differences shall be discussed for inputs of different sizes.
 * 
 * 
 * Copyright (C) 2024 - All Rights Reserved
 *
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of
 * the GNU General Public License as published by the Free Software Foundation, either version
 * 3 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
 * without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with ContestOMP.
 * If not, see <https://www.gnu.org/licenses/gpl-3.0.html>.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include "sa_utils.h"

#define DIM 512

#ifndef CHECK_CUDA
#define CHECK_CUDA(stmt)                                                     \
    do {                                                                     \
        cudaError_t err = (stmt);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                    cudaGetErrorString(err), __FILE__, __LINE__);            \
            exit(1);                                                         \
        }                                                                    \
    } while (0)
#endif

// Suddivisione del SA tra blocchi e numero thread interni per ogni blocco
static const int RUN_INIT = 1024;
static const int MERGE_BLOCK_THREADS = 512;

typedef struct {
    int x, y;
} int2_t;

typedef struct {
    unsigned char *data;
    size_t size;
    size_t capacity;
} buffer_t;

/** @brief Swap two integer pointer addresses.
 *  @param a Pointer to the first integer pointer.
 *  @param b Pointer to the second integer pointer.
 *  @return void
 */

// Funzione utilizzata nel main per scambiare i puntatori dell'array di input con quello di output
void swap_int_ptr(int** a, int** b) {
    int* temp = *a;
    *a = *b;
    *b = temp;
}

/** @brief Construct a device-side int2_t structure.
 *  @param x First integer component.
 *  @param y Second integer component.
 *  @return int2_t structure with fields (x,y).
 */
__device__ __forceinline__
int2_t make_int2_device(int x, int y) {
    int2_t result;
    result.x = x;
    result.y = y;
    return result;
}

/** @brief Lexicographic comparison of two triples (r1,r2,index).
 *  @param r1a First key component of element A.
 *  @param r2a Second key component of element A.
 *  @param ia  Index component of element A.
 *  @param r1b First key component of element B.
 *  @param r2b Second key component of element B.
 *  @param ib  Index component of element B.
 *  @return true if (r1a,r2a,ia) < (r1b,r2b,ib), false otherwise.
 */

__device__ __forceinline__
bool less_triple(int r1a, int r2a, int ia, int r1b, int r2b, int ib) {
    // Confronto (r1, r2, i) per stabilità deterministica
    if (r1a != r1b) return r1a < r1b;
    if (r2a != r2b) return r2a < r2b;
    return ia < ib;
}

/** @brief For each element build key triples (r1,r2,idx) for prefix-doubling at distance k.
 *  @param d_rank  Device array of current ranks (length n+1 with sentinel -1).
 *  @param n       Number of suffixes / text length.
 *  @param k       Doubling offset (1,2,4,...).
 *  @param d_r1    [out] Device array of first key component (rank[i]+1; leaving sentinel value mapped to 0).
 *  @param d_r2    [out] Device array of second key component (rank[i+k]+1; sentinel->0).
 *  @param d_idx   [out] Device array of suffix indices (i).
 *  @return void
 */


// Creazione parallela delle chiavi (r1, r2, idx) per ogni suffisso i.

__global__ void k_build_keys(const int * __restrict__ d_rank, int n, int k,
                             int * __restrict__ d_r1,   // __restrict__ to avoid overlap
                             int * __restrict__ d_r2,
                             int * __restrict__ d_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r1 = d_rank[i];
    int r2 = (i + k < n) ? d_rank[i + k] : -1;
    d_r1[i] = r1 + 1;          // -1 -> 0
    d_r2[i] = (r2 == -1 ? 0 : (r2 + 1));
    d_idx[i] = i;
}


/** @brief Iterative merge sort on RUN_INIT(1024) elements in shared memory (stable merge) with one thread.
 *  @param d_r1_in   Device input array: first key component.
 *  @param d_r2_in   Device input array: second key component.
 *  @param d_idx_in  Device input array: suffix indices.
 *  @param d_r1_out  [out] Device output array: first key, run-sorted.
 *  @param d_r2_out  [out] Device output array: second key, run-sorted.
 *  @param d_idx_out [out] Device output array: indices, run-sorted.
 *  @param n         Total number of suffixes.
 */


// Ogni thread ordina la sua run da 1024 elementi ciascuna con un mergesort iterativo in memoria condivisa
// memoria condivisa divisa in 6 array di 1024 elementi ciascuno. Molto piu veloce della globale.
// La sua dimensione viene passata al lancio del kernel come terzo parametro `<<<. , ., shmem_bytes>>>`

// __restrict__ to avoid overlap
__global__ void k_sort_runs_init(const int * __restrict__ d_r1_in,  // Primo componente delle chiavi (rank[i]+1).
                                 const int * __restrict__ d_r2_in,  // Secondo componente delle chiavi (rank[i+k]+1).
                                 const int * __restrict__ d_idx_in, // terzo componente delle chiavi (indice i).
                                 int * __restrict__ d_r1_out,   // Pointers used for output in global memory;
                                 int * __restrict__ d_r2_out,
                                 int * __restrict__ d_idx_out,
                                 int n)
{
    // Shared memory allocation for the block
    extern __shared__ int smem[];

    // Divide the shared memory in 6 arrays of RUN_INIT elements each
    // 1. `a_r1`, `a_r2`, `a_idx` that compose the current key for each element, so we can work with it.
    // 2. `b_r1`, `b_r2`, `b_idx` temporary buffer where we write the results of partial merges during local mergesort

    // Array per allocare in shared memory
    int *a_r1  = smem;              // Array contenente la prima key di ogni suffisso dei 1024 di questa run
    int *a_r2  = a_r1  + RUN_INIT;  // Array contenente la seconda key di ogni suffisso dei 1024 di questa run
    int *a_idx = a_r2  + RUN_INIT;  // Array contenente l'indice di ogni suffisso dei 1024 di questa run

    int *b_r1  = a_idx + RUN_INIT;  
    int *b_r2  = b_r1  + RUN_INIT;
    int *b_idx = b_r2  + RUN_INIT;
    int run_id = blockIdx.x;

    // Global starting index of the run that this block must sort.
    int start = run_id * RUN_INIT;
    if (start >= n) return;

    // `len` is the actual length of the run. Normally = RUN_INIT, but for the last run, `len = n - start`. 
    int len = n - start;
    if (len > RUN_INIT) len = RUN_INIT;


    if (threadIdx.x == 0) {

        // Copiando run dalla global memory(d_r*_in) a shared memory (a_r*) per velocizzare

        for (int t=0; t<len; ++t) {
            a_r1[t]  = d_r1_in[start + t];
            a_r2[t]  = d_r2_in[start + t];
            a_idx[t] = d_idx_in[start + t];
        }

        // Merge sort iterativo fatto da un solo thread (threadIdx.x==0) sulla run di 1024 elementi
        // Funziona a raddoppio della dimensione delle sottorun (width) da 1,2,4,... fino a 1024

        for (int width = 1; width < len; width <<= 1) {
            for (int i = 0; i < len; i += 2*width) {    // Each iteration merges two runs of size `width`
                int L = i;                              // Left run start
                int M = min(i + width, len);            // Left run end = Right run start
                int R = min(i + 2*width, len);          // Right run end  

                int p = L;                              // Left run cursor
                int q = M;                              // Right run cursor
                int w = L;                              // Write cursor in b_*


                // Ordinamento: compares the current element of the left part with that of the
                // right part using less_triple (sorts by (r1, r2, idx)), writes the smaller in b_*, and advances
                // the corresponding index (p or q). Always advances w.
                // We keep two pointers (p in the left half, q in the right half) and compare one
                // element at a time, copying the smaller one to the output and advancing p or q.

                while (p < M && q < R) {
                    if (less_triple(a_r1[p], a_r2[p], a_idx[p],
                                    a_r1[q], a_r2[q], a_idx[q])) {
                        b_r1[w] = a_r1[p]; b_r2[w] = a_r2[p]; b_idx[w] = a_idx[p]; ++p;
                    } else {
                        b_r1[w] = a_r1[q]; b_r2[w] = a_r2[q]; b_idx[w] = a_idx[q]; ++q;
                    }
                    ++w;
                }

                // Copy any remaining elements from the left or right run inside b_*, the temporary buffer.
                while (p < M) { b_r1[w] = a_r1[p]; b_r2[w] = a_r2[p]; b_idx[w] = a_idx[p]; ++p; ++w; }
                while (q < R) { b_r1[w] = a_r1[q]; b_r2[w] = a_r2[q]; b_idx[w] = a_idx[q]; ++q; ++w; }
            } 

            // After merging runs of size `width`, we copy the results from b_* back to a_*
            // to prepare for the next iteration where we will use a_* as input and b_* as output.
            for (int t=0; t<len; ++t) {
                int tr1=b_r1[t], tr2=b_r2[t], tidx=b_idx[t];
                a_r1[t]=tr1; a_r2[t]=tr2; a_idx[t]=tidx;
            }
        }
                
        // Main merge loop ends here. Now a_* contains the sorted run so we copy it back to global memory
        //d_*_out at position [start, start+len), to make it visible to the rest of the program/next kernels.
        for (int t=0; t<len; ++t) {
            d_r1_out[start + t]  = a_r1[t];
            d_r2_out[start + t]  = a_r2[t];
            d_idx_out[start + t] = a_idx[t];
        }
    }
}







/** @brief Merge-path binary search to partition two sorted runs for parallel merge using 512 threads per block.
 *  @param r1A  First-key array for left run A.
 *  @param r2A  Second-key array for left run A.
 *  @param iA   Index array for left run A.
 *  @param lenA Length of run A.
 *  @param r1B  First-key array for right run B.
 *  @param r2B  Second-key array for right run B.
 *  @param iB   Index array for right run B.
 *  @param lenB Length of run B.
 *  @param diag Global diagonal to split (0..lenA+lenB).
 *  @return int2_t with fields (x=a, y=b) giving the partition indices in A and B such that a+b=diag.
 */




// ============================================================================
// Questa funzione prendendo in input diag_lo and diag_hi (i confini della fetta di output
// per il thread corrente) cerca tra le coppie (a,b) con a+b=diag usando la ricerca binaria,
// per trovare la coppia ottimale (a,b) che divide le due run A e B in modo che il merge 
// rispetta l'ordinamento less_triple(A[a], B[b-1]) e less_triple(B[b], A[a-1]).

// immagina la "matrice" del merge A x B, dove righe = A e colonne = B.
// La diagonale 'diag' attraversa tutte le coppie (a,b) con a+b=diag.
// Noi tra queste coppie nella diagonale che formano diag elementi cerchiamo quella ottimale

// Infine merge_path_search restituisce (a,b), il numero di elementi da prendere da A e B
// ============================================================================


__device__ __forceinline__
int2_t merge_path_search(
                       const int *r1A, const int *r2A, const int *iA, int lenA, // key arrays and length of run A
                       const int *r1B, const int *r2B, const int *iB, int lenB, // key arrays and length of run B
                       int diag // indice nell'array globale unificato A+B (0..lenA+lenB)
                    ) {

    // low/high limitano la ricerca binaria su 'a' (quanti elementi vengono da A)
    int low = max(0, diag - lenB); // lower limit of the binary search
    int high = min(diag, lenA);    // upper limit of the binary search

    // Ricerca binaria su 'a' (da 0..lenA), mentre 'b' = diag - a.
    // Scegliamo la coppia (a,b) sulla diagonale a+b=diag tale che
    // tutti i primi 'diag' elementi siano i più piccoli possibili (ordine stabile),
    // usando il confronto less_triple su (r1,r2,idx).

    while (low < high) {          
        int a = (low + high) >> 1; // candidato a preso in mezzo (>>1 is division by 2)
        int b = diag - a;          // di conseguenza 'b' da B per mantenere a+b=diag


    // Cerchiamo l'intervallo [low, high) in cui si trova il punto di partizione ottimale (a,b)
    // ovvero il punto in cui tutti gli elementi a sinistra della diagonale sono <= di quelli a destra
    // Se A[a] è "più piccolo" (less_triple) di B[b-1], significa che possiamo
    // avanzare di 1 nella run A (spostare 'low' in su) per raggiungere il punto di taglio.

        // Controllo se A[a] < B[b-1]
        if (a < lenA && b > 0 &&   
            less_triple(r1A[a], r2A[a], iA[a], r1B[b-1], r2B[b-1], iB[b-1])) {  
            low = a + 1;   // Se si, possiamo prendere più elementi da A

        // Altrimenti, possiamo spostare il punto di partizione a sinistra per prendere meno elementi da A
        } else {
            high = a;  
        }
    }
    int a = low;        // Final number of elements taken from A  
    int b = diag - a;   // Final number of elements taken from B

    return make_int2_device(a, b);

    // Note: Being the two arrays A and B already sorted, the function returns (a, b) such that:
    // the `a` elements to take from A will be the first lexicographically in A, and the same for B.
    // In this way, the thread that will handle the next pair of runs will surely not contain values
    // greater than the previous thread. This implies that we just need to concatenate all local merges
    // in thread order to obtain the ordered pair of runs A,B.
}


/** @brief CUDA kernel: Each block merge pairs of sorted runs (width, width) into output using merge-path function.
 *  @param r1_in   Input array of first-key components.
 *  @param r2_in   Input array of second-key components.
 *  @param idx_in  Input array of suffix indices.
 *  @param r1_out  [out] Output array of first-key components (merged).
 *  @param r2_out  [out] Output array of second-key components (merged).
 *  @param idx_out [out] Output array of suffix indices (merged).
 *  @param n       Total number of elements.
 *  @param width   Run width for this pass (each pair is of size up to width + width).
 *  @return void
 */


// ============================================================================
// Kernel di merge globale: fonde le due run ordinate (sinistro A e destro B)
// in uscita, suddividendo le zone di lavoro tra i 512 thread del blocco

// Usando la funzione merge_path_search troviamo l'intervallo di output
// [diag_lo, diag_hi) per il thread corrente.

// - Per ciascun confine (diag_lo e diag_hi) troviamo la coppia (a,b) con a+b=diag
// - ottimale per il merge, usando merge_path_search.
// - Poi il thread fa un merge SEQUENZIALE locale della sua fetta ordinando gli a e b elementi trovati
// ============================================================================

__global__ void k_merge_runs(const int * __restrict__ r1_in,
                             const int * __restrict__ r2_in,
                             const int * __restrict__ idx_in,
                             int * __restrict__ r1_out,
                             int * __restrict__ r2_out,
                             int * __restrict__ idx_out,
                             int n, int width)
{
    int pair = blockIdx.x;  // Id of the pair of runs to merge
    int run = 2 * width;
    int left_start  = pair * run;   // Indice di inizio della run sinistra (A)
    if (left_start >= n) return;    // If there is no left run, nothing to do
    int left_len  = min(width, n - left_start); // Length of left run (may be < width at the end of the array)
    int right_start = left_start + left_len;    // Indice di inizio della run destra (B)
    int right_len = min(width, n - right_start);    // Length of right run (may be < width at the end of the array)
 
    // Caso limite: se non c'è la run destra B, non c'è merge: si copia semplicemente A nell' output e si esce
    if (right_len <= 0) {
      
        for (int t = threadIdx.x; t < left_len; t += blockDim.x) {
            r1_out[left_start + t]  = r1_in[left_start + t];    
            r2_out[left_start + t]  = r2_in[left_start + t];
            idx_out[left_start + t] = idx_in[left_start + t];
        }
        return;
    }

    // // Puntatori comodi alle due runs A e B
    const int *A_r1 = r1_in  + left_start;  
    const int *A_r2 = r2_in  + left_start;
    const int *A_idx= idx_in + left_start;
    const int *B_r1 = r1_in  + right_start;
    const int *B_r2 = r2_in  + right_start;
    const int *B_idx= idx_in + right_start;

    // Dimensione totale dell’output da fondere per questo blocco
    int total = left_len + right_len;
    int slice = (total + blockDim.x - 1) / blockDim.x;  // Number of elements per thread


    int diag_lo = min(threadIdx.x * slice, total);      // confine inferiore per questo thread
    int diag_hi = min(diag_lo + slice, total);          // confine superiore per questo thread

    // Using diag_lo and diag_hi (the range for current thread) in merge_path_search, we find the
    // partition points in runs A and B

    // Fornendo a merge_path_search diag_lo e diag_hi (i confini della fetta di output
    // per il thread corrente) essa cerca tra le coppie (a,b) con a+b=diag usando la ricerca binaria,
    // per trovare la coppia ottimale (a,b) che divide le due run A e B in modo che il merge
    // rispetta l'ordinamento less_triple(A[a], B[b-1]) e less_triple(B[b], A[a-1]).

    // Sulla diagonale della "matrice" A x B scegliamo le coppie a+b=diag
    // tali che i primi 'diag' elementi dell’output siano i minori possibili,
    // determinati da less_triple su (r1,r2,idx).

    int2_t lo = merge_path_search(A_r1, A_r2, A_idx, left_len,
                                B_r1, B_r2, B_idx, right_len, diag_lo);
    int2_t hi = merge_path_search(A_r1, A_r2, A_idx, left_len,
                                B_r1, B_r2, B_idx, right_len, diag_hi);

    // Intervallo per questo thread: in A da a..a_end, in B da b..b_end
    int a = lo.x; 
    int b = lo.y; 
    int a_end = hi.x; 
    int b_end = hi.y;

    // Posizione di scrittura nell’array globale per questo thread
    int out_pos = left_start + diag_lo; 


    // Merge SEQUENZIALE locale della fetta [diag_lo, diag_hi):
    // confrontiamo il minimo tra A[a] e B[b] (via less_triple su (r1,r2,idx)),
    // scriviamo in out, e avanziamo il puntatore corrispondente (a o b).
    while ((a < a_end) && (b < b_end)) {   
        
        if (less_triple(A_r1[a], A_r2[a], A_idx[a], B_r1[b], B_r2[b], B_idx[b])) {   //if a[a] < b[b]
            
            r1_out[out_pos]  = A_r1[a];
            r2_out[out_pos]  = A_r2[a];
            idx_out[out_pos] = A_idx[a];

            ++a; ++out_pos;
        } else {    // else if b[b] <= a[a]

            r1_out[out_pos]  = B_r1[b];
            r2_out[out_pos]  = B_r2[b];
            idx_out[out_pos] = B_idx[b];

            ++b; ++out_pos;
        }
    } // IF B array ended, copy all remaining elements from A (if any) to output
    while (a < a_end) {
        r1_out[out_pos]  = A_r1[a];
        r2_out[out_pos]  = A_r2[a];
        idx_out[out_pos] = A_idx[a];
        ++a; ++out_pos;
    }  // IF A array ended, copy all remaining elements from B (if any) to output
    while (b < b_end) {
        r1_out[out_pos]  = B_r1[b];
        r2_out[out_pos]  = B_r2[b];
        idx_out[out_pos] = B_idx[b];
        ++b; ++out_pos;
    }
}

/** @brief Compute the LCP array with Kasai’s algorithm.
 *  @param SA   Suffix Array of the text (permutation of 0..n-1).
 *  @param s    Input text as integer codes (length n).
 *  @param n    Text length.
 *  @param rank [out] Inverse SA: rank[i] = position of suffix i in SA (length n).
 *  @param lcp  [out] LCP array where lcp[r] = LCP(SA[r], SA[r-1]) (length n).
 *  @return void
 */

void kasai_LCP(const int* SA, const int* s, int n, int* rank, int* lcp) {
    

    for (int i = 0; i < n; ++i) rank[SA[i]] = i;
    for (int i = 0; i < n; ++i) lcp[i] = 0;
    
    int h = 0;
    for (int i = 0; i < n; ++i) {
        int r = rank[i];
        if (r == 0) {
            lcp[r] = 0;
            continue;
        }
        int j = SA[r-1];
        while (i + h < n && j + h < n && s[i + h] == s[j + h]) ++h;
        lcp[r] = h;
        if (h > 0) --h;
    }
}

/** @brief Find and print the longest repeated substring (LRS) using LCP and SA.
 *  @param lcp   LCP array (length n).
 *  @param SA_h  Suffix Array (length n).
 *  @param s     Input text as integer codes (length n).
 *  @param n     Text length.
 *  @return Length (in characters) of the longest repeated substring.
 */

int find_LRS(const int *lcp, const int *SA_h, const int *s, int n) {
    int max_lcp = 0;
    int max_pos = 0;
    
    for (int i = 1; i < n; i++) {
        if (lcp[i] > max_lcp) {
            max_lcp = lcp[i];
            max_pos = i;
        }
    }
    
    printf("Longest repeated substring length: %d\n", max_lcp);
    if (max_lcp > 0) {
        printf("Substring: ");
        int start = SA_h[max_pos];
        int chars_to_print = (max_lcp > 100) ? 100 : max_lcp;
        
        for (int i = 0; i < chars_to_print && start + i < n; i++) {
            unsigned char c = (unsigned char)s[start + i];
            printf("%c", (char)c);
        }
        
        if (max_lcp > 100) {
            printf("...[truncated]");
        }
        printf("\n");
    } else {
        printf("Substring: \n");
    }
    
    return max_lcp;
}

/** @brief Program entry point for the CUDA Manber–Myers suffix-array tool.
 *  @param argc Argument count.
 *  @param argv Arguments:
 *               argv[1] = input file path,
 *               argv[2] = optional optimization level (-O0..-O3 as integer tag).
 *  @return 0 on success, non-zero on error.
 */

int main(int argc, char** argv) {

    if (argc < 2) {
        printf("Error: suffix_array_cuda argc %d <input_file> [optimization_level]\n", argc);
        fprintf(stderr, "Usage: %s <input_file> [optimization_level]\n", argv[0]);
        return 1;
    }
    
    char *input_filename = argv[1];
    int opt = (argc >= 3) ? atoi(argv[2]) : 0;
    const char *algorithm_type = "ManberMyers_CUDA";
    
    printf("Processing file: %s\n", input_filename);
    printf("Optimization level: %d\n", opt);
    printf("Algorithm type: %s\n", algorithm_type);

    clock_t startProg = clock();
    clock_t startCreation = clock();
    char *inputBuf;
    long n = readFile(input_filename, &inputBuf);
    int *s = (int*)malloc(sizeof(int) * n);



    // Converte il file di input (caratteri) in un array di interi (valori ASCII 0..255 dei caratteri)
    for (int i = 0; i < n; ++i) s[i] = (int)(unsigned char)inputBuf[i];
    
    if (n <= 1) {
        printf("Longest repeated substring length: 0\n");
        printf("Substring: \n");
        free(inputBuf); 
        return 0;
    }
    printf("Input size: %ld bytes\n", n);



    // Inizializzazione array rank_h per primo caratter di ogni suffisso
    int *rank_h = (int*)malloc(sizeof(int) * (n + 1));
    for (int i = 0; i < n; ++i) rank_h[i] = s[i];
    rank_h[n] = -1;

    int *d_rank = NULL;
    int *d_r1_a = NULL, *d_r2_a = NULL, *d_idx_a = NULL;
    int *d_r1_b = NULL, *d_r2_b = NULL, *d_idx_b = NULL;

    CHECK_CUDA(cudaMalloc(&d_rank, sizeof(int)*(n+1)));
    CHECK_CUDA(cudaMalloc(&d_r1_a, sizeof(int)*n));
    CHECK_CUDA(cudaMalloc(&d_r2_a, sizeof(int)*n));
    CHECK_CUDA(cudaMalloc(&d_idx_a, sizeof(int)*n));
    CHECK_CUDA(cudaMalloc(&d_r1_b, sizeof(int)*n));
    CHECK_CUDA(cudaMalloc(&d_r2_b, sizeof(int)*n));
    CHECK_CUDA(cudaMalloc(&d_idx_b, sizeof(int)*n));

    // Copia l'array rank_h in d_rank su device ( la gpu )
    CHECK_CUDA(cudaMemcpy(d_rank, rank_h, sizeof(int)*(n+1), cudaMemcpyHostToDevice));

    dim3 t128;
    t128.x = 128; t128.y = 1; t128.z = 1;
    dim3 t_merge;
    t_merge.x = MERGE_BLOCK_THREADS; t_merge.y = 1; t_merge.z = 1;
    
    dim3 gridN_build;
    gridN_build.x = (n + t128.x - 1) / t128.x; gridN_build.y = 1; gridN_build.z = 1;
    
    size_t shmem_runs = (size_t)RUN_INIT * 3 * sizeof(int) * 2;

    int *SA_h = (int*)malloc(sizeof(int) * n);
    int *newRank_h = (int*)malloc(sizeof(int) * (n + 1));

    clock_t endCreation = clock();
    double durationCreation = ((double)(endCreation - startCreation)) / CLOCKS_PER_SEC;

    clock_t startSA = clock();

    for (int k = 1; k < n; k <<= 1) {
        k_build_keys<<<gridN_build, t128>>>(d_rank, n, k, d_r1_a, d_r2_a, d_idx_a);
        CHECK_CUDA(cudaDeviceSynchronize());

        int num_runs = (n + RUN_INIT - 1) / RUN_INIT;
        dim3 grid_runs;
        grid_runs.x = num_runs; grid_runs.y = 1; grid_runs.z = 1;
        dim3 block_one;
        block_one.x = 1; block_one.y = 1; block_one.z = 1;
        
        k_sort_runs_init<<<grid_runs, block_one, shmem_runs>>>(
            d_r1_a, d_r2_a, d_idx_a, d_r1_b, d_r2_b, d_idx_b, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        int width = RUN_INIT;
        int *r1_in = d_r1_b, *r2_in = d_r2_b, *idx_in = d_idx_b;
        int *r1_out = d_r1_a, *r2_out = d_r2_a, *idx_out = d_idx_a;

        while (width < n) {
            int num_pairs = (n + 2*width - 1) / (2*width); 
            dim3 grid_pairs;
            grid_pairs.x = num_pairs; grid_pairs.y = 1; grid_pairs.z = 1;
            
            k_merge_runs<<<grid_pairs, t_merge>>>(  
                r1_in, r2_in, idx_in, r1_out, r2_out, idx_out, n, width);
            CHECK_CUDA(cudaDeviceSynchronize());
            
            swap_int_ptr(&r1_in, &r1_out);
            swap_int_ptr(&r2_in, &r2_out);
            swap_int_ptr(&idx_in, &idx_out);
            width <<= 1;
        }
        // Copia l'array idx_in (SA) dalla device GPU all'host CPU
        CHECK_CUDA(cudaMemcpy(SA_h, idx_in, sizeof(int)*n, cudaMemcpyDeviceToHost));

        // AGGIORNAMENTO RANK
        for (int i = 0; i < n + 1; ++i) newRank_h[i] = -1;
        newRank_h[SA_h[0]] = 0;
        int classes = 1;
        for (int i = 1; i < n; ++i) {
            int a = SA_h[i-1], b = SA_h[i];
            int a1 = rank_h[a], a2 = (a + k < n ? rank_h[a+k] : -1);
            int b1 = rank_h[b], b2 = (b + k < n ? rank_h[b+k] : -1);
            if (a1 != b1 || a2 != b2) ++classes;
            newRank_h[b] = classes - 1;
        }
        
        for (int i = 0; i < n; ++i) rank_h[i] = newRank_h[i];
        rank_h[n] = -1;
        CHECK_CUDA(cudaMemcpy(d_rank, rank_h, sizeof(int)*(n+1), cudaMemcpyHostToDevice));

        if (classes == n) break;
    }

    clock_t endSA = clock();
    double durationSA = (double)(endSA - startSA) / CLOCKS_PER_SEC;

    int *rank_tmp = (int*)malloc(sizeof(int) * n);
    int *lcp = (int*)malloc(sizeof(int) * n);
    kasai_LCP(SA_h, s, n, rank_tmp, lcp);

    int bestLen = find_LRS(lcp, SA_h, s, n);
    clock_t endProg = clock();
    double durationProg = ((double)(endProg - startProg)) / CLOCKS_PER_SEC;

    printf("\n=== Performance Results ===\n");
    printf("Creation time: %.6f seconds\n", durationCreation);
    printf("Suffix Array construction time: %.6f seconds\n", durationSA);
    printf("Total time: %.6f seconds\n", durationProg);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int cuda_threads = MERGE_BLOCK_THREADS;

    printPARToCSV_SA(n, cuda_threads, durationCreation, durationSA, 
                     durationProg, opt, algorithm_type);
    writeResultsToFileSA(input_filename, n, bestLen, cuda_threads, opt, algorithm_type);

    CHECK_CUDA(cudaFree(d_rank));
    CHECK_CUDA(cudaFree(d_r1_a));
    CHECK_CUDA(cudaFree(d_r2_a));
    CHECK_CUDA(cudaFree(d_idx_a));
    CHECK_CUDA(cudaFree(d_r1_b));
    CHECK_CUDA(cudaFree(d_r2_b));
    CHECK_CUDA(cudaFree(d_idx_b));
    free(s);
    free(rank_h);
    free(SA_h);
    free(newRank_h);
    free(rank_tmp);
    free(lcp);
    free(inputBuf);
    return 0;
}