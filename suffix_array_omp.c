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
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include <sys/stat.h>
#include <sys/types.h>
#include "sa_utils.h"

static int *SA;         // suffix array (pos)
static int *rankv;      // rank[i]
static int *new_rank;   // next ranks
static int *idx;        // index arrays
static int *tmp_idx;    // temp index arrays
static int *key1;       // rank[i]
static int *key2;       // rank[i+h] (+1 sentinel 0)
static int *height;     // LCP (Kasai)
static int *text;       // input as 0..255      


// ===================== Parallel stable radix =====================
// We implement a parallel stable radix pass on 32-bit keys using 16-bit digits.
// Two passes (shift=0 and shift=16) make a stable sort by that key.
// Then we do it twice per doubling step: first by key2, then by key1.

#define RADIX_BITS 16
#define BINS (1u << RADIX_BITS) // Value range for each digit (2^16=65536)

/** @brief Comparator for qsort: order suffixes by the first character.
 *  @param a Pointer to the first suffix start index (const int*).
 *  @param b Pointer to the second suffix start index (const int*).
 *  @return Negative/zero/positive if text[*a] is less than / equal to / greater than text[*b].
 */

static int compare_first_char(const void *a, const void *b) {
    int ia = *(const int*)a;
    int ib = *(const int*)b;
    return text[ia] - text[ib];
}

/** @brief One stable OpenMP radix pass on 32-bit keys using a 16-bit digit.
 *  @param in_idx  Input index array (positions into @p key).
 *  @param out_idx Output index array (stable reordered indices).
 *  @param key     Key array (one 32-bit key per text position).
 *  @param n       Number of elements to process.
 *  @param shift   Bit shift of the 16-bit digit to extract (e.g., 0 or 16).
 *  @return void
 */

static void radix_pass_parallel(const int *in_idx, int *out_idx,
                                const int *key, int n, unsigned shift)
{
    const int num_threads = omp_get_max_threads();

    // Allocate per-thread histograms and bases
    // hist[t][bin] counts how many items in thread t have this bin.
    // base[t][bin] is the starting offset within the global range for thread t for this bin.

    size_t tbins = (size_t)num_threads * (size_t)BINS;  // total bins for all threads, max 16*65536. size_t avoids overflow
    int *hist = (int*)calloc(tbins, sizeof(int));       // per-thread histograms
    int *base = (int*)malloc(tbins * sizeof(int));      // serves as per-thread base offsets
    int *gcount = (int*)malloc(BINS * sizeof(int));     // global count for each bin
    int *goff   = (int*)malloc(BINS * sizeof(int));     // global offset for each bin
    if (!hist || !base || !gcount || !goff) {
        fprintf(stderr, "Out of memory in radix pass\n");
        exit(1);
    }
    // 1) build per-thread histograms
    #pragma omp parallel
    {
        int tid = omp_get_thread_num(); // Each thread obtains its ID
        int T = num_threads;            // Total number of threads
        int chunk = (n + T - 1) / T;    // Chunk size for each thread
        int start = tid * chunk;
        int end = start + chunk;
        if (end > n) end = n;

        int *h = hist + (size_t)tid * BINS; // Pointer to this thread's private histogram
        for (int i = start; i < end; ++i) {

            // Calculating at which bin the key belongs. shift is the parameter that indicates which digit we are
            // considering (0 or 16). "& Bins-1u" corresponds to & 0xFFFF, a mask to remove the undesired 16 bits.
            unsigned bin = (unsigned)(key[in_idx[i]] >> shift) & (BINS - 1u);
            h[bin] += 1;    // increment the count for this bin in the thread's histogram
        }
    }

    // 2) reduce histograms into global counts and offsets
    #pragma omp parallel for schedule(static)   // loop is partitioned among the preset number of threads
    for (int b = 0; b < (int)BINS; ++b) {       // each thread receives a subset of b values (bins) 
        int sum = 0;           
        // summing the counts for this bin b across all threads' histograms
        for (int t = 0; t < num_threads; ++t) { 
            sum += hist[(size_t)t * BINS + b];  // add the global count for this bin
        }
        gcount[b] = sum;    // store the global count for this bin
    }

    // 3) global exclusive prefix sum
    // goff[b] is the global starting offset for bucket b in the output array
    // This is done sequentially (BINS=65536) for negligible time.
    int total = 0;
    for (int b = 0; b < (int)BINS; ++b) {
        int c = gcount[b];  // number of items in bin b
        goff[b] = total;    // bin b range starts at total
        total += c;         // updating "total" for the next bin
    }

    // 4) per-thread base offsets: base[tid][bin] = goff[bin] + sum_{u<tid} hist[u][bin]
    // Assigning each thread a disjoint sub-range of bucket b in the output array, to write without conflicts.
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)BINS; ++b) {
        int offset = goff[b];   // starting offset for bin b
        for (int t = 0; t < num_threads; ++t) {
            int count = hist[(size_t)t * BINS + b]; // number of items in bin b for thread t
            base[(size_t)t * BINS + b] = offset;    // base is the starting position for thread t in bin b
            offset += count;                        // increment offset for the next thread
        }
    }

    // 5) scatter the input indices into output positions using per-thread bases
    // Each thread processes its chunk and uses its own base array.
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int T = num_threads;
        int chunk = (n + T - 1) / T;        // Chunk size for each thread
        int start = tid * chunk;            // Starting index for this thread
        int end = start + chunk;            // Ending index for this thread
        if (end > n) end = n;

        int *mybase = base + (size_t)tid * BINS;    // Pointer to this thread's base array

        for (int i = start; i < end; ++i) {         // Processing index within the thread's chunk

            // Extract the "digit" (bucket) of the current key (16 bits selected by 'shift')
            unsigned bin = (unsigned)(key[in_idx[i]] >> shift) & (BINS - 1u);

            int pos = mybase[bin]++; // Get the next position in the output array for this bin incrementing the base
            out_idx[pos] = in_idx[i];// Write the input index to the output array at the computed position
        }
    }

    free(hist);
    free(base);
    free(gcount);
    free(goff);
}


/** @brief Stable parallel radix sort of 32-bit keys (two 16-bit passes).
 *  @param in_idx  Input indices to be sorted by @p key.
 *  @param out_idx Output indices sorted by @p key (stable).
 *  @param key     Key array (one 32-bit key per position).
 *  @param n       Number of elements.
 *  @return void
 */

static void radix_sort_by_key_parallel(const int *in_idx, int *out_idx,
                                       const int *key, int n)
{
    // two passes: low 16 bits, then high 16 bits (stable)
    int *tmp = (int*)malloc(n * sizeof(int));
    if (!tmp) { fprintf(stderr, "Out of memory\n"); exit(1); }

    // pass 1: shift 0
    radix_pass_parallel(in_idx, tmp, key, n, 0u);
    // pass 2: shift 16
    radix_pass_parallel(tmp, out_idx, key, n, 16u);

    free(tmp);
}


/** @brief Build the suffix array with parallel Manber–Myers (doubling) using OpenMP.
 *  @param n Length of the input text.
 *  @return void
 */

static void build_suffix_array(int n)
{
	if (n <= 0) {
		fprintf(stderr, "Invalid input size %d\n", n);
		exit(1);
	}

    // init SA and ranks from first character
    SA       = (int*)malloc(n * sizeof(int));
    rankv    = (int*)malloc(n * sizeof(int));
    new_rank = (int*)malloc(n * sizeof(int));
    idx      = (int*)malloc(n * sizeof(int));
    tmp_idx  = (int*)malloc(n * sizeof(int));
    key1     = (int*)malloc(n * sizeof(int));
    key2     = (int*)malloc(n * sizeof(int));
    if (!SA || !rankv || !new_rank || !idx || !tmp_idx || !key1 || !key2) {
        fprintf(stderr, "Out of memory\n");
        exit(1);
    }

    
    // Initial order by first character using qsort (same as sequential version)
    for (int i = 0; i < n; ++i) {
        SA[i] = i;
    }
    qsort(SA, n, sizeof(int), compare_first_char);

    // Initial rank by first char
    int r = 0;
    rankv[SA[0]] = 0;
    for (int k = 1; k < n; ++k) {
        if (text[SA[k]] != text[SA[k-1]]) r++;
        rankv[SA[k]] = r;
    }

    // doubling cycle that stops when ranks are all distinct (r == n-1)
    
    for (int h = 1; r < n - 1; h <<= 1) {
        // 1) form keys and idx
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            key1[i] = rankv[i];
            key2[i] = (i + h < n) ? (rankv[i + h] + 1) : 0; // +1 so 0 is sentinel
            idx[i]  = i;
        }

            // 2) stable sort by key2 into tmp_idx
            radix_sort_by_key_parallel(idx, tmp_idx, key2, n);
            // 3) stable sort by key1 into SA
            radix_sort_by_key_parallel(tmp_idx, SA, key1, n);

            // 4) rebuild ranks (sequential scan—cheap and deterministic)
            new_rank[SA[0]] = 0;
            r = 0;
            for (int k = 1; k < n; ++k) {
                int i = SA[k], j = SA[k-1];
                if (key1[i] != key1[j] || key2[i] != key2[j]) ++r;
                new_rank[i] = r;
            }
            // swap rank arrays
            int *tmp = rankv; rankv = new_rank; new_rank = tmp;
        }
    }


/** @brief Compute the LCP array (Kasai’s algorithm) from SA and inverse ranks.
 *  @param n Length of the input text (number of suffixes).
 *  @return void
 */

static void kasai_lcp(int n)
{
    height = (int*)malloc(n * sizeof(int));
    if (!height) { fprintf(stderr, "Out of memory\n"); exit(1); }

    height[0] = 0;
    int h = 0;
    for (int i = 0; i < n; ++i) {
        int rpos = rankv[i];
        if (rpos == 0) { height[0] = 0; continue; }
        int j = SA[rpos - 1];
        while (i + h < n && j + h < n && text[i + h] == text[j + h]) h++;
        height[rpos] = h;
        if (h > 0) h--;
    }
}

/** @brief Find the longest repeated substring (LRS) using SA/LCP and print it.
 *  @param n Length of the input text (number of suffixes).
 *  @return Length (in characters) of the LRS.
 */


int find_LRS(int n) {
    int max_lcp = 0;
    int max_pos = 0;
    
    for (int i = 1; i < n; i++) {
        if (height[i] > max_lcp) {
            max_lcp = height[i];
            max_pos = i;
        }
    }
    
    printf("Longest repeated substring length: %d\n", max_lcp);
    if (max_lcp > 0) {
        printf("Substring: ");
        int start = SA[max_pos]; 
        for (int i = 0; i < max_lcp && i < 100; i++) {
            printf("%c", (char)text[start + i]); 
        }
        if (max_lcp > 100) printf("...[truncated]");
        printf("\n");
    }
    
    return max_lcp;
}


/** @brief Program entry point for the OpenMP Manber–Myers suffix-array tool.
 *  @param argc Argument count.
 *  @param argv Arguments:
 *               argv[1] = input file path,
 *               argv[2] = optional number of OpenMP threads,
 *               argv[3] = optional optimization level (-O0..-O3 as integer tag).
 *  @return 0 on success, non-zero on error.
 */

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "Usage: %s <input_file> [num_threads] [optimization_level]\n", argv[0]);
        return 1;
    }
    
    char *input_filename = argv[1];
    int num_threads = (argc >= 3) ? atoi(argv[2]) : omp_get_max_threads();
    int opt = (argc >= 4) ? atoi(argv[3]) : 0;
    const char *algorithm_type = "ManberMyers_OMP";
    
    omp_set_num_threads(num_threads);
    
    double t_start = omp_get_wtime();

    printf("Processing file: %s\n", input_filename);
    printf("OpenMP threads: %d\n", num_threads);
    printf("Optimization level: %d\n", opt);

    char *buf;
    long nL = readFile(argv[1], &buf);
    if (nL <= 0) { fprintf(stderr, "Empty file\n"); return 1; }
    int n = (int)nL;

    text = (int*)malloc(n * sizeof(int));
    if (!text) { fprintf(stderr, "OOM\n"); return 1; }

    for (int i = 0; i < n; ++i) text[i] = (unsigned char)buf[i];

    double t0 = omp_get_wtime();
    build_suffix_array(n);
    double t1 = omp_get_wtime();
    kasai_lcp(n);
    
    int max_lcp = find_LRS(n);
    double t2 = omp_get_wtime();

    printf("Timing:\n");
    printf("  SA build:  %.3f s\n", t1 - t0);
    printf("  Total Time:     %.3f s\n", t2 - t0);

    double creation_time = t0 - t_start;  
    double suffix_array_construction_time = t1 - t0; 
    double total_time = t2 - t_start;     
    
    printPARToCSV_SA_OMP(n, num_threads, creation_time, suffix_array_construction_time, total_time, opt, algorithm_type);

    writeResultsToFileSA_OMP(input_filename, n, max_lcp, num_threads, opt, algorithm_type);

    free(SA);
    free(rankv);
    free(new_rank);
    free(idx);
    free(tmp_idx);
    free(key1);
    free(key2);
    free(height);
    free(text);
    return 0;
}
