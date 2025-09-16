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

 

/**
 *  === SERIAL VERSION OF THE ALGORITHM === 
 * 
 * @file suffix_array_seq.c
 * @brief This program solves the Suffix Array Problem using a sequential approach.
 * 
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include "sa_utils.h"

#define DIM 512


int *str;        // input string converted to integers
int *rank_arr;   // inverse of suffix array
int *pos;        // suffix array
int *cnt;        // counting array
int *next_arr;   // next bucket start positions
bool *bh;        // bucket head flags
bool *b2h;       // temporary bucket head flags
int *height;     // LCP array


/** @brief Comparator for qsort: order suffixes by their first character.
 *  @param a Pointer to the first suffix start index (const int*).
 *  @param b Pointer to the second suffix start index (const int*).
 *  @return Negative/zero/positive as str[*a] < = > str[*b].
 *  @note Used only for the initial SA ordering by first character.
 */

int compare_first_char(const void *a, const void *b) {
    int ia = *(const int*)a;
    int ib = *(const int*)b;
    return str[ia] - str[ib];
}
 

/** @brief Build the suffix array with the sequential Manber–Myers algorithm (bucket refinement).
 *
 *  @param n Length of the input string (number of suffixes).
 *   
 */ 

void suffixSort(int n){

    for (int i=0; i<n; ++i){
        pos[i] = i;
    }
    
    qsort(pos, n, sizeof(int), compare_first_char);

    for (int i=0; i<n; ++i){
        bh[i] = i == 0 || str[pos[i]] != str[pos[i-1]];
        b2h[i] = false;
    }

    for (int h = 1; h < n; h <<= 1){
        int buckets = 0;
        for (int i=0, j; i < n; i = j){
            j = i + 1;
        
            while (j < n && !bh[j]) j++;
            next_arr[i] = j; 
            buckets++;
        }
        if (buckets == n) break;

        for (int i = 0; i < n; i = next_arr[i]){
            cnt[i] = 0;
            for (int j = i; j < next_arr[i]; ++j){
                rank_arr[pos[j]] = i;
            }
        }

        cnt[rank_arr[n - h]]++;        
        b2h[rank_arr[n - h]] = true;    

        for (int i = 0; i < n; i = next_arr[i]){
            for (int j = i; j < next_arr[i]; ++j){
                int s = pos[j] - h;
                if (s >= 0){
                    int head = rank_arr[s];
                    rank_arr[s] = head + cnt[head]++;
                    b2h[rank_arr[s]] = true;
                }
            }

            for (int j = i; j < next_arr[i]; ++j){
                int s = pos[j] - h;
                if (s >= 0 && b2h[rank_arr[s]]){
                    for (int k = rank_arr[s]+1; !bh[k] && b2h[k]; k++) b2h[k] = false;
                }
            }
        }

        for (int i=0; i<n; ++i){
            pos[rank_arr[i]] = i;
            bh[i] = bh[i] || b2h[i];  
        }
    }
    for (int i=0; i<n; ++i){
        rank_arr[pos[i]] = i;
    }
}


/** @brief Compute the LCP array (Kasai’s algorithm) from SA and inverse ranks.
 *  @param n Length of the input text (number of suffixes).
 *  @return void
 */

void getHeight(int n){
    for (int i=0; i<n; ++i) rank_arr[pos[i]] = i;
    height[0] = 0;
    for (int i=0, h=0; i<n; ++i){
        if (rank_arr[i] > 0){
            int j = pos[rank_arr[i]-1];
            while (i + h < n && j + h < n && str[i+h] == str[j+h]) h++;
            height[rank_arr[i]] = h;
            if (h > 0) h--;
        }
    }
}

/** @brief Find the longest repeated substring (LRS) using the LCP/SA and print it.
 *  @param n Length of the input text (number of suffixes).
 *  @return Length (in characters) of the LRS.
 */

int find_longest_repeated_substring(int n) {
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
        int chars_to_print = max_lcp > 100 ? 100 : max_lcp;
        for (int i = 0; i < chars_to_print; i++) {
            printf("%c", (char)str[pos[max_pos] + i]);
        }
        if (max_lcp > 100) printf("...[truncated]");
        printf("\n");
    } else {
        printf("Substring: \n");
    }
    
    return max_lcp;
}

/** @brief Program entry point for the sequential Manber–Myers suffix-array tool.
 *  @param argc Argument count.
 *  @param argv Arguments:
 *               argv[1] = input file path,
 *               argv[2] = optional optimization level (-O0..-O3 as integer tag).
 *  @return 0 on success, non-zero on error.
 */

int main(int argc, char *argv[]) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <input_file> [optimization_level]\n", argv[0]);
        return 1;
    }
    
    char *input_filename = argv[1];
    int opt = (argc >= 3) ? atoi(argv[2]) : 0;
    
    printf("Processing file: %s\n", input_filename);
    printf("Optimization level: %d\n", opt);
    printf("Algorithm type: Sequential Manber-Myers\n");
    
    clock_t start_total = clock();
    clock_t start_creation = clock();
    
    char *inputBuf;
    long n = readFile(input_filename, &inputBuf);
    
    printf("Input size: %ld bytes\n", n);
    
    str = (int*) malloc(n * sizeof(int));
    rank_arr = (int*) malloc(n * sizeof(int));
    pos = (int*) malloc(n * sizeof(int));
    cnt = (int*) malloc(n * sizeof(int));
    next_arr = (int*) malloc(n * sizeof(int));
    bh = (bool*) malloc(n * sizeof(bool));
    b2h = (bool*) malloc(n * sizeof(bool));
    height = (int*) malloc(n * sizeof(int));
    
    if (!str || !rank_arr || !pos || !cnt || !next_arr || !bh || !b2h || !height) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }
    
    for (int i = 0; i < n; ++i) {
        str[i] = (unsigned char) inputBuf[i];
    }
    free(inputBuf);

    clock_t end_creation = clock();
    
    clock_t start_build_sa = clock();
    
    suffixSort((int)n);

    clock_t end_build_sa = clock();
    
    getHeight((int)n);
    
    int max_lcp = find_longest_repeated_substring((int)n);

    clock_t end_total = clock();
    
    double creation_time = ((double)(end_creation - start_creation)) / CLOCKS_PER_SEC;
    double build_sa_time = ((double)(end_build_sa - start_build_sa)) / CLOCKS_PER_SEC;
    double total_time = ((double)(end_total - start_total)) / CLOCKS_PER_SEC;
    
 
    printf("\n=== Performance Results ===\n");
    printf("Creation time: %.6f seconds\n", creation_time);
    printf("Suffix Array build time: %.6f seconds\n", build_sa_time);
    printf("Total time: %.6f seconds\n", total_time);
    
    printPARToCSV_SEQ((int)n, creation_time, build_sa_time, total_time, opt);
    writeResultsToFileSEQ(input_filename, (int)n, max_lcp, opt);
    
    free(str);
    free(rank_arr);
    free(pos);
    free(cnt);
    free(next_arr);
    free(bh);
    free(b2h);
    free(height);
    
    return 0;
}