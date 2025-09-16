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


#ifndef SA_UTILS_H
#define SA_UTILS_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>


void printPARToCSV_SEQ(int file_size, double creation_time, 
                       double execution_time, double total_time, int opt);

void printPARToCSV_SA_OMP(int file_size, int num_threads,
                          double creation_time, double execution_time, 
                          double total_time, int opt, const char* algorithm_type);

void printPARToCSV_SA(int file_size, int num_cuda_threads,
                      double creation_time, double execution_time, 
                      double total_time, int opt, const char* algorithm_type);

void writeResultsToFileSEQ(const char* input_filename, int file_size, 
                           int max_lcp, int opt);

void writeResultsToFileSA_OMP(const char* input_filename, int file_size, 
                              int max_lcp, int num_threads, int opt, 
                              const char* algorithm_type);

void writeResultsToFileSA(const char* input_filename, int file_size, 
                          int max_lcp, int num_cuda_threads, int opt, 
                          const char* algorithm_type);

long readFile(const char *filename, char **buffer);

#ifdef __cplusplus
}
#endif

#endif