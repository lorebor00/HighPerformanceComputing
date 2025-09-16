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


#include "sa_utils.h"
#include <stdlib.h>
#include <string.h>

#define DIM 512

// ===================== Sequential Output Functions =====================

/**
 * @brief Prints sequential information to a CSV file.
 *
 * This function prints timing information to a CSV file for the sequential version.
 *
 * @param file_size Size of the input file.
 * @param creation_time Time spent on data creation.
 * @param execution_time Time spent on the suffix array construction.
 * @param total_time Total program execution time.
 * @param opt Optimization parameter.
 * 
 */

void printPARToCSV_SEQ(int file_size, double creation_time, 
                       double execution_time, double total_time, int opt) {
    FILE *fp;
    char path[DIM];
    char mkdir_cmd[DIM * 2];
    
    sprintf(path, "Informations/SEQUENTIAL/opt%d/%d_bytes.csv", opt, file_size);
    
    sprintf(mkdir_cmd, "mkdir -p Informations/SEQUENTIAL/opt%d", opt);
    if (system(mkdir_cmd)) {}
    
    fp = fopen(path, "a+");
    if (fp == NULL) {
        perror("Error during CSV file opening");
        return;
    }
    
    fseek(fp, 0, SEEK_END);
    if (ftell(fp) == 0) {
        fprintf(fp, "Algorithm;FileSize;CreationTime;ExecutionTime;TotalTime;\n");
    }
    
    fprintf(fp, "Sequential;%d;%06f;%06f;%06f;\n", 
            file_size, creation_time, execution_time, total_time);
    
    fclose(fp);
}

/** @brief Write sequential suffix array results to a text file.
 * 
 *  @param input_filename Path of the input file processed.
 *  @param file_size      Size of the input file in bytes.
 *  @param max_lcp        Length of the longest repeated substring found.
 *  @param opt            Compiler optimization level used (-O0..-O3).
 *  @return void
 */

void writeResultsToFileSEQ(const char* input_filename, int file_size, 
                          int max_lcp, int opt) {
    FILE *outputFile;
    char outputFileName[DIM];
    char mkdir_cmd[DIM * 2];
    
    sprintf(outputFileName, "./Data_Output/SEQUENTIAL/opt%d/%d_bytes.txt", opt, file_size);
    sprintf(mkdir_cmd, "mkdir -p ./Data_Output/SEQUENTIAL/opt%d", opt);
    if (system(mkdir_cmd)) { /* ignore */ }

    outputFile = fopen(outputFileName, "w");
    if (outputFile == NULL) {
        perror("Error opening the output file");
        return;
    }

    fprintf(outputFile, "=== Suffix Array Sequential Results ===\n");
    fprintf(outputFile, "\tInput file: %s\n", input_filename);
    fprintf(outputFile, "\tFile size: %d bytes\n", file_size);
    fprintf(outputFile, "\tAlgorithm: Manber-Myers Sequential\n");
    fprintf(outputFile, "\tOptimization level: %d\n", opt);
    fprintf(outputFile, "\tMaximum LCP length: %d\n", max_lcp);

    fclose(outputFile);
}



// ===================== OpenMP Output Functions =====================


/**
 * @brief Prints OpenMP information to a CSV file.
 *
 * This function prints timing information to a CSV file for the OpenMP version.
 *
 * @param file_size Size of the input file.
 * @param num_omp_threads Number of OpenMP threads used.
 * @param creation_time Time spent on data creation.
 * @param execution_time Time spent on the suffix array construction.
 * @param total_time Total program execution time.
 * @param opt Optimization parameter.
 * 
 */

void printPARToCSV_SA_OMP(int file_size, int num_omp_threads,
                          double creation_time, double execution_time, double total_time,
                          int opt, const char* algorithm_type) {
    FILE *fp;
    char path[DIM];
    char mkdir_cmd[DIM * 2];
    
    sprintf(path, "Informations/OMP_SA/%s/opt%d/threads%d/%d_bytes.csv", 
            algorithm_type, opt, num_omp_threads, file_size);
    
    sprintf(mkdir_cmd, "mkdir -p Informations/OMP_SA/%s/opt%d/threads%d", 
            algorithm_type, opt, num_omp_threads);
    int result = system(mkdir_cmd);
    (void)result; 
    
    fp = fopen(path, "a+");
    if (fp == NULL) {
        perror("Error during CSV file opening");
        fprintf(stderr, "Cannot open file: %s\n", path);
        return;
    }
    
    fseek(fp, 0, SEEK_END);
    if (ftell(fp) == 0) {
        fprintf(fp, "Algorithm;OMPThreads;FileSize;CreationTime;ExecutionTime;TotalTime;\n");
    }
    
    fprintf(fp, "%s;%d;%d;%06f;%06f;%06f;\n", 
            algorithm_type, num_omp_threads, file_size, 
            creation_time, execution_time, total_time);
    
    fclose(fp);
}


/** @brief Write OpenMP results to a text file.
 *  @param input_filename Path of the input file processed.
 *  @param file_size      Size of the input file in bytes.
 *  @param max_lcp        Length of the longest repeated substring found.
 *  @param opt            Compiler optimization level used (-O0..-O3).
 *  @return void
 */

void writeResultsToFileSA_OMP(const char* input_filename, int file_size, int max_lcp,
                              int num_omp_threads, int opt, const char* algorithm_type) {
    FILE *outputFile;
    char outputFileName[DIM];
    char mkdir_cmd[DIM * 2];
    
    sprintf(outputFileName, "./Data_Output/OMP_SA/%s/opt%d/threads%d/%d_bytes.txt", 
            algorithm_type, opt, num_omp_threads, file_size);

    sprintf(mkdir_cmd, "mkdir -p ./Data_Output/OMP_SA/%s/opt%d/threads%d", 
            algorithm_type, opt, num_omp_threads);
    int result = system(mkdir_cmd);
    (void)result;

    outputFile = fopen(outputFileName, "w");

    if (outputFile == NULL) {
        perror("Error opening the output file");
        return;
    }

    fprintf(outputFile, "=== Suffix Array OpenMP Results ===\n");
    fprintf(outputFile, "\tInput file: %s\n", input_filename);
    fprintf(outputFile, "\tFile size: %d bytes\n", file_size);
    fprintf(outputFile, "\tAlgorithm: %s\n", algorithm_type);
    fprintf(outputFile, "\tOptimization level: %d\n", opt);
    fprintf(outputFile, "\tOpenMP threads: %d\n", num_omp_threads);
    fprintf(outputFile, "\tMaximum LCP length: %d\n", max_lcp);
    fprintf(outputFile, "=== Performance Info ===\n");
    fprintf(outputFile, "\tFor detailed timing, see CSV files in Informations/ directory\n");

    fclose(outputFile);
}


// ===================== CUDA Output Functions =====================

/**
 * @brief Prints the CUDA algorithm information to a CSV file.
 *
 * @param file_size Size of the input file in bytes.
 * @param num_cuda_threads Number of threads used in the merge sort.
 * @param creation_time Time taken for problem creation and initialization.
 * @param execution_time Time taken for suffix array execution.
 * @param total_time Total time including creation and execution.
 * @param opt Optimization level used.
 * @param algorithm_type String describing the algorithm variant used.
 */

void printPARToCSV_SA(int file_size, int num_cuda_threads,
                      double creation_time, double execution_time, double total_time,
                      int opt, const char* algorithm_type) {
    FILE *fp;
    char path[DIM];
    
    sprintf(path, "Informations/CUDA_SA/%s/opt%d/%d_bytes.csv", algorithm_type, opt, file_size);
    
    fp = fopen(path, "a+");
    if (fp == NULL) {

        char mkdir_cmd[DIM * 2];
        sprintf(mkdir_cmd, "mkdir -p Informations/CUDA_SA/%s/opt%d", algorithm_type, opt);
        int result = system(mkdir_cmd);
        (void)result;
        
        fp = fopen(path, "a+");
        if (fp == NULL) {
            perror("Error during CSV file opening");
            fprintf(stderr, "Impossibile aprire il file: %s\n", path);
            return;
        }
    }
    
    fseek(fp, 0, SEEK_END);
    if (ftell(fp) == 0) {
        fprintf(fp, "Algorithm;CUDAThreads;FileSize;CreationTime;ExecutionTime;TotalTime;\n");
    }
    
    fprintf(fp, "%s;%d;%d;%06f;%06f;%06f;\n", 
            algorithm_type, num_cuda_threads, file_size, 
            creation_time, execution_time, total_time);
    
    fclose(fp);
}

/**
 * @brief Writes CUDA algorithm results to a text file.
 *
 * @param input_filename The name of the input file.
 * @param file_size The size of the input file in bytes.
 * @param max_lcp The maximum LCP (Longest Common Prefix) value found.
 * @param num_cuda_threads Number of threads used in the merge sort.
 * @param opt The optimization level used.
 * @param algorithm_type The algorithm variant used.
 */

void writeResultsToFileSA(const char* input_filename, int file_size, int max_lcp,
                          int num_cuda_threads, int opt, const char* algorithm_type) {
    FILE *outputFile;
    char outputFileName[DIM];
    sprintf(outputFileName, "./Data_Output/CUDA_SA/%s/opt%d/%d_bytes_%dthreads.txt", 
            algorithm_type, opt, file_size, num_cuda_threads);

    char mkdir_cmd[DIM * 2];
    sprintf(mkdir_cmd, "mkdir -p ./Data_Output/CUDA_SA/%s/opt%d", algorithm_type, opt);
    int result = system(mkdir_cmd);
    (void)result;

    outputFile = fopen(outputFileName, "w");

    if (outputFile == NULL) {
        perror("Error opening the output file");
        return;
    }

    fprintf(outputFile, "=== Suffix Array CUDA Results ===\n");
    fprintf(outputFile, "\tInput file: %s\n", input_filename);
    fprintf(outputFile, "\tFile size: %d bytes\n", file_size);
    fprintf(outputFile, "\tAlgorithm: %s\n", algorithm_type);
    fprintf(outputFile, "\tOptimization level: %d\n", opt);
    fprintf(outputFile, "\tCUDA threads per block: %d\n", num_cuda_threads);
    fprintf(outputFile, "\tMaximum LCP length: %d\n", max_lcp);
    fprintf(outputFile, "=== Performance Info ===\n");
    fprintf(outputFile, "\tFor detailed timing, see CSV files in Informations/ directory\n");    

    fclose(outputFile);
}

/** @brief Read an entire file into a dynamically allocated buffer.
 *  @param filename Path to the input file.
 *  @param buffer   [out] Pointer to a char* that will be allocated and filled with file contents.
 *  @return File size in bytes.
 */

long readFile(const char *filename, char **buffer) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open input file %s\n", filename);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long fileSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buffer = (char*)malloc(fileSize);
    if (!*buffer) {
        fprintf(stderr, "Out of memory allocating buffer\n");
        exit(1);
    }
    if (fread(*buffer, 1, fileSize, f) != (size_t)fileSize) {
        fprintf(stderr, "Error reading file %s\n", filename);
        exit(1);
    }
    fclose(f);
    return fileSize;
}