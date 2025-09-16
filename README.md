# HighPerformanceComputing
* Parallel version of the Manber-Myers algorithm for suffix array construction, applied to the problem of finding the Longest Repeated Substring. The project  * includes an OpenMP parallel version, leveraging multi-threaded radix sort and prefix-doubling, and a CUDA parallel version, based on merge-path strategy and * GPU memory optimization. Performance scripts for evaluation has been conducted on different-size input files, comparing execution times, scalability, and    * speedup.

## Requiremnts
* Python3
* GCC / G++ with OpenMP support
* CUDA

## Dependencies

Premise: The code for generating directories, tables and plots requires the python interpreter and tow libraries to be installed, matplotlib and pandas with the following command:

pip3 install matplotlib
pip3 install pandas


## How to run

1. Navigate to the folder containing the makefile.

2.	To clear previously obtained achievements, previous builds and results, enter the command:
	 make clean

3.	To generate the necessary directories and compile the source codes, enter the command: 
	make all

4.	To run the algorithm for making all tests and producing results enter the command: 
	make test

5.	To produce plots and tables enter the command: 
	make analysis

The results produced by the algorithms are stored in two main directories: Informations and Data_Output. Each of these contains three subfolders dedicated to CUDA, OpenMP, and Sequential executions, organized by problem size (Suffix length). 
•	The Informations folder stores outputs in CSV format, suitable for automated analysis and plotting.
•	The Data_Output folder provides the same results for each test case in a human-readable format.

A final overview of the results and performance metrics (speedup and efficiency) are available in graphical and tabular form inside the Plots and Tables folders, further subdivided by optimization level.
