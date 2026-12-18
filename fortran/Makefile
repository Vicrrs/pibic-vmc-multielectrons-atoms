FC = gfortran
FLAGS = -O3 -fwrapv -ffp-contract=off

cpu: carbono.F90 walker.inc
	$(FC) $(FLAGS) -fopenmp $< -o $@

gpu: carbono.F90 walker.inc
	$(FC) $(FLAGS) -DGPU -fopenacc -foffload=nvptx-none -foffload-options=nvptx-none="-ffp-contract=off -lm" $< -o $@
bench_cpu: benchmark.F90 walker.inc
	$(FC) $(FLAGS) -DBENCH -fopenmp $< -o $@

bench_gpu: benchmark.F90 walker.inc
	$(FC) $(FLAGS) -DBENCH -DGPU -fopenacc -foffload=nvptx-none -foffload-options=nvptx-none="-ffp-contract=off -lm" $< -o $@
