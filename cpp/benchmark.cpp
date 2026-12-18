// VMC Slater-Jastrow, He a C. Uma cadeia independente por walker.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#ifdef CUDA_REDUCE
constexpr auto engine = "cuda";
#else
constexpr auto engine = "cpp_gpu";
#endif
#else
#include <omp.h>
constexpr auto engine = "cpp_cpu";
#endif

#include "walker.cuh"
#ifdef CUDA_REDUCE
#include "../CUDA/reducao.cuh"
#endif

#ifdef __CUDACC__
__global__ void kernel(Atom a, int w, int steps, int burn, int seed, Output *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<w) walker(a,steps,burn,seed+i,out[i]);
}

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#endif

void run(Atom a, int w, int steps, int burn, int seed, int rep, const std::string &atom) {
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
#ifndef CUDA_REDUCE
    std::vector<Output> out(w);
#endif
#ifdef __CUDACC__
    Output *dev;
    size_t bytes=w*sizeof(Output);
    check(cudaMalloc(&dev,bytes));
    check(cudaMemset(dev,0,bytes));
    kernel<<<(w+63)/64,64>>>(a,w,steps,burn,seed,dev);
    check(cudaGetLastError());
#ifdef CUDA_REDUCE
    double totals[fields+1], *result;
    check(cudaMalloc(&result,sizeof(totals)));
    reduce<<<fields,256>>>(dev,w,steps,result,false);
    reduce<<<1,256>>>(dev,w,steps,result,true);
    check(cudaGetLastError());
    check(cudaMemcpy(totals,result,sizeof(totals),cudaMemcpyDeviceToHost));
    check(cudaFree(result));
    for (double v : totals)
        if (!std::isfinite(v)) throw std::runtime_error("Amostra invalida");
    double mean=totals[0], err=totals[fields];
#else
    check(cudaMemcpy(out.data(),dev,bytes,cudaMemcpyDeviceToHost));
#endif
    check(cudaFree(dev));
#else
    #pragma omp parallel for schedule(static)
    for (int i=0; i<w; ++i) walker(a,steps,burn,seed+i,out[i]);
#endif
#ifndef CUDA_REDUCE
    double mean=0, var=0;
    Output sums{};
    for (const auto &r : out) {
        if (r.accepted<0) throw std::runtime_error("Matriz singular");
        mean+=r.energy/steps;
        sums.square+=r.square;
        sums.kinetic+=r.kinetic;
        for (int j=0; j<4; ++j) {
            sums.o[j]+=r.o[j];
            sums.eo[j]+=r.eo[j];
            for (int k=0; k<4; ++k) sums.oo[j][k]+=r.oo[j][k];
        }
        for (int j=0; j<3; ++j)
            for (int k=0; k<200; ++k) sums.hist[j][k]+=r.hist[j][k];
    }
    mean/=w;
    for (const auto &r : out) {
        double d=r.energy/steps-mean;
        var+=d*d;
    }
    double err=sqrt(var/w/(w-1));
    double checksum=sums.square+sums.kinetic;
    for (int j=0; j<4; ++j) {
        checksum+=sums.o[j]+sums.eo[j];
        for (double v : sums.oo[j]) checksum+=v;
    }
    for (auto &h : sums.hist)
        for (double v : h) checksum+=v;
    if (!std::isfinite(checksum+mean+err)) throw std::runtime_error("Amostra invalida");
    std::vector<Output>().swap(out);
#endif
    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    if (rep) std::cout << atom << ',' << engine << ',' << rep << ',' << seconds
                       << ',' << mean << ',' << err << std::endl;
}

int main() {
    int w, steps, burn, seed, reps;
    if (!(std::cin>>w>>steps>>burn>>seed>>reps) || w<2 || steps<1 || burn<0 || reps<1) return 1;
    std::cout << std::setprecision(17) << "atomo,motor,rep,s,energia,erro\n";
    Atom a;
    std::string atom;
    bool first=true;
    while (std::cin>>atom) {
        if (!(std::cin>>a.n>>a.up>>a.z[0]>>a.z[1]>>a.z[2]>>a.beta)
            || a.n<2 || a.n>6 || a.up<1 || a.up>4 || a.n-a.up<1 || a.n-a.up>2) return 1;
        if (first) run(a,64,10,10,seed,0,atom);
        first=false;
        for (int i=1; i<=reps; ++i) run(a,w,steps,burn,seed,i,atom);
    }
    return first ? 1 : 0;
}
