// Otimização SR do carbono. O host só agenda kernels e grava o histórico.
#include <cuda_runtime.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../cpp/walker.cuh"

void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

constexpr int fields=29; // 28 momentos e quadrado da energia média de cada cadeia
struct State {
    double p[4], avg[4], mean[fields];
    int failed;
};
struct Row {
    double energy, err, variance, virial, acceptance, p[4];
};

__global__ void init(State *s) {
    *s = State{{5.67,1.61,1.57,0.0},{},{},0};
}

// Na RTX 4050, 24 blocos de 64 threads preenchem os 48 warps de um SM.
// Limitar registradores pode aumentar tráfego na memória local.
#ifdef FULL_OCCUPANCY
#define LIMITS __launch_bounds__(64, 24)
#else
#define LIMITS
#endif
__global__ void LIMITS sample(State *s, int w, int steps, uint64_t seed, double *data) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=w || s->failed) return;
    Atom a{6,4,{s->p[0],s->p[1],s->p[2]},s->p[3]};
    Moments m{};
    walker(a,steps,300,seed+i,m);
    if (m.accepted<0 || !isfinite(m.energy)) {
        atomicExch(&s->failed,1);
        return;
    }
    // Campos contíguos entre walkers para a redução paralela.
    double e=m.energy/steps;
    data[i]=e;
    data[w+i]=m.square/steps;
    data[2*w+i]=m.kinetic/steps;
    data[3*w+i]=m.accepted;
    for (int j=0; j<4; ++j) {
        data[(4+j)*w+i]=m.o[j]/steps;
        data[(8+j)*w+i]=m.eo[j]/steps;
        for (int k=0; k<4; ++k) data[(12+4*j+k)*w+i]=m.oo[j][k]/steps;
    }
    data[28*w+i]=e*e;
}

__global__ void reduceFields(State *s, int w, const double *data) {
    if (s->failed) return;
    __shared__ double partial[256];
    int j=threadIdx.x, f=blockIdx.x;
    double sum=0;
    for (int i=j; i<w; i+=blockDim.x) sum+=data[f*w+i];
    partial[j]=sum;
    __syncthreads();
    for (int stride=128; stride; stride/=2) {
        if (j<stride) partial[j]+=partial[j+stride];
        __syncthreads();
    }
    if (!j) s->mean[f]=partial[0]/w;
}

// O sistema SR tem só 3 ou 4 incógnitas e depende da redução inteira.
__global__ void update(State *s, Row *row, int stage, int it, int nit, int w,
                       double tau, double pmax) {
    if (s->failed) return;
    const double *m=s->mean;
    for (int j=0; j<fields; ++j)
        if (!isfinite(m[j])) { s->failed=2; return; }
    double e=m[0];
    *row=Row{e,sqrt(fmax(0.,m[28]-e*e)/(w-1)),m[1]-e*e,1-e/m[2],m[3],{}};
    for (int j=0; j<4; ++j) row->p[j]=s->p[j];
    if (it==0) {
        // Medida final de Slater. Inicia o Jastrow com beta=0,5.
        if (stage==0) s->p[3]=0.5;
        for (double &v : s->avg) v=0;
        return;
    }
    if (it>nit-nit/3)
        for (int j=0; j<4; ++j) s->avg[j]+=s->p[j];
    if (it==nit) {
        for (int j=0; j<4; ++j) s->p[j]=s->avg[j]/(nit/3);
        return;
    }
    int n=3+stage;
    Matrix S;
    double f[4], dp[4]={};
    for (int j=0; j<n; ++j) {
        f[j]=m[8+j]-e*m[4+j];
        for (int k=0; k<n; ++k) S.a[j][k]=m[12+4*j+k]-m[4+j]*m[4+k];
        S.a[j][j]=1.01*S.a[j][j]+1.e-6;
    }
    if (!S.invert(n)) { s->failed=3; return; }
    double scale=1;
    for (int j=0; j<n; ++j) {
        for (int k=0; k<n; ++k) dp[j]-=tau*S.inv[j][k]*f[k];
        if (!isfinite(dp[j])) { s->failed=4; return; }
        scale=fmax(scale,fabs(dp[j])/pmax);
    }
    for (int j=0; j<n; ++j) s->p[j]=fmax(j==3 ? 0.1 : 0.05,s->p[j]+dp[j]/scale);
}

int main(int argc, char **argv) {
    int nit=argc>1 ? std::stoi(argv[1]) : 60;
    int nw=argc>2 ? std::stoi(argv[2]) : 1024;
    bool independent=argc>3 && std::string(argv[3])=="indep";
    // Opcionais: taxa tau e passo máximo do SR (padrões do código original).
    double tau=argc>4 ? std::stod(argv[4]) : 0.2;
    double pmax=argc>5 ? std::stod(argv[5]) : 0.1;
    if (nit<3 || nit>1000 || nw<2 || nw>1048576 || (argc>3 && !independent && std::string(argv[3])!="leg")
        || argc>6 || tau<=0 || pmax<=0)
        throw std::invalid_argument("carbono [iteracoes] [walkers] [indep|leg] [tau] [passo_max]");
    int nf=std::max(nw,4096);
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,0));
    int blocks;
    constexpr int threads=64;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,sample,threads,0));
    std::cerr << prop.name << ", SMs=" << prop.multiProcessorCount
              << ", blocos residentes por SM (limite)=" << blocks
              << ", threads/bloco=" << threads << ", threads/SM (hardware)="
              << prop.maxThreadsPerMultiProcessor << '\n';
    State *s;
    Row *history;
    double *data;
    std::vector<Row> rows(2*(nit+1));
    check(cudaMalloc(&s,sizeof(State)));
    check(cudaMalloc(&history,rows.size()*sizeof(Row)));
    check(cudaMalloc(&data,fields*nf*sizeof(double)));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    init<<<1,1>>>(s);
    int idx=0;
    for (int phase=0; phase<2; ++phase) {
        for (int t=1; t<=nit+1; ++t) {
            bool final=t>nit;
            int w=final ? nf : nw;
            uint64_t seed=independent ? 100000ULL+uint64_t(idx)*nf : (final ? 11 : 499+t);
            sample<<<(w+threads-1)/threads,threads>>>(s,w,final ? 4000 : 400,seed,data);
            reduceFields<<<fields,256>>>(s,w,data);
            update<<<1,1>>>(s,history+idx++,phase,final ? 0 : t,nit,w,tau,pmax);
            check(cudaGetLastError());
        }
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms,start,stop));
    std::cerr << "Tempo CUDA (s)=" << ms/1000 << '\n';
    int failed;
    check(cudaMemcpy(&failed,&s->failed,sizeof(int),cudaMemcpyDeviceToHost));
    if (failed) throw std::runtime_error("Falha numerica CUDA "+std::to_string(failed));
    check(cudaMemcpy(rows.data(),history,rows.size()*sizeof(Row),cudaMemcpyDeviceToHost));
    std::cout << std::setprecision(16) << "fase,iter,E_Ha,erro_Ha,var,virial,aceitacao,z1s,z2s,z2p,beta\n";
    idx=0;
    for (const auto &r : rows) {
        std::cout << (idx<=nit ? "S," : "SJ,") << (idx+1)%(nit+1) << ',' << r.energy
                  << ',' << r.err << ',' << r.variance << ',' << r.virial << ',' << r.acceptance;
        for (double v : r.p) std::cout << ',' << v;
        std::cout << '\n';
        ++idx;
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(data));
    check(cudaFree(history));
    check(cudaFree(s));
}
