#pragma once
// Um bloco por momento ou bin. A CPU recebe apenas os totais e o erro.
constexpr int fields = 28 + 3*200;

__device__ double field(const Output &r, int j, int steps) {
    if (r.accepted < 0) return NAN;
    if (j==0) return r.energy/steps;
    if (j==1) return r.square/steps;
    if (j==2) return r.kinetic/steps;
    if (j==3) return r.accepted;
    if (j<8) return r.o[j-4]/steps;
    if (j<12) return r.eo[j-8]/steps;
    if (j<28) return r.oo[(j-12)/4][(j-12)%4]/steps;
    return r.hist[(j-28)/200][(j-28)%200];
}

__global__ void reduce(const Output *out, int w, int steps, double *result, bool error) {
    __shared__ double part[256];
    int j=blockIdx.x, t=threadIdx.x;
    double sum=0;
    for (int i=t; i<w; i+=blockDim.x) {
        double v=field(out[i],j,steps);
        if (error) v=(v-result[0])*(v-result[0]);
        sum+=v;
    }
    part[t]=sum;
    __syncthreads();
    for (int d=128; d; d/=2) {
        if (t<d) part[t]+=part[t+d];
        __syncthreads();
    }
    if (t==0) {
        if (error) result[fields]=sqrt(part[0]/w/(w-1));
        else result[j]=j<28 ? part[0]/w : part[0];
    }
}
