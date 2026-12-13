// Build with nvcc --expt-relaxed-constexpr -arch=sm_121a -I/path/to/patched/zig/kernels/cuda r1.cu -o r1
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include "exl3_experts.cu"

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(status));
        exit(2);
    }
}
template<typename T> T* buffer(size_t count) {
    T* p;
    check(cudaMallocManaged(&p, count * sizeof(T)));
    return p;
}

int main() {
    constexpr int K=8192, N=1024, P=8, words=K*N*5/64;
    auto x=buffer<half>(P*K), scales=buffer<half>(P*N);
    auto ref=buffer<half>(P*N), out=buffer<half>(P*N);
    auto weights=buffer<uint32_t>(P*words);
    auto ptrs=buffer<uint64_t>(P);
    auto ids=buffer<int>(P), count=buffer<int>(1), members=buffer<int>(P);
    auto partial=buffer<float>(P*N*3);
    auto cnt=buffer<uint32_t>(P*N/128);
    std::mt19937 rng(47);
    *count=P;
    for (int p=0;p<P;p++) {
        ptrs[p]=reinterpret_cast<uint64_t>(weights+p*words);
        ids[p]=P-1-p;
        members[p]=p;
    }
    for (int i=0;i<P*words;i++) weights[i]=rng();
    for (int i=0;i<P*K;i++) x[i]=__float2half((int(rng()%2049)-1024)/1024.f);
    for (int i=0;i<P*N;i++) scales[i]=__float2half(0.1f);
    check(cudaMemset(cnt,0,P*N/128*sizeof(uint32_t)));
    int bad=0;
    for (int div : {1,8}) {
        ergo_exl3_grp_up_k5_wk4wn2_s4<<<dim3(N/128,P),256>>>(
            x,ptrs,ids,count,members,scales,scales,ref,K,N,1,P,div);
        check(cudaDeviceSynchronize());
        for (int sk : {2,3}) {
            if (sk==3)
                ergo_exl3_r1_up_k5_w4_s4_sk3<<<dim3(N/128,P,3),128>>>(
                    x,ptrs,ids,count,members,scales,scales,out,partial,cnt,K,N,div);
            else
                ergo_exl3_r1_up_k5_w4_s4_sk2<<<dim3(N/128,P,2),128>>>(
                    x,ptrs,ids,count,members,scales,scales,out,partial,cnt,K,N,div);
            check(cudaDeviceSynchronize());
            double err=0, norm=0;
            for (int i=0;i<P*N;i++) {
                double a=__half2float(ref[i]), b=__half2float(out[i]);
                err+=(a-b)*(a-b);
                norm+=a*a;
            }
            printf("xdiv=%d split=%d relative L2=%g\n",div,sk,sqrt(err/norm));
            if (!(norm>0 && err<1e-5*norm)) bad++;
            for (int i=0;i<P*N/128;i++) if (cnt[i]) bad++;
        }
    }
    return bad!=0;
}
