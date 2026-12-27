#include "q25_rms.cu"
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdlib>
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::cerr << cudaGetErrorString(e) << std::endl;
        std::exit(2);
    }
}
static BF* load(const char* name, size_t count) {
    BF* dev;
    std::vector<BF> data(count);
    std::ifstream in(name,std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(data.data()), count*2) || in.peek()!=EOF) std::exit(3);
    check(cudaMalloc(&dev, count*2));
    check(cudaMemcpy(dev,data.data(),count*2,cudaMemcpyHostToDevice));
    return dev;
}
int main(int argc,char** argv) {
    if (argc != 4) return 4;
    int ndev=0;
    check(cudaGetDeviceCount(&ndev));
    if (ndev!=1) return 5;
    constexpr int rows=2916;
    constexpr int count=rows*kWidth;
    auto x=load(argv[1],count);
    auto w=load(argv[2],kWidth);
    BF* y;
    check(cudaMalloc(&y,count*2));
    check(static_cast<cudaError_t>(q25_rms(x,w,y,rows,nullptr)));
    std::vector<BF> host(count);
    check(cudaMemcpy(host.data(),y,count*2,cudaMemcpyDeviceToHost));
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<const char*>(host.data()),count*2);
    check(cudaFree(y));check(cudaFree(w));check(cudaFree(x));
    return out.good()?0:6;
}
