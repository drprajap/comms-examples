export SCRIPT_DIR=../../TD/Triton-distributed/shmem/rocshmem_bind
echo $SCRIPT_DIR
export ROCSHMEM_INSTALL_DIR=${ROCSHMEM_INSTALL_DIR:-${SCRIPT_DIR}/rocshmem_build/install}
export ROCSHMEM_SRC=${ROCSHMEM_SRC:-${SCRIPT_DIR}/../../3rdparty/rocSHMEM}
export ROCM_PATH=/opt/rocm-6.4.0
export OMPI_DIR="/opt/ompi_build/install/ompi"


./$SCRIPT_DIR/build_rocshmem.sh

 hipcc  --offload-arch=gfx942 -c -fgpu-rdc -x hip comm_rocshmem.cpp -I${ROCM_PATH}/include  \
 -I${ROCSHMEM_INSTALL_DIR}/include -I${OMPI_DIR}/include -o comm_rocshmem_compile.o

hipcc --offload-arch=gfx942 -fgpu-rdc --hip-link comm_rocshmem_compile.o -o run_comm_rocshmem \
 ${ROCSHMEM_INSTALL_DIR}/lib/librocshmem.a  ${OMPI_DIR}/lib/libmpi.so \
 -L${ROCM_PATH}/lib -lamdhip64 -lhsa-runtime64

#  hipcc --offload-arch=gfx942 -fgpu-rdc --hip-link comm_rocshmem_compile.o kernel.hsaco  -o comm_rocshmem\
#  ${ROCSHMEM_INSTALL_DIR}/lib/librocshmem.a  ${OMPI_DIR}/lib/libmpi.so \
#  -L${ROCM_PATH}/lib -lamdhip64 -lhsa-runtime64 -v

#./build.sh

# hipcc  --offload-arch=gfx942 -c -fgpu-rdc -x hip comm_hsaco.cpp -I${ROCM_PATH}/include  \
#  -I${ROCSHMEM_INSTALL_DIR}/include -I${OMPI_DIR}/include -o comm_hsaco_compile.o

# hipcc --offload-arch=gfx942 -fgpu-rdc --hip-link comm_hsaco_compile.o -o run_comm_rocshmem_hsaco \
#  ${ROCSHMEM_INSTALL_DIR}/lib/librocshmem.a  ${OMPI_DIR}/lib/libmpi.so \
#  -L${ROCM_PATH}/lib -lamdhip64 -lhsa-runtime64


# build rocshmem bitcode
# Triton-distributed/shmem/rocshmem_bind/scripts/build_rocshmem_device_bc.sh

 # Generate hsaco
# llc -march=amdgcn -mcpu=gfx942 -filetype=obj final_kernel.bc -o final_combined.o
# ld.lld -shared final_combined.o -o kernel.hsaco

# check function present in bitcode
# llvm-nm final_combined.o | grep add_rocshmem_my_pe