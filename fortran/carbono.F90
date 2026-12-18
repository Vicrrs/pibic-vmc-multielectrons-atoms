! Carbono 1s² 2s² 2px 2py. Um walker por thread.
program carbono
  use iso_fortran_env, only: dp=>real64, i8=>int64
  use ieee_arithmetic
#ifdef GPU
  use openacc
#endif
  implicit none
  integer :: nw=1024, ns=400, nit=60, nf=4096, nprod=4000, warm=300
  integer :: stage,it,n,i,offset=0
  real(dp) :: p(4),avg(4),s(4,4),f(4),inv(5,5),matrix(5,5),delta(4),stats(5)
  character(32) :: arg
  logical :: ok
#ifdef GPU
  if (acc_get_num_devices(acc_device_nvidia)<1) error stop 'GPU NVIDIA indisponivel'
  call acc_set_device_type(acc_device_nvidia)
#endif
  call get_command_argument(1,arg)
  if (trim(arg)=='quick') then
    nw=128; ns=100; nit=10; nf=256; nprod=400; warm=50
  else if (len_trim(arg)>0) then
    read(arg,*) nit
    if (nit<3) error stop 'minimo 3 iteracoes'
  end if
  call get_command_argument(2,arg)
  if (len_trim(arg)>0) read(arg,*) offset
  p=[5.67_dp,1.61_dp,1.57_dp,0._dp]
  print '(a)','fase,iter,E_Ha,erro_Ha,var,virial,aceitacao,z1s,z2s,z2p,beta'
  do stage=0,1
    n=3+stage
    if(stage==1) p(4)=0.5_dp
    avg=0
    do it=1,nit
      call sample(nw,ns,499+it+offset)
      if(it>nit-nit/3) avg=avg+p
      do i=1,n
        s(i,i)=1.01_dp*s(i,i)+1.e-6_dp
      end do
      matrix=0; matrix(:4,:4)=s
      call invert(matrix,n,inv,ok)
      if(.not.ok) error stop 'SR singular'
      delta=-0.2_dp*matmul(inv(:4,:4),f)
      p=p+delta/max(1._dp,maxval(abs(delta))/0.1_dp)
      p(:3)=max(p(:3),0.05_dp)
      if(stage==1) p(4)=max(p(4),0.1_dp)
    end do
    p=avg/(nit/3)
    it=0
    call sample(nf,nprod,11+offset)
  end do
contains
  subroutine sample(w,steps,seed)
    integer :: w,steps,seed,k
    real(dp), allocatable :: out(:,:)
    real(dp) :: m(28),o(4),params(4)
    integer :: burn
    allocate(out(28,w))
    params=p; burn=warm
#ifdef GPU
    !$acc parallel loop gang vector copyin(params) copyout(out)
#else
    !$omp parallel do
#endif
    do k=1,w
      call walker(6,4,params,steps,burn,seed+k-1,out(:,k))
    end do
    if(any(.not.ieee_is_finite(out)).or.any(out(4,:)<0)) error stop 'walker invalido'
    m=sum(out,dim=2)/w
    stats=[m(1),sqrt(sum((out(1,:)-m(1))**2)/w/(w-1)),m(2)-m(1)**2,1-m(1)/m(3),m(4)]
    o=m(5:8)
    f=m(9:12)-m(1)*o
    s=reshape(m(13:28),[4,4])
    do k=1,4
      s(:,k)=s(:,k)-o*o(k)
    end do
    print '(a,",",i0,9(",",es23.15))',trim(merge('SJ','S ',stage==1)),it,stats,p
  end subroutine

#include "walker.inc"
end program
