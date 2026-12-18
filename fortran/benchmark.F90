program benchmark
  use iso_fortran_env, only: dp=>real64, i8=>int64
  use ieee_arithmetic
#ifdef GPU
  use openacc
#else
  use omp_lib
#endif
  implicit none
  integer :: w,steps,burn,seed,reps,rep,z,up,ios
  character(2) :: atom
  real(dp) :: params(4),energy,err,seconds
#ifdef GPU
  character(*), parameter :: label='ft_gpu'
  if(acc_get_num_devices(acc_device_nvidia)<1) error stop 'GPU NVIDIA indisponivel'
  call acc_set_device_type(acc_device_nvidia)
#else
  character(*), parameter :: label='ft_cpu'
  if(omp_get_max_threads()/=12) error stop 'use OMP_NUM_THREADS=12'
#endif
  read(*,*) w,steps,burn,seed,reps
  print '(a)','atomo,motor,rep,s,energia,erro'
  do
    read(*,*,iostat=ios) atom,z,up,params
    if(ios<0) exit
    if(ios/=0) error stop 'entrada invalida'
    if(z<2.or.z>10.or.up<1.or.up>5.or.z-up<1.or.z-up>5) error stop 'ocupacao invalida'
    if(z==2) call run(64,10,10)
    do rep=1,reps
      call run(w,steps,burn)
      print '(a,",",a,",",i0,3(",",es24.16))',trim(atom),label,rep,seconds,energy,err
      flush(6)
    end do
  end do
contains
  subroutine run(nw,ns,warm)
    integer :: nw,ns,warm,k
    integer(i8) :: start,finish,rate
    real(dp), allocatable :: out(:,:),hist(:,:,:)
    real(dp) :: means(28),counts(200,3)
    call system_clock(start,rate)
    allocate(out(28,nw),hist(200,3,nw))
#ifdef GPU
    !$acc parallel loop gang vector copyin(params) copyout(out,hist)
#else
    !$omp parallel do
#endif
    do k=1,nw
      call walker(z,up,params,ns,warm,seed+k-1,out(:,k),hist(:,:,k))
    end do
    means=sum(out,dim=2)/nw
    counts=sum(hist,dim=3)
    if(any(out(4,:)<0).or.any(.not.ieee_is_finite(means)).or.sum(counts(:,1))<=0) error stop 'walker invalido'
    energy=means(1)
    err=sqrt(sum((out(1,:)-energy)**2)/nw/(nw-1))
    deallocate(out,hist)
    call system_clock(finish)
    seconds=real(finish-start,dp)/rate
  end subroutine
#include "walker.inc"
end program
