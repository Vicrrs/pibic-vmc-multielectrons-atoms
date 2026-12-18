  function uniform(state) result(u)
    !$acc routine seq
    integer(i8) :: state
    real(dp) :: u
    state=ieor(state,shiftr(state,12))
    state=ieor(state,shiftl(state,25))
    state=ieor(state,shiftr(state,27))
    u=real(shiftr(state*int(z'2545F4914F6CDD1D',i8),11),dp)*2._dp**(-53)
  end function

  subroutine invert(a,nrow,b,valid)
    !$acc routine seq
    real(dp) :: a(5,5),b(5,5),t(5,10),tmp(10),pivot
    integer :: nrow,j,k,l
    logical :: valid
    valid=.false.; b=0; t=0
    t(:,:5)=a
    do j=1,nrow
      t(j,5+j)=1
    end do
    do j=1,nrow
      l=j
      do k=j+1,nrow
        if(abs(t(k,j))>abs(t(l,j))) l=k
      end do
      if(t(l,j)==0) return
      tmp=t(j,:); t(j,:)=t(l,:); t(l,:)=tmp
      pivot=t(j,j)
      t(j,:)=t(j,:)/pivot
      do k=1,nrow
        if(k==j) cycle
        pivot=t(k,j)
        t(k,:)=t(k,:)-pivot*t(j,:)
      end do
    end do
    b=t(:,6:10); valid=.true.
  end subroutine

  subroutine orbit(x,q,v)
    !$acc routine seq
    real(dp) :: x(3),q(4),v(5),r
    r=sqrt(sum(x*x))
    v(1)=exp(-q(1)*r)
    v(2)=r*exp(-q(2)*r)
    v(3:5)=x*exp(-q(3)*r)
  end subroutine

  function cusp(i,j,nu,beta) result(a)
    !$acc routine seq
    integer :: i,j,nu
    real(dp) :: beta,a
    a=merge(0.25_dp,0.5_dp,(i<=nu).eqv.(j<=nu))
    if(beta==0) a=0
  end function

  subroutine measure(ne,nu,x,q,b,e,kin,o)
    !$acc routine seq
    real(dp) :: x(3,10),q(4),b(5,5,2),e,kin,o(4)
    real(dp) :: gd(3),gj(3),ld,lj,r,z,h,c,v,dx(3),a,d,up,pot
    integer :: ne,nu,i,j,k,sp,g
    kin=0; pot=0; o=0
    do i=1,ne
      sp=merge(1,2,i<=nu); k=i-nu*(sp-1)
      r=sqrt(sum(x(:,i)**2))
      pot=pot-ne/r
      gd=0; ld=0
      do j=1,merge(nu,ne-nu,sp==1)
        g=min(j,3); z=q(g); h=exp(-z*r); c=b(j,k,sp)
        select case(j)
        case(1)
          v=h
          gd=gd-z*h*x(:,i)/r*c
          ld=ld+(z*z-2*z/r)*h*c
        case(2)
          v=r*h
          gd=gd+(1-z*r)*h*x(:,i)/r*c
          ld=ld+(z*z*r-4*z+2/r)*h*c
        case default
          v=x(j-2,i)*h
          gd=gd-z*x(:,i)*v/r*c
          gd(j-2)=gd(j-2)+h*c
          ld=ld+v*(z*z-4*z/r)*c
        end select
        o(g)=o(g)-r*v*c
      end do
      gj=0; lj=0
      do j=1,ne
        if(i==j) cycle
        dx=x(:,i)-x(:,j); r=sqrt(sum(dx**2))
        a=cusp(i,j,nu,q(4)); d=1+q(4)*r; up=a/(d*d)
        gj=gj+up*dx/r
        lj=lj-2*a*q(4)/(d*d*d)+2*up/r
        if(j>i) then
          pot=pot+1/r
          o(4)=o(4)-a*r*r/(d*d)
        end if
      end do
      kin=kin-0.5_dp*(ld+lj+sum(gj*gj)+2*sum(gd*gj))
    end do
    e=kin+pot
  end subroutine

  subroutine walker(ne,nu,q,steps,burn,seed,res &
#ifdef BENCH
      ,hist &
#endif
      )
    !$acc routine seq
    real(dp) :: q(4),res(28),x(3,10),trial(3),a(5,5,2),b(5,5,2),row(5)
    real(dp) :: step(10),hits(10),ratio,dj,rn,ro,u,e,kin,o(4),accepted
    integer :: ne,nu,steps,burn,seed,i,j,k,sp,t,l
    integer(i8) :: state
    logical :: valid
#ifdef BENCH
    real(dp) :: hist(200,3),dist
    integer :: bin,channel
    hist=0
#endif
    res=0; res(4)=-1
    state=int(seed,i8)+int(z'9E3779B97F4A7C15',i8)
    state=ieor(state,shiftr(state,30))*int(z'BF58476D1CE4E5B9',i8)
    state=ieor(state,shiftr(state,27))*int(z'94D049BB133111EB',i8)
    state=ieor(state,shiftr(state,31))
    step=1; hits=0; accepted=0; a=0
    do i=1,ne
      do j=1,3
        x(j,i)=2*uniform(state)-1
      end do
      sp=merge(1,2,i<=nu); k=i-nu*(sp-1)
      call orbit(x(:,i),q,row)
      a(k,:,sp)=row
    end do
    do sp=1,2
      call invert(a(:,:,sp),merge(nu,ne-nu,sp==1),b(:,:,sp),valid)
      if(.not.valid) return
    end do
    do t=1,burn+steps
      do i=1,ne
        sp=merge(1,2,i<=nu); k=i-nu*(sp-1)
        do j=1,3
          trial(j)=x(j,i)+step(i)*(2*uniform(state)-1)
        end do
        call orbit(trial,q,row)
        ratio=sum(row*b(:,k,sp))
        dj=0
        do j=1,ne
          if(i==j) cycle
          rn=sqrt(sum((trial-x(:,j))**2))
          ro=sqrt(sum((x(:,i)-x(:,j))**2))
          dj=dj+cusp(i,j,nu,q(4))*(rn/(1+q(4)*rn)-ro/(1+q(4)*ro))
        end do
        u=uniform(state)
        if(ratio==0.or.u==0) cycle
        if(log(u)>=2*(log(abs(ratio))+dj)) cycle
        x(:,i)=trial; a(k,:,sp)=row
        call invert(a(:,:,sp),merge(nu,ne-nu,sp==1),b(:,:,sp),valid)
        if(.not.valid) return
        hits(i)=hits(i)+1
        if(t>burn) accepted=accepted+1
      end do
      if(t<=burn) then
        if(mod(t,10)==0) then
          step=step*min(2._dp,max(0.5_dp,(hits/10+0.02_dp)/0.5_dp))
          hits=0
        end if
        cycle
      end if
      call measure(ne,nu,x,q,b,e,kin,o)
#ifdef BENCH
      ! Cada walker mantém histogramas radial, paralelo e antiparalelo.
      do i=1,ne
        bin=1+int(sqrt(sum(x(:,i)**2))/0.025_dp)
        if(bin<=200) hist(bin,1)=hist(bin,1)+1
        do j=i+1,ne
          dist=sqrt(sum((x(:,i)-x(:,j))**2))
          bin=1+int(dist/0.04_dp)
          channel=merge(2,3,(i<=nu).eqv.(j<=nu))
          if(bin<=200) hist(bin,channel)=hist(bin,channel)+1
        end do
      end do
#endif
      res(1:3)=res(1:3)+[e,e*e,kin]
      res(5:8)=res(5:8)+o
      res(9:12)=res(9:12)+e*o
      do j=1,4
        l=12+4*(j-1)
        res(l+1:l+4)=res(l+1:l+4)+o*o(j)
      end do
    end do
    res(4)=accepted/ne
    res=res/steps
  end subroutine
